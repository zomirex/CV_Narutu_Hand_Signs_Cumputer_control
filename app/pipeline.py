"""Main pipeline: camera → hand tracking → gestures → computer control."""

from __future__ import annotations

import logging
import time

import cv2

from .camera import Camera, CameraError
from .config import AppConfig
from .control.brightness import BrightnessController
from .control.mouse import FailsafeTriggered, MouseController
from .control.volume import VolumeController
from .detection.finger_state import FingerStateEstimator
from .detection.gesture_classifier import Gesture, GestureClassifier, GestureResult
from .detection.geometry import INDEX_TIP, THUMB_TIP, WRIST
from .detection.hand_tracker import HandTracker
from .settings.commands import build_registry
from .settings.mode import SettingsSession
from .settings.profile import UserProfile
from .ui import hud

logger = logging.getLogger(__name__)

GESTURE_COLORS = {
    Gesture.NONE: (120, 120, 120),
    Gesture.FIST: (0, 140, 255),
    Gesture.POINT: (60, 220, 60),
    Gesture.PEACE: (60, 220, 60),
    Gesture.PINCH: (70, 120, 255),
    Gesture.OPEN_PALM: (210, 130, 60),
    Gesture.CUSTOM: (255, 120, 200),
}
MOUSE_GESTURES = (Gesture.POINT, Gesture.PINCH, Gesture.PEACE)
GESTURE_HINTS = (
    "POINT: cursor",
    "PINCH: click/drag",
    "PEACE: scroll",
    "LEFT fist-drag: volume",
    "RIGHT fist-drag: brightness",
    "S: settings",
    "ESC/Q: quit",
)


class _HandRuntime:
    """Per-hand state carried between frames (hysteresis, debounce, anchors)."""

    def __init__(self, on_deg, off_deg, pinch_on, pinch_off, stable_frames,
                 custom_patterns, per_finger=None):
        self.fingers = FingerStateEstimator(on_deg, off_deg, per_finger=per_finger)
        self.classifier = GestureClassifier(stable_frames, pinch_on, pinch_off)
        self.classifier.set_custom_patterns(custom_patterns)
        self.last_result = None
        self.last_stable = Gesture.NONE
        self.last_key = (Gesture.NONE, None)   # (stable, custom-name)
        self.fist_wrist_x = None   # normalized wrist x while dragging a fist
        self.drag_accum = 0.0      # accumulated percent change between applies
        self.scroll_anchor_y = None  # normalized wrist y while scrolling

    def clear_anchors(self):
        self.fist_wrist_x = None
        self.drag_accum = 0.0
        self.scroll_anchor_y = None


class HandControlApp:
    """Ties camera, hand tracking, gesture recognition and control together."""

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.mouse = MouseController(cfg.mouse)
        self.volume = VolumeController(cfg.action.volume)
        self.brightness = BrightnessController(cfg.action.brightness)

        # -- user profile (settings/calibration) --------------------------
        self.profile = UserProfile()
        self._profile_loaded = False
        if cfg.profile_name:
            loaded = UserProfile.load(cfg.profile_name, cfg.settings.profiles_dir)
            if loaded is None:
                logger.warning("Profile '%s' not found in '%s' — using defaults.",
                               cfg.profile_name, cfg.settings.profiles_dir)
            else:
                self.profile.replace_from(loaded)
                self._profile_loaded = True
                logger.info("Loaded profile '%s'.", cfg.profile_name)
        elif cfg.auto_profile:
            loaded = UserProfile.load(cfg.settings.default_profile, cfg.settings.profiles_dir)
            if loaded is not None:
                self.profile.replace_from(loaded)
                self._profile_loaded = True
                logger.info("Auto-loaded default profile '%s' (delete or use "
                            "--no-profile to disable).", cfg.settings.default_profile)

        self.registry = build_registry(self.mouse, self.volume, self.brightness)
        self.settings = SettingsSession(
            self.profile, cfg.settings, self.registry,
            default_on=cfg.gesture.extend_on_deg,
            default_off=cfg.gesture.extend_off_deg,
            default_pinch_on=cfg.gesture.pinch_on,
            default_pinch_off=cfg.gesture.pinch_off,
        )
        self._hands = {}
        self._pinch_active = False
        self._fps = 0.0
        self._apply_profile()
        if cfg.start_in_settings:
            self.settings.enter(start_calibration=True)

    # -- helpers ---------------------------------------------------------
    def _apply_profile(self):
        """(Re)compute detection thresholds from the profile and reset hands."""
        g = self.cfg.gesture
        self._on, self._off = self.profile.global_thresholds(
            g.extend_on_deg, g.extend_off_deg
        )
        self._pinch_on, self._pinch_off = self.profile.pinch_thresholds(
            g.pinch_on, g.pinch_off
        )
        # per-user normalization: fingers with their own recorded thresholds
        # override the global pair — exactly the per-finger calibration data
        self._per_finger = self.profile.finger_thresholds()
        self._hands.clear()

    def _runtime(self, handedness):
        if handedness not in self._hands:
            self._hands[handedness] = _HandRuntime(
                self._on, self._off, self._pinch_on, self._pinch_off,
                self.cfg.gesture.stable_frames, self.profile.custom_gestures,
                per_finger=self._per_finger,
            )
        return self._hands[handedness]

    def _primary_hand(self, hands):
        """The hand the settings recorder follows — right hand preferred."""
        for hand in hands:
            if hand.handedness == "Right":
                return hand
        return hands[0] if hands else None

    # -- main loop -------------------------------------------------------
    def run(self) -> int:
        """Run until quit; returns a process exit code."""
        try:
            with Camera(self.cfg.camera) as cam, HandTracker(self.cfg.tracker) as tracker:
                self._loop(cam, tracker)
        except CameraError as exc:
            logger.error("%s", exc)
            return 1
        except KeyboardInterrupt:
            logger.info("Interrupted by user (Ctrl+C).")
        finally:
            try:
                self.mouse.reset()  # never leave a mouse button pressed
            except Exception:  # pragma: no cover — shutdown safety net
                logger.exception("Error while releasing the mouse button.")
        return 0

    def _loop(self, cam, tracker):
        fail_streak = 0
        last_time = time.monotonic()
        while True:
            frame = cam.read()
            if frame is None:
                fail_streak += 1
                if fail_streak >= self.cfg.camera.max_read_retries:
                    logger.error("Camera feed lost after %d failed reads — stopping.", fail_streak)
                    return
                continue
            fail_streak = 0
            if self.cfg.camera.mirror:
                frame = cv2.flip(frame, 1)

            now = time.monotonic()
            dt = max(now - last_time, 1e-6)
            last_time = now
            self._fps = 0.9 * self._fps + 0.1 / dt

            hands = tracker.process(frame)
            try:
                if self.settings.active:
                    self._settings_frame(frame, hands, tracker, now)
                else:
                    self._process_frame(frame, hands, tracker, now)
            except FailsafeTriggered:
                logger.info("Mouse failsafe triggered (cursor in a screen corner) — stopping.")
                return

            cv2.imshow(self.cfg.window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                logger.info("Exit requested from keyboard.")
                return
            if self.settings.active:
                if key == 27:  # ESC leaves settings before quitting the app
                    self._exit_settings()
                elif key != 255:
                    self.settings.handle_key(key)
            elif key == 27:
                logger.info("Exit requested from keyboard.")
                return
            elif key in (ord("s"), ord("S")):
                self._enter_settings()

    def _enter_settings(self):
        """Open the settings mode: control suspended, recorder armed."""
        self.settings.enter()
        self.mouse.reset()
        self._pinch_active = False
        self._hands.clear()

    def _exit_settings(self):
        self.settings.exit()
        self._hands.clear()  # fresh hysteresis after the pause

    # -- settings mode frame ------------------------------------------------
    def _settings_frame(self, frame, hands, tracker, timestamp):
        for hand in hands:
            tracker.draw(frame, hand)
        primary = self._primary_hand(hands)
        pts = primary.points if primary is not None else None
        actions = self.settings.on_frame(frame, pts, timestamp)
        if "rebuild" in actions:
            self._apply_profile()
            logger.info("Detection thresholds updated from the profile.")
        if self.cfg.show_hud:
            lines = [
                (f"SETTINGS MODE — profile '{self.profile.name}'", (120, 220, 120)),
                (f"FPS: {self._fps:5.1f}", (200, 200, 200)),
            ]
            hud.draw_status_panel(frame, lines)

    # -- per-frame processing ---------------------------------------------
    def _process_frame(self, frame, hands, tracker, timestamp):
        frame_h = frame.shape[0]

        # 1. classify every visible hand
        seen = set()
        results = {}
        for hand in hands:
            runtime = self._runtime(hand.handedness)
            fingers = runtime.fingers.update(hand.points)
            runtime.last_result = result = runtime.classifier.classify(hand.points, fingers)
            key = (result.stable, result.custom)
            if key != runtime.last_key:
                runtime.last_key = key
                runtime.last_stable = result.stable
                runtime.clear_anchors()
                self._dispatch_command(hand.handedness, result)
            results[hand.handedness] = (hand, result)
            seen.add(hand.handedness)
            tracker.draw(frame, hand)

        # hands that disappeared must not keep stale anchors
        for handedness in [h for h in self._hands if h not in seen]:
            self._hands[handedness].clear_anchors()

        # 2. fist drag: right hand → brightness, left hand → volume
        for handedness, (hand, result) in results.items():
            if result.stable is not Gesture.FIST:
                continue
            runtime = self._hands[handedness]
            wrist_x = float(hand.points[WRIST][0])
            if runtime.fist_wrist_x is not None:
                runtime.drag_accum += (wrist_x - runtime.fist_wrist_x) * self.cfg.action.drag_gain
                if abs(runtime.drag_accum) >= 1.0:
                    if handedness == "Right":
                        self.brightness.adjust(runtime.drag_accum)
                    else:
                        self.volume.adjust(runtime.drag_accum)
                    runtime.drag_accum = 0.0
            runtime.fist_wrist_x = wrist_x

        # 3. mouse control — one hand at a time, right hand preferred
        mouse_entry = self._pick_mouse_hand(results)
        if mouse_entry is None:
            if self._pinch_active or self.mouse.button_down:
                self._pinch_active = False
            self.mouse.reset()
        else:
            self._drive_mouse(mouse_entry[0], mouse_entry[1], frame_h, timestamp)

        # 4. HUD
        if self.cfg.show_hud:
            self._draw_hud(frame, results)

    # -- gesture commands ----------------------------------------------------
    def _dispatch_command(self, handedness, result: GestureResult):
        """Run the command bound to a custom gesture (or the neutral palm)."""
        command = None
        if result.stable is Gesture.CUSTOM and result.custom:
            gesture = self.profile.custom_by_name(result.custom)
            if gesture is not None and gesture.handedness in (None, handedness):
                command = gesture.command
        elif result.stable is Gesture.OPEN_PALM:
            command = self.profile.command_bindings.get(Gesture.OPEN_PALM.value)
        if not command:
            return
        label = result.custom or result.stable.value
        logger.info("Gesture command: %s (%s hand) -> %s", label, handedness, command)
        self.registry.execute(command)

    def _pick_mouse_hand(self, results):
        """The right hand wins the cursor; otherwise the left one; else None."""
        for handedness in ("Right", "Left"):
            entry = results.get(handedness)
            if entry and entry[1].stable in MOUSE_GESTURES:
                return entry
        return None

    def _drive_mouse(self, hand, result, frame_h, timestamp):
        pts = hand.points
        gesture = result.stable

        if gesture is Gesture.POINT:
            self.mouse.move(float(pts[INDEX_TIP][0]), float(pts[INDEX_TIP][1]), timestamp)
        elif gesture is Gesture.PINCH:
            # while dragging, follow the midpoint between thumb and index tips
            mid_x = (float(pts[THUMB_TIP][0]) + float(pts[INDEX_TIP][0])) / 2.0
            mid_y = (float(pts[THUMB_TIP][1]) + float(pts[INDEX_TIP][1])) / 2.0
            self.mouse.move(mid_x, mid_y, timestamp)
        elif gesture is Gesture.PEACE:
            runtime = self._hands[hand.handedness]
            wrist_y = float(pts[WRIST][1])
            if runtime.scroll_anchor_y is None:
                runtime.scroll_anchor_y = wrist_y
            else:
                self.mouse.scroll_by((wrist_y - runtime.scroll_anchor_y) * frame_h)
                runtime.scroll_anchor_y = wrist_y

        # pinch press/release → click (short) or drag (long)
        if gesture is Gesture.PINCH:
            if not self._pinch_active:
                self.mouse.press_button()
                self._pinch_active = True
        elif self._pinch_active:
            self.mouse.release_button()
            self._pinch_active = False

    # -- HUD ----------------------------------------------------------------
    def _draw_hud(self, frame, results):
        if not self.brightness.available and self.brightness.percent < 100:
            hud.draw_dimming_overlay(frame, self.brightness.overlay_alpha())

        lines = []
        if self._profile_loaded or self.profile.calibrated:
            lines.append((f"Profile: {self.profile.name}", (150, 150, 220)))
        for handedness in ("Right", "Left"):
            entry = results.get(handedness)
            if entry:
                label = entry[1].custom or entry[1].stable.value
                lines.append((f"{handedness} hand: {label}", GESTURE_COLORS[entry[1].stable]))
            else:
                lines.append((f"{handedness} hand: -", (120, 120, 120)))
        lines.append((f"FPS: {self._fps:5.1f}", (200, 200, 200)))
        if self.profile.custom_gestures:
            lines.append(
                (f"Custom gestures: {len(self.profile.custom_gestures)}", (255, 120, 200))
            )
        hud.draw_status_panel(frame, lines)

        h, w = frame.shape[:2]
        vol = self.volume.get_percent()
        hud.draw_bar(
            frame, (12, h - 140), 220, "Volume", vol if vol is not None else 0,
            (90, 170, 255), vol is None,
        )
        hud.draw_bar(
            frame, (12, h - 90), 220, "Brightness", self.brightness.percent,
            (90, 255, 140), False,
        )
        hud.draw_help_footer(frame, GESTURE_HINTS)

        for hand, result in results.values():
            wrist = hand.points[WRIST]
            label = result.custom or result.stable.value
            hud.draw_gesture_label(
                frame, (wrist[0] * w, wrist[1] * h), label,
                GESTURE_COLORS[result.stable],
            )
