"""Main pipeline: camera → hand tracking → gestures → computer control.

The app runs as a *background service*: a worker thread owns the camera and
the whole detection stack, while a web dashboard (``app.web``) streams the
annotated frames (MJPEG), broadcasts live state over WebSocket and drives
settings/calibration/profiles through REST calls that are queued back into
the worker thread.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import Future

import cv2
import numpy as np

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
# hex twins of GESTURE_COLORS for the web dashboard
GESTURE_HEX = {
    "NONE": "#9a9ab0",
    "FIST": "#ff8c3b",
    "POINT": "#3ddc84",
    "PEACE": "#3ddc84",
    "PINCH": "#7c6cff",
    "OPEN_PALM": "#ffb03b",
    "CUSTOM": "#ff5ec4",
}
MOUSE_GESTURES = (Gesture.POINT, Gesture.PINCH, Gesture.PEACE)

JPEG_QUALITY = 82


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
    """Ties camera, hand tracking, gesture recognition and control together.

    ``start()`` spawns the worker thread; ``stop()`` ends it. All state that
    the detection loop touches is owned by that thread — REST/WS handlers
    enqueue callables with :meth:`submit` instead of mutating directly.
    """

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
        self.settings.menu_visible = False       # the dashboard renders the menu
        self._hands = {}
        self._pinch_active = False
        self._fps = 0.0
        self._apply_profile()
        if cfg.start_in_settings:
            self.settings.enter(start_calibration=True)

        # -- service state ---------------------------------------------------
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._running = False
        self._jpeg: bytes | None = None
        self._jpeg_lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self._last_error: str | None = None
        self._task_q: "queue.Queue[tuple]" = queue.Queue()
        self._placeholder_jpeg: bytes | None = None
        self._last_labels = {"Right": None, "Left": None}

    # ------------------------------------------------------------------
    # helpers (detection thresholds)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # service lifecycle
    # ------------------------------------------------------------------
    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def start(self) -> bool:
        """Start the camera worker thread. Returns True if it is running."""
        if self._running:
            return True
        self._stop_evt.clear()
        self._last_error = None
        self._thread = threading.Thread(
            target=self._service_main, name="hand-control", daemon=True
        )
        self._thread.start()
        # give the worker a moment to open the camera so the UI gets a
        # meaningful running/error state right away
        for _ in range(40):
            if self._running or self._last_error:
                break
            time.sleep(0.05)
        return self._running

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._running = False

    def restart(self) -> bool:
        self.stop()
        return self.start()

    def submit(self, fn, timeout: float = 3.0):
        """Run ``fn`` on the worker thread (or inline when it is idle).

        Returns ``(ok, result_or_error)``.
        """
        if not self._running:
            try:
                return True, fn()
            except Exception as exc:  # noqa: BLE001 — API boundary
                logger.exception("Task failed: %s", exc)
                return False, str(exc)
        fut: Future = Future()
        self._task_q.put((fn, fut))
        try:
            return True, fut.result(timeout=timeout)
        except TimeoutError:
            return False, "timeout"
        except Exception as exc:  # noqa: BLE001 — API boundary
            return False, str(exc)

    def _drain_tasks(self) -> None:
        while True:
            try:
                fn, fut = self._task_q.get_nowait()
            except queue.Empty:
                return
            try:
                fut.set_result(fn())
            except Exception as exc:  # noqa: BLE001 — task boundary
                logger.exception("Queued task failed.")
                fut.set_exception(exc)

    def _service_main(self) -> None:
        try:
            with Camera(self.cfg.camera) as cam, HandTracker(self.cfg.tracker) as tracker:
                self._running = True
                try:
                    self._loop(cam, tracker)
                finally:
                    self._running = False
        except CameraError as exc:
            self._last_error = str(exc)
            logger.error("%s", exc)
        except Exception as exc:  # noqa: BLE001 — service boundary
            self._last_error = f"Unexpected error: {exc}"
            logger.exception("Tracking service crashed.")
        finally:
            self._running = False
            self._flush_tasks_after_stop()
            try:
                self.mouse.reset()  # never leave a mouse button pressed
            except Exception:  # pragma: no cover — shutdown safety net
                logger.exception("Error while releasing the mouse button.")

    def _flush_tasks_after_stop(self) -> None:
        """Answer queued tasks once the loop has ended (they run inline)."""
        while True:
            try:
                fn, fut = self._task_q.get_nowait()
            except queue.Empty:
                return
            try:
                fut.set_result(fn())
            except Exception as exc:  # noqa: BLE001
                fut.set_exception(exc)

    def _loop(self, cam, tracker):
        fail_streak = 0
        last_time = time.monotonic()
        while not self._stop_evt.is_set():
            self._drain_tasks()

            frame = cam.read()
            if frame is None:
                fail_streak += 1
                if fail_streak >= self.cfg.camera.max_read_retries:
                    self._last_error = (
                        f"Camera feed lost after {fail_streak} failed reads."
                    )
                    logger.error("%s", self._last_error)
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
                self._last_error = "Mouse failsafe triggered (cursor in a screen corner)."
                return

            self._publish_frame(frame)

        # graceful stop — release any held button
        self.mouse.reset()

    # ------------------------------------------------------------------
    # frame publishing (MJPEG + snapshot)
    # ------------------------------------------------------------------
    def _publish_frame(self, frame) -> None:
        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        )
        if ok:
            with self._jpeg_lock:
                self._jpeg = buf.tobytes()

    def _placeholder(self) -> bytes:
        """A pretty 'camera offline' image shown when tracking is stopped."""
        if self._placeholder_jpeg is None:
            h, w = 720, 1280
            img = np.zeros((h, w, 3), dtype=np.uint8)
            for y in range(h):  # subtle vertical gradient  #0b0b14 → #12121f
                t = y / h
                img[y, :] = (int(11 + 7 * t), int(11 + 7 * t), int(20 + 13 * t))
            text = "CAMERA OFFLINE"
            scale, thick = 1.4, 3
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            cv2.putText(img, text, ((w - tw) // 2, h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, (90, 90, 120), thick, cv2.LINE_AA)
            sub = "press start to begin tracking"
            (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)
            cv2.putText(img, sub, ((w - sw) // 2, h // 2 + 44), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (70, 70, 95), 1, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            self._placeholder_jpeg = buf.tobytes() if ok else b""
        return self._placeholder_jpeg

    @property
    def latest_jpeg(self) -> bytes:
        with self._jpeg_lock:
            if self._jpeg is not None:
                return self._jpeg
        return self._placeholder()

    # ------------------------------------------------------------------
    # snapshot for the dashboard
    # ------------------------------------------------------------------
    def snapshot(self) -> dict:
        with self._snapshot_lock:
            labels = dict(self._last_labels)
        vol = self.volume.get_percent()
        gesture_meta = [
            {
                "name": g.name,
                "command": g.command,
                "pattern": g.pattern_str(),
            }
            for g in self.profile.custom_gestures
        ]
        return {
            "running": self._running,
            "error": self._last_error,
            "fps": round(self._fps, 1) if self._running else 0.0,
            "mirror": self.cfg.camera.mirror,
            "hands": labels,
            "gesture_colors": GESTURE_HEX,
            "profile": {
                "name": self.profile.name,
                "loaded": self._profile_loaded,
                "calibrated": self.profile.calibrated,
                "custom_gestures": gesture_meta,
            },
            "volume": {"available": self.volume.available,
                       "enabled": self.volume.enabled,
                       "percent": vol},
            "brightness": {"available": self.brightness.available,
                           "enabled": self.brightness.live,
                           "percent": self.brightness.percent},
            "subsystems": {
                "mouse": self.cfg.mouse.enabled,
                "volume": self.volume.enabled,
                "brightness": self.brightness.live,
            },
            "settings": self.settings.web_state(),
        }

    # ------------------------------------------------------------------
    # settings-mode entry points (web dashboard)
    # ------------------------------------------------------------------
    def _enter_settings(self):
        """Open the settings mode: control suspended, recorder armed."""
        self.settings.enter()
        self.mouse.reset()
        self._pinch_active = False
        self._hands.clear()

    def _exit_settings(self):
        self.settings.exit()
        self._hands.clear()  # fresh hysteresis after the pause

    # ------------------------------------------------------------------
    # settings mode frame
    # ------------------------------------------------------------------
    def _settings_frame(self, frame, hands, tracker, timestamp):
        for hand in hands:
            tracker.draw(frame, hand)
        primary = self._primary_hand(hands)
        pts = primary.points if primary is not None else None
        actions = self.settings.on_frame(frame, pts, timestamp)
        if "rebuild" in actions:
            self._apply_profile()
            logger.info("Detection thresholds updated from the profile.")
        self._last_labels = {"Right": None, "Left": None}

    # ------------------------------------------------------------------
    # per-frame processing
    # ------------------------------------------------------------------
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

        # 4. dashboard overlay (light — the web UI shows the full panels)
        self._draw_hud(frame, results)

        labels = {}
        for handedness in ("Right", "Left"):
            entry = results.get(handedness)
            labels[handedness] = (
                {"gesture": (entry[1].custom or entry[1].stable.value),
                 "kind": entry[1].stable.value}
                if entry else None
            )
        with self._snapshot_lock:
            self._last_labels = labels

    # ------------------------------------------------------------------
    # gesture commands
    # ------------------------------------------------------------------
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
        if not (self.mouse.available and self.cfg.mouse.enabled):
            return None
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

    # ------------------------------------------------------------------
    # on-video overlay (kept minimal — the dashboard shows the full HUD)
    # ------------------------------------------------------------------
    def _draw_hud(self, frame, results):
        if (not self.brightness.available
                and self.brightness.live
                and self.brightness.percent < 100):
            hud.draw_dimming_overlay(frame, self.brightness.overlay_alpha())

        for hand, result in results.values():
            wrist = hand.points[WRIST]
            label = result.custom or result.stable.value
            hud.draw_gesture_label(
                frame, (wrist[0] * frame.shape[1], wrist[1] * frame.shape[0]),
                label, GESTURE_COLORS[result.stable],
            )
