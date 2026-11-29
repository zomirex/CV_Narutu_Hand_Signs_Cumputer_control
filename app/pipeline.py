"""Main pipeline: camera → hand tracking → gestures → computer control."""

import logging
import time

import cv2

from .camera import Camera, CameraError
from .config import AppConfig
from .control.brightness import BrightnessController
from .control.mouse import FailsafeTriggered, MouseController
from .control.volume import VolumeController
from .detection.finger_state import FingerStateEstimator
from .detection.gesture_classifier import Gesture, GestureClassifier
from .detection.geometry import INDEX_TIP, THUMB_TIP, WRIST
from .detection.hand_tracker import HandTracker
from .ui import hud

logger = logging.getLogger(__name__)

GESTURE_COLORS = {
    Gesture.NONE: (120, 120, 120),
    Gesture.FIST: (0, 140, 255),
    Gesture.POINT: (60, 220, 60),
    Gesture.PEACE: (60, 220, 60),
    Gesture.PINCH: (70, 120, 255),
    Gesture.OPEN_PALM: (210, 130, 60),
}
MOUSE_GESTURES = (Gesture.POINT, Gesture.PINCH, Gesture.PEACE)
GESTURE_HINTS = (
    "POINT: cursor",
    "PINCH: click/drag",
    "PEACE: scroll",
    "LEFT fist-drag: volume",
    "RIGHT fist-drag: brightness",
    "ESC/Q: quit",
)


class _HandRuntime:
    """Per-hand state carried between frames (hysteresis, debounce, anchors)."""

    def __init__(self, gesture_cfg):
        self.fingers = FingerStateEstimator(
            gesture_cfg.extend_on_deg, gesture_cfg.extend_off_deg
        )
        self.classifier = GestureClassifier(
            gesture_cfg.stable_frames, gesture_cfg.pinch_on, gesture_cfg.pinch_off
        )
        self.last_result = None
        self.last_stable = Gesture.NONE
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
        self._hands = {}
        self._pinch_active = False
        self._fps = 0.0

    # -- helpers -----------------------------------------------------------
    def _runtime(self, handedness):
        if handedness not in self._hands:
            self._hands[handedness] = _HandRuntime(self.cfg.gesture)
        return self._hands[handedness]

    # -- main loop -----------------------------------------------------------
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
                self._process_frame(frame, hands, tracker, now)
            except FailsafeTriggered:
                logger.info("Mouse failsafe triggered (cursor in a screen corner) — stopping.")
                return

            cv2.imshow(self.cfg.window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                logger.info("Exit requested from keyboard.")
                return

    # -- per-frame processing -------------------------------------------------
    def _process_frame(self, frame, hands, tracker, timestamp):
        frame_h = frame.shape[0]

        # 1. classify every visible hand
        seen = set()
        results = {}
        for hand in hands:
            runtime = self._runtime(hand.handedness)
            fingers = runtime.fingers.update(hand.points)
            runtime.last_result = result = runtime.classifier.classify(hand.points, fingers)
            if result.stable is not runtime.last_stable:
                runtime.last_stable = result.stable
                runtime.clear_anchors()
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

    # -- HUD --------------------------------------------------------------------
    def _draw_hud(self, frame, results):
        if not self.brightness.available and self.brightness.percent < 100:
            hud.draw_dimming_overlay(frame, self.brightness.overlay_alpha())

        lines = []
        for handedness in ("Right", "Left"):
            entry = results.get(handedness)
            if entry:
                label = entry[1].stable.value
                lines.append((f"{handedness} hand: {label}", GESTURE_COLORS[entry[1].stable]))
            else:
                lines.append((f"{handedness} hand: -", (120, 120, 120)))
        lines.append((f"FPS: {self._fps:5.1f}", (200, 200, 200)))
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
            hud.draw_gesture_label(
                frame, (wrist[0] * w, wrist[1] * h), result.stable.value,
                GESTURE_COLORS[result.stable],
            )
