"""Main pipeline: camera → hand tracking → stable gesture recognition."""

import logging
import time

import cv2

from .camera import Camera, CameraError
from .config import AppConfig
from .detection.finger_state import FingerStateEstimator
from .detection.gesture_classifier import Gesture, GestureClassifier
from .detection.geometry import WRIST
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
GESTURE_HINTS = (
    "FIST / POINT / PEACE / PINCH / OPEN PALM",
    "ESC/Q: quit",
)


class _HandRuntime:
    """Per-hand state carried between frames (hysteresis + debounce)."""

    def __init__(self, gesture_cfg):
        self.fingers = FingerStateEstimator(
            gesture_cfg.extend_on_deg, gesture_cfg.extend_off_deg
        )
        self.classifier = GestureClassifier(
            gesture_cfg.stable_frames, gesture_cfg.pinch_on, gesture_cfg.pinch_off
        )
        self.last_result = None
        self.last_stable = Gesture.NONE


class HandControlApp:
    """Camera loop with hand tracking, stable gestures and the HUD."""

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self._hands = {}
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
            if self.cfg.show_hud:
                self._draw_hud(frame, hands, tracker)

            cv2.imshow(self.cfg.window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                logger.info("Exit requested from keyboard.")
                return

    # -- per-frame -------------------------------------------------------------
    def _draw_hud(self, frame, hands, tracker):
        results = {}
        for hand in hands:
            runtime = self._runtime(hand.handedness)
            fingers = runtime.fingers.update(hand.points)
            runtime.last_result = result = runtime.classifier.classify(hand.points, fingers)
            results[hand.handedness] = (hand, result)
            tracker.draw(frame, hand)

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
        hud.draw_help_footer(frame, GESTURE_HINTS)

        h, w = frame.shape[:2]
        for hand, result in results.values():
            wrist = hand.points[WRIST]
            hud.draw_gesture_label(
                frame, (wrist[0] * w, wrist[1] * h), result.stable.value,
                GESTURE_COLORS[result.stable],
            )
