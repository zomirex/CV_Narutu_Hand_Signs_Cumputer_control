"""Main pipeline: camera → hand tracking (gesture engine lands in the next step)."""

import logging
import time

import cv2

from .camera import Camera, CameraError
from .config import AppConfig
from .detection.hand_tracker import HandTracker
from .ui import hud

logger = logging.getLogger(__name__)

APP_HINTS = ("Hand tracking active", "ESC/Q: quit")


class HandControlApp:
    """Camera loop with hand tracking and the HUD (more layers arrive soon)."""

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self._fps = 0.0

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

    def _draw_hud(self, frame, hands, tracker):
        lines = []
        for handedness in ("Right", "Left"):
            match = [h for h in hands if h.handedness == handedness]
            if match:
                tracker.draw(frame, match[0])
                lines.append((f"{handedness} hand: detected", (60, 220, 60)))
            else:
                lines.append((f"{handedness} hand: -", (120, 120, 120)))
        lines.append((f"FPS: {self._fps:5.1f}", (200, 200, 200)))
        hud.draw_status_panel(frame, lines)
        hud.draw_help_footer(frame, APP_HINTS)
