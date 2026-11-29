"""Webcam access with clear error handling and guaranteed resource release."""

import logging

import cv2

logger = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or is not open yet."""


class Camera:
    """Thin wrapper around ``cv2.VideoCapture`` used as a context manager."""

    def __init__(self, cfg):
        self._cfg = cfg
        self._cap = None

    def open(self):
        self._cap = cv2.VideoCapture(self._cfg.camera_id)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = None
            raise CameraError(
                f"Cannot open camera #{self._cfg.camera_id}. "
                "Make sure it is connected and not used by another app."
            )
        # Best-effort resolution request; the camera keeps its own
        # supported resolution if these values are not available.
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._cfg.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._cfg.height)
        logger.info(
            "Camera #%s opened (%sx%s requested).",
            self._cfg.camera_id, self._cfg.width, self._cfg.height,
        )

    def read(self):
        """Return one BGR frame, or ``None`` on a transient read failure."""
        if self._cap is None:
            raise CameraError("Camera is not open. Use it as a context manager.")
        ok, frame = self._cap.read()
        return frame if ok else None

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc_info):
        self.close()
        return False
