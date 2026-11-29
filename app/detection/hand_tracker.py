"""MediaPipe Hands wrapper.

Handedness note: MediaPipe determines Left/Right assuming a *mirrored*
(selfie-style) image. The pipeline flips the frame before calling
:meth:`HandTracker.process`, therefore the reported label matches the
user's real hand — no position-based guessing.
"""

import logging
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from .geometry import landmarks_to_array

logger = logging.getLogger(__name__)


@dataclass
class HandObservation:
    handedness: str        # "Left" / "Right" — the user's real hand
    points: np.ndarray     # (21, 3) landmark coordinates (normalized 0-1)
    raw_landmarks: object  # original MediaPipe landmarks — kept for drawing


class HandTracker:
    def __init__(self, cfg):
        self._mp_hands = mp.solutions.hands
        self._drawing = mp.solutions.drawing_utils
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=cfg.max_hands,
            min_detection_confidence=cfg.detection_confidence,
            min_tracking_confidence=cfg.tracking_confidence,
        )

    def process(self, frame_bgr):
        """Detect hands in a BGR frame and return a list of observations."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)
        hands = []
        if results.multi_hand_landmarks:
            for landmarks, handedness in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                label = handedness.classification[0].label
                hands.append(
                    HandObservation(label, landmarks_to_array(landmarks), landmarks)
                )
        return hands

    def draw(self, frame, hand):
        """Draw the landmark skeleton of one hand onto the frame."""
        self._drawing.draw_landmarks(frame, hand.raw_landmarks, self._mp_hands.HAND_CONNECTIONS)

    def close(self):
        self._hands.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
        return False
