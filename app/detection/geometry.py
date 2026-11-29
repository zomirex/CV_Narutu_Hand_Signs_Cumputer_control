r"""Pure-numpy hand geometry helpers (no I/O — fully unit-testable).

Landmark indices follow the MediaPipe Hands 21-point convention::

                     8   12  16  20
                     7   11  15  19
                     6   10  14  18
                 5   4   9   13  17
                  \ 3    8        |
                   2 \           |
                     1          0 (wrist)
"""

import numpy as np

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERS = ("thumb", "index", "middle", "ring", "pinky")

# (base, vertex, tip) triplets used for the extension angle of each finger.
# For the four fingers the vertex is the PIP joint, for the thumb the MCP.
_EXTENSION_TRIPLETS = {
    "thumb": (THUMB_CMC, THUMB_MCP, THUMB_TIP),
    "index": (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_TIP),
}


def landmarks_to_array(hand_landmarks):
    """Convert MediaPipe landmarks into a plain ``(21, 3)`` float array."""
    pts = np.empty((21, 3), dtype=np.float64)
    for i, lm in enumerate(hand_landmarks.landmark):
        pts[i, 0] = lm.x
        pts[i, 1] = lm.y
        pts[i, 2] = lm.z
    return pts


def joint_angle(a, b, c):
    """Interior angle (degrees) at point *b* of the triangle ``a-b-c``."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    ba = a - b
    bc = c - b
    norm = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if norm < 1e-12:
        return 180.0
    cos_angle = float(np.dot(ba, bc)) / norm
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def hand_scale(pts):
    """Reference size of the hand: distance wrist -> middle finger MCP.

    Used to normalize distances so thresholds do not depend on how far the
    hand is from the camera.
    """
    return max(float(np.linalg.norm(pts[WRIST] - pts[MIDDLE_MCP])), 1e-6)


def extension_angles(pts):
    """Extension angle (degrees) of each finger — ~180 open, <<120 folded."""
    return {
        name: joint_angle(pts[i], pts[j], pts[k])
        for name, (i, j, k) in _EXTENSION_TRIPLETS.items()
    }


def pinch_ratio(pts):
    """Thumb-tip <-> index-tip distance normalized by :func:`hand_scale`."""
    return float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_TIP])) / hand_scale(pts)


def palm_center(pts):
    """Mean of the palm-defining landmarks (wrist + the four finger MCPs)."""
    return pts[[WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]].mean(axis=0)
