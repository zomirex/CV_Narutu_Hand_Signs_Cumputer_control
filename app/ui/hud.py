"""HUD drawing helpers (status panel, gesture labels, bars, dimming overlay)."""

import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_dimming_overlay(frame, alpha):
    """Darken the whole frame by ``alpha`` (0..1) — virtual brightness fallback."""
    if alpha <= 0.0:
        return frame
    alpha = min(float(alpha), 1.0)
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0.0, frame)
    return frame


def draw_status_panel(frame, lines, origin=(12, 28), line_height=26):
    """Draw a list of ``(text, color)`` lines in the top-left corner."""
    for i, (text, color) in enumerate(lines):
        y = origin[1] + i * line_height
        cv2.putText(frame, text, (origin[0], y), FONT, 0.6, color, 1, cv2.LINE_AA)


def draw_gesture_label(frame, xy, text, color):
    """Draw a gesture label above an anchor point (in frame pixels)."""
    x, y = int(xy[0]) - 40, int(xy[1]) - 18
    cv2.putText(frame, text, (x, y), FONT, 0.8, color, 2, cv2.LINE_AA)


def draw_bar(frame, origin, width, label, percent, color, unavailable=False):
    """Draw a horizontal percentage bar with a caption.

    ``origin`` is the top-left corner; the caption lands under the bar.
    """
    x, y = origin[0], origin[1]
    height = 12
    if unavailable:
        cv2.putText(
            frame, f"{label}: N/A", (x, y + height - 1), FONT, 0.55,
            (140, 140, 140), 1, cv2.LINE_AA,
        )
        return
    percent = min(max(percent, 0), 100)
    filled = int(width * percent / 100.0)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (60, 60, 60), -1)
    cv2.rectangle(frame, (x, y), (x + filled, y + height), color, -1)
    cv2.putText(
        frame, f"{label}: {int(percent)}%", (x, y + height + 18), FONT, 0.55,
        color, 1, cv2.LINE_AA,
    )


def draw_help_footer(frame, hints):
    """Draw a one-line hint bar at the bottom of the frame."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 26), (w, h), (0, 0, 0), -1)
    cv2.putText(
        frame, "  |  ".join(hints), (10, h - 8), FONT, 0.45,
        (200, 200, 200), 1, cv2.LINE_AA,
    )
