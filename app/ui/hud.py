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


# ----------------------------------------------------------------------
# Settings mode overlays (menu box, countdown, recording progress)
# ----------------------------------------------------------------------
def _text_width(text, scale):
    return cv2.getTextSize(text, FONT, scale, 1)[0][0]


def draw_settings_panel(frame, lines, title=None, origin=(12, 64)):
    """A boxed menu/list panel in the top-left corner (ASCII text only)."""
    scale = 0.55
    texts = list(lines)
    widths = [_text_width(t, scale) for t in texts]
    if title:
        widths.append(_text_width(title, scale))
    box_w = max(widths + [220]) + 28
    box_h = 26 * (len(texts) + (1 if title else 0)) + 16
    x, y = origin
    top, bottom = y - 22, y + box_h - 6
    cv2.rectangle(frame, (x - 8, top), (x + box_w, bottom), (28, 28, 28), -1)
    cv2.rectangle(frame, (x - 8, top), (x + box_w, bottom), (95, 95, 95), 1)
    ty = y
    if title:
        cv2.putText(frame, title, (x, ty), FONT, scale, (120, 220, 120), 1, cv2.LINE_AA)
        ty += 26
    for text in texts:
        cv2.putText(frame, text, (x, ty), FONT, scale, (230, 230, 230), 1, cv2.LINE_AA)
        ty += 26


def draw_center_banner(frame, text, subtext="", color=(90, 255, 90)):
    """Big centered text with a dark backing box (and an optional sub-line)."""
    h, w = frame.shape[:2]
    scale, thick = 1.05, 2
    tw = _text_width(text, scale)
    sw = _text_width(subtext, 0.6) if subtext else 0
    box_w = max(tw, sw) + 60
    x1 = int(w / 2 - box_w / 2)
    y1 = int(h * 0.38)
    box_h = 70 + (28 if subtext else 0)
    cv2.rectangle(frame, (x1, y1 - 42), (x1 + box_w, y1 + box_h - 42), (25, 25, 25), -1)
    cv2.rectangle(frame, (x1, y1 - 42), (x1 + box_w, y1 + box_h - 42), (95, 95, 95), 1)
    cv2.putText(frame, text, (int(w / 2 - tw / 2), y1), FONT, scale, color, thick, cv2.LINE_AA)
    if subtext:
        cv2.putText(frame, subtext, (int(w / 2 - sw / 2), y1 + 30), FONT, 0.6,
                    (225, 225, 225), 1, cv2.LINE_AA)


def draw_countdown(frame, seconds_left, text):
    """Get-ready countdown for a pose the user is about to hold."""
    draw_center_banner(
        frame,
        f"GET READY  {int(max(seconds_left, 1))}",
        f"next pose: {text}",
        color=(90, 200, 255),
    )


def draw_progress_bar(frame, fraction, color=(90, 255, 90)):
    """Centered horizontal bar showing recording progress (0..1)."""
    fraction = min(max(float(fraction), 0.0), 1.0)
    h, w = frame.shape[:2]
    bar_w = 320
    x = int(w / 2 - bar_w / 2)
    y = int(h * 0.55)
    cv2.rectangle(frame, (x, y), (x + bar_w, y + 14), (70, 70, 70), -1)
    cv2.rectangle(frame, (x, y), (x + int(bar_w * fraction), y + 14), color, -1)
    cv2.rectangle(frame, (x, y), (x + bar_w, y + 14), (210, 210, 210), 1)
