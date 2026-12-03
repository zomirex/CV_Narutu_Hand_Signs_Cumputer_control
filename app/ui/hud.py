"""On-video overlay drawing (modern, minimal — the web dashboard carries the
full HUD panels; the frame keeps only what must be glued to the pixels:
hand-skeleton gesture chips, calibration countdown/progress and the mode
badge).

All text on frames stays ASCII because OpenCV's Hershey fonts have no
Unicode/Persian glyphs — every translated string lives in the web UI.
"""

import cv2

FONT = cv2.FONT_HERSHEY_SIMPLEX

# palette (BGR) — mirrors the dashboard's accent colours
INK = (18, 16, 26)            # near-black panel fill
STROKE = (64, 60, 82)         # panel border
BRIGHT = (242, 240, 250)      # primary text
MUTED = (168, 162, 190)       # secondary text
ACCENT = (250, 208, 105)      # warm accent (banner)
ACCENT_2 = (240, 200, 90)


# ----------------------------------------------------------------------
# small drawing primitives
# ----------------------------------------------------------------------
def _text_width(text, scale, thick=1):
    return cv2.getTextSize(text, FONT, scale, thick)[0][0]


def _round_rect(frame, pt1, pt2, color, radius, thickness=-1):
    """A rectangle with rounded corners (filled when thickness == -1)."""
    x1, y1 = pt1
    x2, y2 = pt2
    r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if thickness == -1:
        cv2.rectangle(frame, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(frame, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r),
                       (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(frame, (cx, cy), r, color, -1)
    else:
        cv2.line(frame, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.line(frame, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.line(frame, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.line(frame, (x2, y1 + r), (x2, y2 - r), color, thickness)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r),
                       (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.ellipse(frame, (cx, cy), (r, r), 0, 0, 360, color, thickness)


def _alpha_panel(frame, pt1, pt2, fill=INK, alpha=0.62, radius=14,
                 border=STROKE):
    """Semi-transparent rounded panel with a hairline border."""
    overlay = frame.copy()
    _round_rect(overlay, pt1, pt2, fill, radius)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0.0, frame)
    _round_rect(frame, pt1, pt2, border, radius, thickness=1)


# ----------------------------------------------------------------------
# live overlays
# ----------------------------------------------------------------------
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


def draw_gesture_label(frame, xy, text, color):
    """A glowing pill chip with the gesture name above an anchor point."""
    scale, thick = 0.62, 2
    tw = _text_width(text, scale, thick)
    pad_x, pad_y = 16, 10
    chip_h = 26 + 2 * pad_y
    cx = int(xy[0])
    top = int(xy[1]) - 46 - chip_h
    x1, y1 = cx - (tw + 2 * pad_x) // 2, max(top, 8)
    x2, y2 = x1 + tw + 2 * pad_x, y1 + chip_h
    # soft glow under the chip
    overlay = frame.copy()
    _round_rect(overlay, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), color, 16)
    cv2.addWeighted(overlay, 0.22, frame, 0.78, 0.0, frame)
    # chip body
    _alpha_panel(frame, (x1, y1), (x2, y2), fill=INK, alpha=0.72, radius=13)
    _round_rect(frame, (x1, y1), (x2, y2), color, 13, thickness=2)
    ty = y1 + pad_y + 20
    cv2.putText(frame, text, (x1 + pad_x, ty), FONT, scale, color, thick, cv2.LINE_AA)


def draw_mode_badge(frame, text):
    """A small 'SETTINGS MODE' / 'RESULT' badge in the top-left corner."""
    scale, thick = 0.55, 1
    tw = _text_width(text, scale, thick)
    x1, y1, x2, y2 = 18, 16, 18 + tw + 30, 16 + 34
    _alpha_panel(frame, (x1, y1), (x2, y2), radius=17)
    cv2.circle(frame, (x1 + 16, (y1 + y2) // 2), 4, ACCENT, -1)
    cv2.putText(frame, text, (x1 + 28, y1 + 23), FONT, scale, BRIGHT, thick, cv2.LINE_AA)


# ----------------------------------------------------------------------
# settings / calibration overlays
# ----------------------------------------------------------------------
def draw_settings_panel(frame, lines, title=None, origin=(16, 60)):
    """A boxed list panel (terminal front-end / result tables)."""
    scale = 0.55
    texts = list(lines)
    widths = [_text_width(t, scale) for t in texts]
    if title:
        widths.append(_text_width(title, scale))
    box_w = max(widths + [220]) + 34
    box_h = 25 * (len(texts) + (1 if title else 0)) + 20
    x, y = origin
    _alpha_panel(frame, (x, y), (x + box_w, y + box_h), radius=12)
    ty = y + 24
    if title:
        cv2.putText(frame, title, (x + 16, ty), FONT, scale, (140, 235, 140),
                    1, cv2.LINE_AA)
        ty += 25
    for text in texts:
        cv2.putText(frame, text, (x + 16, ty), FONT, scale, BRIGHT, 1, cv2.LINE_AA)
        ty += 25


def draw_center_banner(frame, text, subtext="", color=ACCENT):
    """Big centered text on a frosted panel with an accent underline."""
    h, w = frame.shape[:2]
    scale, thick = 1.05, 3
    tw = _text_width(text, scale, thick)
    sw = _text_width(subtext, 0.6) if subtext else 0
    box_w = max(tw, sw) + 90
    x1 = int(w / 2 - box_w / 2)
    y1 = int(h * 0.34)
    box_h = 96 + (34 if subtext else 0)
    _alpha_panel(frame, (x1, y1), (x1 + box_w, y1 + box_h), alpha=0.66, radius=18)
    # accent underline
    _round_rect(frame, (x1 + 34, y1 + box_h - 14), (x1 + 34 + 64, y1 + box_h - 10),
                color, 2)
    cv2.putText(frame, text, (int(w / 2 - tw / 2), y1 + 52), FONT, scale,
                color, thick, cv2.LINE_AA)
    if subtext:
        cv2.putText(frame, subtext, (int(w / 2 - sw / 2), y1 + 84), FONT, 0.6,
                    BRIGHT, 1, cv2.LINE_AA)


def draw_countdown(frame, seconds_left, text):
    """Get-ready countdown for a pose the user is about to hold."""
    draw_center_banner(
        frame,
        f"GET READY  {int(max(seconds_left, 1))}",
        f"next pose: {text}",
        color=(170, 205, 255),
    )


def draw_progress_bar(frame, fraction, color=(90, 255, 140)):
    """Centered horizontal bar showing recording progress (0..1)."""
    fraction = min(max(float(fraction), 0.0), 1.0)
    h, w = frame.shape[:2]
    bar_w = 380
    x = int(w / 2 - bar_w / 2)
    y = int(h * 0.34) + 116
    _round_rect(frame, (x - 2, y - 2), (x + bar_w + 2, y + 16), STROKE, 9)
    _round_rect(frame, (x, y), (x + bar_w, y + 14), INK, 7)
    if fraction > 0.01:
        _round_rect(frame, (x, y), (x + int(bar_w * fraction), y + 14), color, 7)
