"""Logic tests that need no camera, no GUI and no screen.

Run with::

    python -m tests.test_logic      # standalone runner
    pytest tests/                   # if pytest is installed

Everything hand-related is tested on synthetic landmark sets built by
:func:`make_hand`, so the whole gesture pipeline can be verified in CI.
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from app.camera import Camera, CameraError
from app.config import AppConfig, MouseConfig
from app.control.brightness import BrightnessController
from app.control.mouse import MouseController
from app.control.volume import VolumeController
from app.detection.finger_state import FingerStateEstimator
from app.detection.geometry import (
    FINGERS,
    INDEX_TIP,
    INDEX_MCP,
    MIDDLE_MCP,
    THUMB_TIP,
    WRIST,
    extension_angles,
    hand_scale,
    joint_angle,
    pinch_ratio,
)
from app.detection.gesture_classifier import Gesture, GestureClassifier
from app.detection.one_euro import OneEuroFilter

TOL = 1e-6


# ----------------------------------------------------------------------
# Synthetic hand construction
# ----------------------------------------------------------------------
def _unit2(x, y):
    n = math.hypot(x, y)
    return np.array([x / n, y / n, 0.0])


def _rotate(v, degrees):
    t = math.radians(degrees)
    c, s = math.cos(t), math.sin(t)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], 0.0])


def _chain(base, direction, lengths, bend_deg):
    """Return 4 points: p0=base; first segment along `direction`,
    remaining segments bent by `bend_deg` (0 = straight finger)."""
    d = _unit2(*direction)
    d2 = _rotate(d, bend_deg) if bend_deg else d
    p0 = np.asarray(base, dtype=float)
    p1 = p0 + d * lengths[0]
    p2 = p1 + d2 * lengths[1]
    p3 = p2 + d2 * lengths[2]
    return p0, p1, p2, p3


def make_hand(extended=None, bend_overrides=None, thumb_tip=None, index_tip=None):
    """Build a synthetic (21, 3) landmark set.

    extended: dict finger -> bool (default: all folded)
    bend_overrides: dict finger -> custom bend in degrees
    thumb_tip / index_tip: optional explicit tip positions (for pinch poses)
    """
    extended = extended or {}
    bend = dict.fromkeys(FINGERS, 130.0)
    for name in FINGERS:
        if extended.get(name):
            bend[name] = 0.0
    if bend_overrides:
        bend.update(bend_overrides)

    pts = np.zeros((21, 3))
    wrist = np.array([320.0, 420.0, 0.0])
    pts[WRIST] = wrist

    # thumb grows up-left from the wrist
    t = _chain(wrist + np.array([15.0, -10.0, 0.0]), (-0.55, -0.84), (36, 30, 26), bend["thumb"])
    pts[1], pts[2], pts[3], pts[THUMB_TIP] = t

    # the four fingers grow straight up from the palm
    fingers = [
        ("index", 5, np.array([300.0, 340.0, 0.0]), (38, 26, 20)),
        ("middle", 9, np.array([330.0, 335.0, 0.0]), (40, 28, 22)),
        ("ring", 13, np.array([360.0, 340.0, 0.0]), (36, 25, 19)),
        ("pinky", 17, np.array([388.0, 350.0, 0.0]), (28, 20, 15)),
    ]
    for name, base_idx, base, lengths in fingers:
        chain = _chain(base, (0.0, -1.0), lengths, bend[name])
        pts[base_idx], pts[base_idx + 1], pts[base_idx + 2], pts[base_idx + 3] = chain

    if thumb_tip is not None:
        pts[THUMB_TIP] = _as_point(thumb_tip)
    if index_tip is not None:
        pts[INDEX_TIP] = _as_point(index_tip)
    return pts


def _as_point(p):
    """Accept (x, y) or (x, y, z); always return a 3D float array."""
    p = tuple(float(v) for v in p)
    if len(p) == 2:
        p += (0.0,)
    return np.asarray(p, dtype=float)


def classify_n(classifier, pts, n):
    """Feed the same hand ``n`` frames; return the last GestureResult."""
    est = FingerStateEstimator()
    result = None
    for _ in range(n):
        result = classifier.classify(pts, est.update(pts))
    return result


# ----------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------
def test_joint_angle_collinear_and_right():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    straight = np.array([2.0, 0.0, 0.0])
    right = np.array([1.0, 1.0, 0.0])
    assert abs(joint_angle(a, b, straight) - 180.0) < TOL
    assert abs(joint_angle(a, b, right) - 90.0) < TOL


def test_joint_angle_degenerate():
    a = np.array([1.0, 1.0, 1.0])
    assert joint_angle(a, a, a) == 180.0  # zero-length sides -> no angle


def test_hand_scale_matches_wrist_middle_mcp_distance():
    pts = make_hand({name: True for name in FINGERS})
    expected = float(np.linalg.norm(pts[WRIST] - pts[MIDDLE_MCP]))
    assert abs(hand_scale(pts) - expected) < TOL


def test_extension_angles_open_vs_fist():
    open_pts = make_hand({name: True for name in FINGERS})
    angles_open = extension_angles(open_pts)
    assert all(a > 150.0 for a in angles_open.values()), angles_open

    fist_pts = make_hand()
    angles_fist = extension_angles(fist_pts)
    assert all(a < 120.0 for a in angles_fist.values()), angles_fist


def test_pinch_ratio_small_when_touching():
    pts = make_hand(thumb_tip=(340.0, 300.0), index_tip=(342.0, 302.0))
    assert pinch_ratio(pts) < 0.10, pinch_ratio(pts)


# ----------------------------------------------------------------------
# finger state estimator
# ----------------------------------------------------------------------
def test_finger_states_open_hand():
    est = FingerStateEstimator()
    state = est.update(make_hand({name: True for name in FINGERS}))
    assert all(state.values()), state


def test_finger_states_fist():
    est = FingerStateEstimator()
    state = est.update(make_hand())
    assert not any(state.values()), state


def test_finger_state_hysteresis_band():
    """An angle of ~135 deg must keep the previous state."""
    est = FingerStateEstimator()
    assert est.update(make_hand())["index"] is False        # folded
    # index bent by 45 deg -> MCP-PIP-TIP angle ~135 deg (inside the band)
    assert est.update(make_hand(bend_overrides={"index": 45}))["index"] is False
    assert est.update(make_hand({"index": True}))["index"] is True   # 180 deg
    # back into the band -> must stay extended
    assert est.update(make_hand(bend_overrides={"index": 45}))["index"] is True


# ----------------------------------------------------------------------
# gesture classifier
# ----------------------------------------------------------------------
def test_classifier_open_palm_and_fist():
    classifier = GestureClassifier()
    assert classify_n(classifier, make_hand({n: True for n in FINGERS}), 3).stable is Gesture.OPEN_PALM
    assert classify_n(classifier, make_hand(), 3).stable is Gesture.FIST


def test_classifier_point_and_peace():
    classifier = GestureClassifier()
    point = make_hand({"index": True})
    assert classify_n(classifier, point, 3).stable is Gesture.POINT
    peace = make_hand({"index": True, "middle": True})
    assert classify_n(classifier, peace, 3).stable is Gesture.PEACE


def test_classifier_pinch_detected_immediately():
    classifier = GestureClassifier()
    pts = make_hand(thumb_tip=(340.0, 300.0), index_tip=(342.0, 302.0))
    result = classify_n(classifier, pts, 1)
    assert result.pinch_active is True
    assert classify_n(classifier, pts, 3).stable is Gesture.PINCH


def test_classifier_pinch_hysteresis():
    classifier = GestureClassifier()
    touch = make_hand(thumb_tip=(340.0, 300.0), index_tip=(342.0, 302.0))
    apart = make_hand(thumb_tip=(280.0, 300.0), index_tip=(342.0, 302.0))
    assert classify_n(classifier, touch, 1).pinch_active is True
    # half-way apart (between on and off): must remain engaged
    middle = make_hand(thumb_tip=(310.0, 300.0), index_tip=(342.0, 302.0))
    assert classify_n(classifier, middle, 1).pinch_active is True
    # clearly apart: released
    assert classify_n(classifier, apart, 1).pinch_active is False


def test_classifier_debounce():
    classifier = GestureClassifier(stable_frames=3)
    point = make_hand({"index": True})
    est = FingerStateEstimator()
    labels = [classifier.classify(point, est.update(point)).stable for _ in range(4)]
    assert labels == [Gesture.NONE, Gesture.NONE, Gesture.POINT, Gesture.POINT], labels

    # a single noisy frame (fist) must NOT flip the stable label back
    noisy = make_hand()
    result = classifier.classify(noisy, est.update(noisy))
    assert result.raw is Gesture.FIST
    assert result.stable is Gesture.POINT


def test_classifier_reset():
    classifier = GestureClassifier()
    classify_n(classifier, make_hand(), 3)
    classifier.reset()
    assert classifier.classify(
        make_hand(), FingerStateEstimator().update(make_hand())
    ).stable is Gesture.NONE


# ----------------------------------------------------------------------
# One-Euro filter
# ----------------------------------------------------------------------
def test_one_euro_smoothing_and_convergence():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    t = 0.0
    assert f(0.0, t) == 0.0
    t += 1.0 / 30.0
    y1 = f(10.0, t)  # step input
    assert 0.0 < y1 < 10.0, y1
    for _ in range(200):
        t += 1.0 / 30.0
        y = f(10.0, t)
    assert y > 9.0, y


def test_one_euro_reset():
    f = OneEuroFilter()
    f(5.0, 0.0)
    f.reset()
    assert f._x.y is None and f._last_time is None


def test_one_euro_rejects_bad_cutoff():
    try:
        OneEuroFilter(min_cutoff=0.0)
    except ValueError:
        return
    raise AssertionError("min_cutoff=0 must raise ValueError")


# ----------------------------------------------------------------------
# controllers — graceful fallbacks (deterministic: disabled by config)
# ----------------------------------------------------------------------
def test_mouse_disabled_is_safe_noop():
    mouse = MouseController(MouseConfig(enabled=False))
    assert mouse.available is False
    mouse.move(0.5, 0.5)          # must not raise
    mouse.press_button()
    mouse.scroll_by(120.0)
    mouse.release_button()
    mouse.reset()


def test_volume_disabled_reports_na():
    volume = VolumeController(enabled=False)
    assert volume.available is False
    assert volume.get_percent() is None
    assert volume.set_percent(40) is None
    assert volume.adjust(10) is None


def test_brightness_virtual_fallback():
    brightness = BrightnessController(enabled=False)  # never touches hardware
    assert brightness.available is False
    assert brightness.percent == 100
    brightness.adjust(-30)
    assert brightness.percent == 70
    brightness.set_percent(120)  # clamped
    assert brightness.percent == 100
    assert 0.0 <= brightness.overlay_alpha() <= 1.0


def test_volume_enabled_does_not_crash_without_pycaw():
    volume = VolumeController(enabled=True)  # pycaw missing on Linux/CI
    assert isinstance(volume.available, bool)  # must simply report, not crash


# ----------------------------------------------------------------------
# camera
# ----------------------------------------------------------------------
def test_camera_read_before_open_raises():
    cam = Camera(AppConfig().camera)
    try:
        cam.read()
    except CameraError:
        return
    raise AssertionError("read() before open() must raise CameraError")


def test_camera_close_is_idempotent():
    cam = Camera(AppConfig().camera)
    cam.close()
    cam.close()


# ----------------------------------------------------------------------
# app assembly
# ----------------------------------------------------------------------
def test_hand_control_app_constructs_without_any_hardware():
    from app.pipeline import HandControlApp

    app = HandControlApp(AppConfig())
    assert app._pick_mouse_hand({}) is None
    assert app.mouse.available is False  # headless CI machine


if __name__ == "__main__":
    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    failures = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001 — test runner
            failures.append((name, exc))
            print(f"FAIL  {name}: {exc}")
    print(f"\n{len(tests) - len(failures)}/{len(tests)} tests passed.")
    if failures:
        sys.exit(1)
