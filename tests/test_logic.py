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
import tempfile
import time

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
from app.detection.gesture_classifier import Gesture, GestureClassifier, GestureResult
from app.detection.one_euro import OneEuroFilter
from app.settings.commands import build_registry
from app.settings.mode import SettingsSession
from app.settings.profile import CustomGesture, UserProfile
from app.settings.recorder import (
    CalibrationRecorder,
    derive_finger_thresholds,
    derive_pinch_thresholds,
)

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
# user normalization (per-finger thresholds from a profile)
# ----------------------------------------------------------------------
def test_finger_state_per_finger_override():
    """A per-finger pair beats the global pair — only for that finger."""
    # index angle ~145 deg: inside the global band (120..150) but above
    # the per-finger on-threshold 140 -> must read as extended.
    est = FingerStateEstimator(per_finger={"index": (140.0, 110.0)})
    assert est.update(make_hand(bend_overrides={"index": 35}))["index"] is True
    # the same angle keeps the global band behaviour for the other fingers:
    # middle/ring/pinky are folded (~50 deg) and stay folded either way.
    assert est.update(make_hand(bend_overrides={"index": 35}))["middle"] is False

    # and the band itself still applies for the overridden finger:
    # ~135 deg is between 110 and 140 -> previous state (True) is kept.
    assert est.update(make_hand(bend_overrides={"index": 45}))["index"] is True

    # without the override the very same 145 deg stays folded (hysteresis)
    est2 = FingerStateEstimator()
    assert est2.update(make_hand(bend_overrides={"index": 35}))["index"] is False


def test_finger_state_rejects_bad_per_finger():
    try:
        FingerStateEstimator(per_finger={"index": (110.0, 140.0)})
    except ValueError:
        return
    raise AssertionError("per-finger off >= on must raise ValueError")


def test_normalized_stiff_hand_open_palm():
    """A thumb that only opens to ~135 deg fails the default threshold but
    is detected once its own recorded (normalized) threshold is applied."""
    stiff = make_hand({"index": True, "middle": True, "ring": True, "pinky": True},
                      bend_overrides={"thumb": 45.0})   # thumb angle ~135 deg
    assert classify_n(GestureClassifier(), stiff, 3).stable is Gesture.NONE

    profile = UserProfile()
    for name in FINGERS:
        profile.fingers[name].set_thresholds(150.0, 120.0)
    profile.fingers["thumb"].set_thresholds(125.0, 105.0)  # recorded for this user
    est = FingerStateEstimator(150.0, 120.0, per_finger=profile.finger_thresholds())
    classifier = GestureClassifier()
    result = None
    for _ in range(3):
        result = classifier.classify(stiff, est.update(stiff))
    assert result.stable is Gesture.OPEN_PALM


def test_pipeline_auto_loads_default_profile():
    """profiles/default.json (saved via Settings) applies at startup."""
    from app.pipeline import HandControlApp

    with tempfile.TemporaryDirectory() as tmp:
        profile = UserProfile(name="default")
        profile.set_manual(on=140.0, off=110.0, pinch_on=0.30, pinch_off=0.55)
        profile.save(tmp)                       # -> tmp/default.json

        cfg = AppConfig()
        cfg.settings.profiles_dir = tmp
        cfg.auto_profile = True
        app = HandControlApp(cfg)
        assert app._profile_loaded is True
        assert abs(app._on - 140.0) < TOL and abs(app._off - 110.0) < TOL
        # the per-finger thresholds actually reach the estimator
        runtime = app._runtime("Right")
        assert runtime.fingers._per.get("index") == (140.0, 110.0)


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


# ----------------------------------------------------------------------
# settings — calibration recorder
# ----------------------------------------------------------------------
def test_recorder_min_max_with_trim():
    """Outlier frames are trimmed before min/max."""
    recorder = CalibrationRecorder(hold_seconds=1.0, min_samples=5, trim=0.10)
    recorder.start(now=0.0)

    def open_hand(index_bend=0.0):
        return make_hand({"index": True, "middle": True, "ring": True, "pinky": True},
                         bend_overrides={"thumb": 130.0, "index": index_bend})

    # 30 normal frames, index bend oscillating 0..5 degrees
    for i in range(30):
        recorder.feed(open_hand(index_bend=float(i % 6)), now=0.01 * i)
    # two glitch frames (index fully folded — a detection error)
    glitch = make_hand(bend_overrides={"thumb": 130.0})
    recorder.feed(glitch, now=0.40)
    recorder.feed(glitch, now=0.41)

    stats = recorder.result()
    angles = [extension_angles(open_hand(index_bend=b))["index"] for b in range(6)]
    glitch_angle = extension_angles(glitch)["index"]
    assert stats["fingers"]["index"]["min"] > glitch_angle + 20.0, stats
    assert min(angles) - TOL <= stats["fingers"]["index"]["min"] <= max(angles) + TOL
    assert stats["fingers"]["index"]["max"] <= 180.0 + TOL
    assert 0.0 <= stats["pinch"]["min"] <= stats["pinch"]["max"] <= 3.0


def test_recorder_hold_duration():
    """A recording only finishes after hold_seconds AND enough samples."""
    recorder = CalibrationRecorder(hold_seconds=2.0, min_samples=5)
    recorder.start(now=0.0)
    pts = make_hand({name: True for name in FINGERS})
    for i in range(4):  # not enough samples yet
        recorder.feed(pts, now=0.10 * i)
    assert recorder.finished(now=1.0) is False   # too few samples
    recorder.feed(pts, now=0.50)                  # 5th sample
    assert recorder.finished(now=1.5) is False    # time not up
    assert recorder.finished(now=2.0) is True
    assert abs(recorder.progress(now=2.0) - 1.0) < TOL


def test_derive_finger_thresholds():
    # clean case: on just below the extended minimum, off just above the fold
    on, off = derive_finger_thresholds({"min": 165.0, "max": 178.0},
                                        {"min": 60.0, "max": 100.0})
    assert abs(on - 155.0) < TOL, on
    assert abs(off - 110.0) < TOL, off
    assert off < on

    # stiff hand: margins overlap -> retry without margins
    on, off = derive_finger_thresholds({"min": 135.0, "max": 150.0},
                                        {"min": 80.0, "max": 125.0})
    assert abs(on - 135.0) < TOL, on
    assert abs(off - 125.0) < TOL, off

    # truly ambiguous finger -> left uncalibrated
    on, off = derive_finger_thresholds({"min": 110.0, "max": 120.0},
                                        {"min": 95.0, "max": 115.0})
    assert on is None and off is None


def test_derive_pinch_thresholds():
    on, off = derive_pinch_thresholds({"min": 0.15, "max": 0.25},
                                       {"min": 0.60, "max": 0.95})
    assert abs(on - 0.31) < TOL, on
    assert abs(off - 0.54) < TOL, off
    assert 0.0 < on < off
    # overlapping ranges -> uncalibrated
    on, off = derive_pinch_thresholds({"min": 0.30, "max": 0.55},
                                       {"min": 0.40, "max": 0.90})
    assert on is None and off is None


# ----------------------------------------------------------------------
# settings — user profiles
# ----------------------------------------------------------------------
def test_profile_save_load_roundtrip():
    profile = UserProfile(name="tester")
    profile.set_finger_extended("index", 160.0, 180.0)
    profile.set_finger_closed("index", 70.0, 100.0)
    profile.fingers["index"].set_thresholds(150.0, 110.0)
    profile.set_pinch_closed(0.15, 0.25)
    profile.set_pinch_open(0.60, 0.95)
    profile.pinch.set_thresholds(0.31, 0.54)
    gesture = CustomGesture(name="call_me",
                             fingers={"thumb": False, "index": True, "middle": True,
                                      "ring": False, "pinky": False},
                             command="volume_up")
    profile.add_custom(gesture)
    profile.bind_builtin_command("Open Palm", "media_playpause")

    with tempfile.TemporaryDirectory() as tmp:
        path = profile.save(tmp)
        assert os.path.isfile(path)
        assert UserProfile.list_profiles(tmp) == ["tester"]
        loaded = UserProfile.load("tester", tmp)
        assert loaded is not None
        assert loaded.as_dict() == profile.as_dict()
    assert UserProfile.load("missing", tmp) is None
    assert UserProfile.list_profiles("/nonexistent-dir") == []


def test_profile_manual_set_and_thresholds():
    profile = UserProfile()
    profile.set_manual(on=140.0, off=110.0, pinch_on=0.30, pinch_off=0.55)
    th = profile.finger_thresholds()
    assert len(th) == 5 and all(pair == (140.0, 110.0) for pair in th.values())
    assert profile.pinch_thresholds(0.32, 0.50) == (0.30, 0.55)
    assert abs(profile.global_thresholds(150.0, 120.0)[0] - 140.0) < TOL
    try:
        profile.set_manual(on=100.0, off=120.0, pinch_on=0.3, pinch_off=0.5)
    except ValueError:
        pass
    else:
        raise AssertionError("off >= on must raise ValueError")


# ----------------------------------------------------------------------
# settings — custom gestures in the classifier
# ----------------------------------------------------------------------
def test_classifier_custom_gesture():
    thumbs_up = CustomGesture(
        name="thumbs_up",
        fingers={"thumb": True, "index": False, "middle": False,
                 "ring": False, "pinky": False},
    )
    classifier = GestureClassifier(custom_patterns=[thumbs_up])
    hand = make_hand({"thumb": True})
    result = classify_n(classifier, hand, 3)
    assert result.stable is Gesture.CUSTOM, result
    assert result.custom == "thumbs_up"

    # built-ins are never shadowed by customs
    classifier2 = GestureClassifier(custom_patterns=[
        CustomGesture(name="fake_open", fingers={n: True for n in FINGERS})
    ])
    assert classify_n(classifier2, make_hand({n: True for n in FINGERS}), 3).stable \
        is Gesture.OPEN_PALM


def test_classifier_custom_angle_window():
    """Same finger pattern but a window that excludes the live angle."""
    windowed = CustomGesture(
        name="thumbs_low",
        fingers={"thumb": True, "index": False, "middle": False,
                 "ring": False, "pinky": False},
        angle_windows={"thumb": [100.0, 120.0]},
    )
    classifier = GestureClassifier(custom_patterns=[windowed])
    hand = make_hand({"thumb": True})  # thumb angle ~180 -> outside the window
    assert classify_n(classifier, hand, 3).stable is Gesture.NONE


def test_classifier_custom_debounce():
    """Two custom gestures must be debounced by name, not just by label."""
    pattern = {"thumb": True, "index": False, "middle": False,
               "ring": False, "pinky": False}
    a = CustomGesture(name="alpha", fingers=dict(pattern))
    b = CustomGesture(name="beta", fingers=dict(pattern))
    classifier = GestureClassifier(stable_frames=3, custom_patterns=[a])
    hand = make_hand({"thumb": True})
    est = FingerStateEstimator()
    for _ in range(3):
        result = classifier.classify(hand, est.update(hand))
    assert result.stable is Gesture.CUSTOM and result.custom == "alpha"
    classifier.set_custom_patterns([b])  # same pattern, different name
    result = classifier.classify(hand, est.update(hand))
    assert result.stable is Gesture.CUSTOM and result.custom == "alpha"  # still debounced


# ----------------------------------------------------------------------
# settings — command registry (headless-safe)
# ----------------------------------------------------------------------
def test_command_registry_guarded():
    registry = build_registry(
        MouseController(MouseConfig(enabled=False)),
        VolumeController(enabled=False),
        BrightnessController(enabled=False),
    )
    names = registry.names()
    assert len(names) == len(set(names)), "command names must be unique"
    for expected in ("volume_up", "volume_down", "volume_mute",
                     "brightness_up", "brightness_down",
                     "media_playpause", "key_enter", "mouse_left_click",
                     "scroll_up", "screenshot"):
        assert expected in names, expected
    assert registry.execute("no_such_command") is False
    for name in names:  # headless machine — none of them may raise
        registry.execute(name)


# ----------------------------------------------------------------------
# settings — session + pipeline integration
# ----------------------------------------------------------------------
def test_settings_session_smoke():
    profile = UserProfile()
    registry = build_registry(None, None, None)
    session = SettingsSession(profile, AppConfig().settings, registry)
    assert session.active is False
    session.enter()
    assert session.active is True

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    actions = session.on_frame(frame, None, time.monotonic())
    assert isinstance(actions, list)

    session.handle_key(ord("1"))          # start the general calibration
    now = time.monotonic()
    session._prep_until = now              # force the countdown to be over
    session.on_frame(frame, None, now)     # recording begins (no hand shown)
    assert session._state == "rec"
    session.exit()
    assert session.active is False


def test_pipeline_dispatches_bound_commands():
    from app.pipeline import HandControlApp

    app = HandControlApp(AppConfig())
    app.profile.bind_builtin_command("Open Palm", "volume_up")
    app._dispatch_command("Right", GestureResult(Gesture.OPEN_PALM, Gesture.OPEN_PALM, False))
    # fist has no binding — must be a silent no-op
    app._dispatch_command("Left", GestureResult(Gesture.FIST, Gesture.FIST, False))
    # custom gesture with a command (also proves the app stores custom gestures)
    app.profile.add_custom(CustomGesture(
        name="salute", fingers={n: False for n in FINGERS}, command="key_enter"))
    app._dispatch_command("Right", GestureResult(Gesture.CUSTOM, Gesture.CUSTOM,
                                                 False, custom="salute"))
    app._dispatch_command("Left", GestureResult(Gesture.CUSTOM, Gesture.CUSTOM,
                                                False, custom="salute"))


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
