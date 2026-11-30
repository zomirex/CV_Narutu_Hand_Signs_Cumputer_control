"""Settings mode — user profiles, pose recording and command binding.

Import the pieces individually from their modules; this package exists to
keep the settings subsystem (``app/settings/``) self-contained:

* :mod:`.profile` — user profiles persisted as JSON (calibration data,
  custom gestures, command bindings).
* :mod:`.recorder` — records a pose held for a few seconds and derives
  per-finger min/max angles and Schmitt thresholds from it.
* :mod:`.commands` — the registry of commands gestures can trigger.
* :mod:`.mode` — the interactive Settings session state machine.
"""

from .commands import Command, CommandRegistry, build_registry
from .mode import SettingsSession
from .profile import (
    DEFAULT_PROFILE_NAME,
    FINGERS,
    CustomGesture,
    FingerCalibration,
    PinchCalibration,
    UserProfile,
)
from .recorder import (
    CalibrationRecorder,
    derive_finger_thresholds,
    derive_pinch_thresholds,
)

__all__ = [
    "Command",
    "CommandRegistry",
    "build_registry",
    "SettingsSession",
    "UserProfile",
    "FingerCalibration",
    "PinchCalibration",
    "CustomGesture",
    "CalibrationRecorder",
    "derive_finger_thresholds",
    "derive_pinch_thresholds",
    "FINGERS",
    "DEFAULT_PROFILE_NAME",
]
