"""User profiles — calibration data, custom gestures and command bindings.

Everything the Settings mode records about *your* hand lives in a profile:

* per-finger angle statistics (min/max) recorded while you held poses,
  and the Schmitt thresholds derived from them,
* pinch-distance statistics and thresholds,
* custom gestures (finger pattern + optional angle windows),
* the command bound to each gesture.

Profiles are plain JSON files under ``profiles/`` so they can be edited
by hand, shared, or deleted freely. The active code never requires a
profile — without one the factory defaults apply.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
DEFAULT_PROFILE_NAME = "default"

# The only built-in gesture that may carry a command binding — the neutral
# pose that otherwise triggers nothing.
BINDABLE_BUILTINS = ("Open Palm",)

_SAFE_NAME = re.compile(r"[^A-Za-z0-9_-]+")


# ----------------------------------------------------------------------
# calibration records
# ----------------------------------------------------------------------
@dataclass
class FingerCalibration:
    """Angle statistics (degrees) for one finger, recorded in Settings mode.

    ``open_*``    — MCP-PIP-TIP angles seen while the finger was fully extended.
    ``closed_*``  — angles seen while the finger was folded.
    ``on_deg`` / ``off_deg`` — Schmitt thresholds derived from the stats
    (``None`` until calibrated; the global default is used then).
    """

    open_min: float | None = None
    open_max: float | None = None
    closed_min: float | None = None
    closed_max: float | None = None
    on_deg: float | None = None
    off_deg: float | None = None

    # -- recording -----------------------------------------------------
    def set_extended(self, lo: float, hi: float) -> None:
        self.open_min, self.open_max = float(lo), float(hi)

    def set_closed(self, lo: float, hi: float) -> None:
        self.closed_min, self.closed_max = float(lo), float(hi)

    def set_thresholds(self, on: float, off: float) -> None:
        self.on_deg, self.off_deg = float(on), float(off)

    @property
    def calibrated(self) -> bool:
        return self.on_deg is not None and self.off_deg is not None

    def summary(self) -> str:
        parts = []
        if self.open_min is not None:
            parts.append(f"open {self.open_min:.0f}-{self.open_max:.0f}")
        if self.closed_min is not None:
            parts.append(f"closed {self.closed_min:.0f}-{self.closed_max:.0f}")
        if self.calibrated:
            parts.append(f"on/off {self.on_deg:.0f}/{self.off_deg:.0f}")
        return ", ".join(parts) if parts else "not calibrated"

    # -- serialization ---------------------------------------------------
    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FingerCalibration":
        keys = ("open_min", "open_max", "closed_min", "closed_max", "on_deg", "off_deg")
        return cls(**{k: data.get(k) for k in keys})


@dataclass
class PinchCalibration:
    """Pinch-ratio statistics (distance thumb-tip<->index-tip / hand size)."""

    closed_min: float | None = None
    closed_max: float | None = None
    open_min: float | None = None
    open_max: float | None = None
    on: float | None = None
    off: float | None = None

    def set_closed(self, lo: float, hi: float) -> None:
        self.closed_min, self.closed_max = float(lo), float(hi)

    def set_open(self, lo: float, hi: float) -> None:
        self.open_min, self.open_max = float(lo), float(hi)

    def set_thresholds(self, on: float, off: float) -> None:
        self.on, self.off = float(on), float(off)

    @property
    def calibrated(self) -> bool:
        return self.on is not None and self.off is not None

    def summary(self) -> str:
        parts = []
        if self.closed_min is not None:
            parts.append(f"closed {self.closed_min:.2f}-{self.closed_max:.2f}")
        if self.open_min is not None:
            parts.append(f"open {self.open_min:.2f}-{self.open_max:.2f}")
        if self.calibrated:
            parts.append(f"on/off {self.on:.2f}/{self.off:.2f}")
        return ", ".join(parts) if parts else "not calibrated"

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PinchCalibration":
        keys = ("closed_min", "closed_max", "open_min", "open_max", "on", "off")
        return cls(**{k: data.get(k) for k in keys})


# ----------------------------------------------------------------------
# custom gestures
# ----------------------------------------------------------------------
@dataclass
class CustomGesture:
    """A user-recorded gesture and the command it triggers.

    ``fingers``        — finger -> bool (True = extended while recording).
    ``angle_windows``  — optional per-finger [lo_deg, hi_deg] window that the
    live angle must stay inside (disambiguates gestures that share a pattern).
    ``handedness``     — restrict to one hand ("Right"/"Left") or None = both.
    ``command``        — registry command name executed on entering the gesture.
    """

    name: str
    fingers: dict            # finger -> bool
    command: str | None = None
    angle_windows: dict | None = None   # finger -> [lo_deg, hi_deg]
    handedness: str | None = None

    def pattern_str(self) -> str:
        """Compact pattern like ``T:1 I:0 M:0 R:0 P:0`` (UP/DOWN per finger)."""
        return " ".join(
            f"{name[0].upper()}:{'1' if self.fingers.get(name) else '0'}"
            for name in FINGERS
        )

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "fingers": {k: bool(v) for k, v in self.fingers.items()},
            "command": self.command,
            "angle_windows": self.angle_windows,
            "handedness": self.handedness,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CustomGesture":
        fingers = {name: bool(data.get("fingers", {}).get(name, False)) for name in FINGERS}
        windows = data.get("angle_windows") or None
        if windows:
            windows = {
                k: [float(v[0]), float(v[1])] for k, v in windows.items() if len(v) == 2
            }
        return cls(
            name=str(data["name"]),
            fingers=fingers,
            command=data.get("command"),
            angle_windows=windows,
            handedness=data.get("handedness"),
        )


# ----------------------------------------------------------------------
# the profile itself
# ----------------------------------------------------------------------
@dataclass
class UserProfile:
    name: str = DEFAULT_PROFILE_NAME
    fingers: dict = field(default_factory=lambda: {f: FingerCalibration() for f in FINGERS})
    pinch: PinchCalibration = field(default_factory=PinchCalibration)
    custom_gestures: list = field(default_factory=list)      # list[CustomGesture]
    command_bindings: dict = field(default_factory=dict)     # built-in gesture value -> command
    updated: float = 0.0                                    # wall-clock timestamp of last change

    # -- recording callbacks (used by the Settings session) --------------
    def set_finger_extended(self, finger: str, lo: float, hi: float) -> None:
        if finger in self.fingers:
            self.fingers[finger].set_extended(lo, hi)

    def set_finger_closed(self, finger: str, lo: float, hi: float) -> None:
        if finger in self.fingers:
            self.fingers[finger].set_closed(lo, hi)

    def set_pinch_closed(self, lo: float, hi: float) -> None:
        self.pinch.set_closed(lo, hi)

    def set_pinch_open(self, lo: float, hi: float) -> None:
        self.pinch.set_open(lo, hi)

    # -- thresholds -----------------------------------------------------
    def set_manual(self, on: float, off: float, pinch_on: float, pinch_off: float) -> None:
        """Manual entry: apply one pair of thresholds to every finger.

        Raises ``ValueError`` for invalid ranges so the caller can reject
        the input politely.
        """
        on, off = float(on), float(off)
        pinch_on, pinch_off = float(pinch_on), float(pinch_off)
        if not 1.0 <= off < on <= 179.0:
            raise ValueError(f"angle thresholds must satisfy 1 <= off < on <= 179 (got {off}/{on})")
        if not 0.0 < pinch_on < pinch_off:
            raise ValueError(
                f"pinch thresholds must satisfy 0 < pinch_on < pinch_off (got {pinch_on}/{pinch_off})"
            )
        for cal in self.fingers.values():
            cal.set_thresholds(on, off)
        self.pinch.set_thresholds(pinch_on, pinch_off)
        self.updated = time.time()

    def finger_thresholds(self) -> dict:
        """``{finger: (on, off)}`` for every finger with both thresholds set."""
        return {
            name: (cal.on_deg, cal.off_deg)
            for name, cal in self.fingers.items()
            if cal.calibrated
        }

    def global_thresholds(self, fallback_on: float, fallback_off: float) -> tuple:
        """One (on, off) pair for all fingers — the mean of the calibrated
        per-finger thresholds, or the fallback when nothing is calibrated."""
        th = self.finger_thresholds()
        if not th:
            return float(fallback_on), float(fallback_off)
        on = sum(pair[0] for pair in th.values()) / len(th)
        off = sum(pair[1] for pair in th.values()) / len(th)
        if off >= on - 5.0:  # degenerate average — keep a working band
            off = on - 5.0
        return on, off

    def pinch_thresholds(self, fallback_on: float, fallback_off: float) -> tuple:
        if self.pinch.calibrated and self.pinch.on < self.pinch.off:
            return float(self.pinch.on), float(self.pinch.off)
        return float(fallback_on), float(fallback_off)

    @property
    def calibrated(self) -> bool:
        """True once any per-finger threshold or the pinch pair is recorded."""
        return bool(self.finger_thresholds()) or self.pinch.calibrated

    # -- custom gestures ---------------------------------------------------
    def custom_by_name(self, name: str):
        for gesture in self.custom_gestures:
            if gesture.name == name:
                return gesture
        return None

    def add_custom(self, gesture: "CustomGesture") -> None:
        if not gesture.name:
            raise ValueError("gesture name must not be empty")
        existing = self.custom_by_name(gesture.name)
        if existing is not None:      # re-recording replaces the old entry
            self.custom_gestures.remove(existing)
        self.custom_gestures.append(gesture)
        self.updated = time.time()

    def remove_custom(self, name: str) -> bool:
        gesture = self.custom_by_name(name)
        if gesture is None:
            return False
        self.custom_gestures.remove(gesture)
        self.updated = time.time()
        return True

    def bind_custom_command(self, name: str, command: str) -> bool:
        gesture = self.custom_by_name(name)
        if gesture is None:
            return False
        gesture.command = command
        self.updated = time.time()
        return True

    def bind_builtin_command(self, gesture_value: str, command: str) -> None:
        if gesture_value not in BINDABLE_BUILTINS:
            raise ValueError(f"built-in gesture '{gesture_value}' cannot carry a binding")
        self.command_bindings[gesture_value] = command
        self.updated = time.time()

    def reset(self) -> None:
        """Drop all calibration, custom gestures and bindings (keep the name)."""
        for finger in FINGERS:
            self.fingers[finger] = FingerCalibration()
        self.pinch = PinchCalibration()
        self.custom_gestures = []
        self.command_bindings = {}
        self.updated = time.time()

    # -- persistence ------------------------------------------------------
    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "updated": self.updated,
            "fingers": {k: v.as_dict() for k, v in self.fingers.items()},
            "pinch": self.pinch.as_dict(),
            "custom_gestures": [g.as_dict() for g in self.custom_gestures],
            "command_bindings": dict(self.command_bindings),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "UserProfile":
        fingers = {
            name: FingerCalibration.from_dict(data.get("fingers", {}).get(name, {}))
            for name in FINGERS
        }
        return cls(
            name=str(data.get("name", DEFAULT_PROFILE_NAME)),
            fingers=fingers,
            pinch=PinchCalibration.from_dict(data.get("pinch", {})),
            custom_gestures=[
                CustomGesture.from_dict(g) for g in data.get("custom_gestures", [])
            ],
            command_bindings=dict(data.get("command_bindings", {})),
            updated=float(data.get("updated", 0.0)),
        )

    def replace_from(self, other: "UserProfile") -> None:
        """Copy every field of ``other`` into this object, in place."""
        self.name = other.name
        self.fingers = {k: v for k, v in other.fingers.items()}
        self.pinch = other.pinch
        self.custom_gestures = list(other.custom_gestures)
        self.command_bindings = dict(other.command_bindings)
        self.updated = other.updated

    def _safe_filename(self) -> str:
        cleaned = _SAFE_NAME.sub("_", self.name.strip()).strip("_")
        return cleaned or DEFAULT_PROFILE_NAME

    def save(self, directory: str) -> str:
        """Write the profile to ``<directory>/<name>.json``; returns the path."""
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{self._safe_filename()}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.as_dict(), fh, indent=2, ensure_ascii=False)
        return path

    @classmethod
    def load(cls, name: str, directory: str):
        """Load ``<directory>/<name>.json``; returns None when it is missing."""
        cleaned = _SAFE_NAME.sub("_", str(name).strip()).strip("_") or DEFAULT_PROFILE_NAME
        path = os.path.join(directory, f"{cleaned}.json")
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return None
        profile = cls.from_dict(data)
        profile.name = str(name)
        return profile

    @staticmethod
    def list_profiles(directory: str) -> list:
        """Names of the saved profiles (without the ``.json`` suffix)."""
        if not os.path.isdir(directory):
            return []
        names = []
        for entry in sorted(os.listdir(directory)):
            if entry.endswith(".json") and not entry.startswith("."):
                names.append(entry[:-5])
        return names

    # -- pretty printing ----------------------------------------------------
    def describe(self) -> str:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.updated)) if self.updated else "-"
        lines = [f"profile '{self.name}'  (updated {when})"]
        lines.append("  finger    recorded ranges & thresholds (degrees)")
        for name in FINGERS:
            lines.append(f"    {name:7s} {self.fingers[name].summary()}")
        lines.append(f"    pinch   {self.pinch.summary()}")
        if self.custom_gestures:
            lines.append("  custom gestures:")
            for g in self.custom_gestures:
                cmd = f" -> {g.command}" if g.command else " (no command bound)"
                lines.append(f"    {g.name}: {g.pattern_str()}{cmd}")
        else:
            lines.append("  custom gestures: none")
        if self.command_bindings:
            lines.append("  built-in bindings:")
            for gesture, command in self.command_bindings.items():
                lines.append(f"    {gesture} -> {command}")
        return "\n".join(lines)
