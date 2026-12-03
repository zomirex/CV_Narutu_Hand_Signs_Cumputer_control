"""The interactive Settings mode (press ``S`` in the app window).

A small state machine driven by keys in the video window plus terminal
prompts for anything that needs text (names, numbers):

* **calibrate the general gestures** by holding four poses for a few
  seconds each — the program measures every finger's min/max angles and
  derives the Schmitt thresholds automatically,
* **record custom gestures** and bind commands to them,
* **enter thresholds manually**,
* **save / load / reset** user profiles (JSON under ``profiles/``).

Text input happens in the terminal the app was started from; the video
window keeps showing the countdown and progress of the recording.
"""

from __future__ import annotations

import logging
import math
import time

from ..ui import hud
from .commands import CommandRegistry
from .profile import BINDABLE_BUILTINS, FINGERS, CustomGesture, UserProfile
from .recorder import (
    CalibrationRecorder,
    derive_finger_thresholds,
    derive_pinch_thresholds,
)

logger = logging.getLogger(__name__)

MENU_LINES = (
    "[1] Calibrate general gestures (record)",
    "[2] Record custom gesture",
    "[3] Bind command to gesture",
    "[4] Enter thresholds manually",
    "[5] Save profile     [6] Load profile",
    "[7] Reset calibration",
    "[0] Show current values (terminal)",
)

# (step-id, on-screen pose text) — the four poses of the general calibration
_CALIBRATION_STEPS = (
    ("open", "OPEN PALM - all fingers spread"),
    ("fist", "FIST - all fingers folded"),
    ("pinch_closed", "PINCH - thumb + index touching"),
    ("pinch_open", "SPREAD - thumb & index far apart (L)"),
)


# ----------------------------------------------------------------------
# terminal input helpers — all of them survive a closed stdin (EOF)
# ----------------------------------------------------------------------
def _prompt(text: str) -> str:
    try:
        return input(text).strip()
    except EOFError:
        return ""


def _prompt_float(text: str, default: float) -> float:
    raw = _prompt(text)
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        print(f"  Not a number — using default {default}.")
        return float(default)


def _choose(title: str, options: list):
    """Print a numbered list; return the index or None on cancel."""
    if not options:
        print("  (nothing to choose from)")
        return None
    print(f"\n{title}")
    for i, option in enumerate(options, start=1):
        print(f"  {i:2d}. {option}")
    raw = _prompt("Your choice (number, empty = cancel): ")
    if not raw:
        return None
    try:
        idx = int(raw) - 1
    except ValueError:
        return None
    if 0 <= idx < len(options):
        return idx
    print("  Out of range.")
    return None


def _confirm(question: str) -> bool:
    return _prompt(f"{question} [y/N]: ").lower() in ("y", "yes")


# ----------------------------------------------------------------------
# the settings session
# ----------------------------------------------------------------------
class SettingsSession:
    """One instance lives inside :class:`~app.pipeline.HandControlApp`.

    Two front-ends drive the same state machine:

    * the *terminal/keyboard* front-end (``handle_key`` + ``input`` prompts),
    * the *web dashboard* front-end — direct methods that take their
      parameters as arguments and never touch the terminal, plus
      :meth:`web_state` which exposes the wizard state as JSON.
    """

    def __init__(self, profile: UserProfile, settings_cfg, registry: CommandRegistry,
                 default_on: float = 150.0, default_off: float = 120.0,
                 default_pinch_on: float = 0.32, default_pinch_off: float = 0.50):
        self.profile = profile
        self.cfg = settings_cfg
        self.registry = registry
        self.default_on = float(default_on)
        self.default_off = float(default_off)
        self.default_pinch_on = float(default_pinch_on)
        self.default_pinch_off = float(default_pinch_off)
        self.active = False
        self.menu_visible = True    # False → the web dashboard renders the menu
        self._state = "menu"      # menu | prep | rec | result
        self._steps = []          # [(step-id, pose text)]
        self._step_i = 0
        self._recorder: CalibrationRecorder | None = None
        self._prep_until = 0.0
        self._result_until = 0.0
        self._result_lines = []
        self._custom_name = None
        self._no_hand = False      # True while recording without a visible hand
        self._dirty = False      # profile thresholds changed → caller rebuilds

    # -- lifecycle ---------------------------------------------------------
    def enter(self, start_calibration: bool = False) -> None:
        self.active = True
        self._state = "menu"
        print("\n--- SETTINGS MODE ------------------------------------------------")
        print("Menu keys appear in the video window; text input happens here (terminal).")
        print("Exit settings with S or ESC.")
        if start_calibration:
            self.start_calibration()

    def exit(self) -> None:
        self.active = False
        self._state = "menu"
        self._recorder = None
        print("Settings closed.")

    # -- keyboard ------------------------------------------------------------
    def handle_key(self, key: int) -> None:
        """Menu key handling — only in the menu state."""
        if not self.active or self._state != "menu":
            return
        actions = {
            ord("1"): self._start_calibration,
            ord("2"): self._record_custom,
            ord("3"): self._bind_command,
            ord("4"): self._manual_thresholds,
            ord("5"): self._save_profile,
            ord("6"): self._load_profile,
            ord("7"): self._reset_profile,
            ord("0"): self._show_values,
        }
        action = actions.get(key)
        if action is not None:
            action()

    # -- per-frame ------------------------------------------------------------
    def on_frame(self, frame, pts, now: float) -> list:
        """Draw the current settings UI and feed the recorder.

        Returns a list of actions for the pipeline, currently only
        ``"rebuild"`` when the profile thresholds changed.
        """
        actions = []
        self._no_hand = False
        if self._state == "menu":
            if self.menu_visible:
                hud.draw_settings_panel(frame, list(MENU_LINES),
                                        title="SETTINGS (S/ESC: exit)")
            else:
                hud.draw_mode_badge(frame, "SETTINGS MODE")
        elif self._state == "prep":
            remaining = self._prep_until - now
            if remaining <= 0.0:
                self._begin_recording()
            else:
                hud.draw_countdown(frame, math.ceil(remaining), self._pose_text())
        elif self._state == "rec":
            if pts is None:
                self._no_hand = True
                hud.draw_center_banner(frame, "NO HAND VISIBLE",
                                       "show your hand to the camera")
            else:
                self._recorder.feed(pts, now)
                hud.draw_center_banner(frame, f"HOLD: {self._pose_text()}")
                hud.draw_progress_bar(frame, self._recorder.progress(now))
            if self._recorder.finished(now):
                self._finish_recording(now)
        elif self._state == "result":
            if now >= self._result_until:
                self._state = "menu"
            elif self.menu_visible:
                hud.draw_settings_panel(frame, self._result_lines, title="RESULT")
            else:
                hud.draw_mode_badge(frame, "RESULT")

        if self._dirty:
            self._dirty = False
            actions.append("rebuild")
        return actions

    def _pose_text(self) -> str:
        step_id, pose = self._steps[self._step_i]
        if len(self._steps) > 1:
            return f"{pose}  ({self._step_i + 1}/{len(self._steps)})"
        return pose

    # -- recording state --------------------------------------------------------
    def _begin_recording(self) -> None:
        self._recorder = CalibrationRecorder(
            hold_seconds=self.cfg.hold_seconds,
            min_samples=self.cfg.min_samples,
            trim=self.cfg.trim,
        )
        self._recorder.start()
        self._state = "rec"

    def _finish_recording(self, now: float) -> None:
        step_id = self._steps[self._step_i][0]
        try:
            stats = self._recorder.result()
        except ValueError:
            logger.warning("Recording finished without samples — restarting the pose.")
            self._state = "prep"
            self._prep_until = now + self.cfg.countdown_seconds
            return
        if step_id == "open":
            for finger, vals in stats["fingers"].items():
                self.profile.set_finger_extended(finger, vals["min"], vals["max"])
        elif step_id == "fist":
            for finger, vals in stats["fingers"].items():
                self.profile.set_finger_closed(finger, vals["min"], vals["max"])
        elif step_id == "pinch_closed":
            self.profile.set_pinch_closed(stats["pinch"]["min"], stats["pinch"]["max"])
        elif step_id == "pinch_open":
            self.profile.set_pinch_open(stats["pinch"]["min"], stats["pinch"]["max"])
        elif step_id == "custom":
            self._add_custom_from_recording()
        self._advance(now)

    def _advance(self, now: float) -> None:
        self._step_i += 1
        if self._step_i < len(self._steps):
            self._state = "prep"
            self._prep_until = now + self.cfg.countdown_seconds
        else:
            self._finish_flow(now)

    def _finish_flow(self, now: float) -> None:
        if self._steps and self._steps[0][0] == "custom":
            pass  # result lines already prepared by _add_custom_from_recording
        else:
            self._apply_calibration()
        self._recorder = None
        self._state = "result"
        self._result_until = now + self.cfg.result_display_seconds

    def _apply_calibration(self) -> None:
        """Derive and store thresholds from the four recorded poses."""
        for finger in FINGERS:
            cal = self.profile.fingers[finger]
            if cal.open_min is None or cal.closed_min is None:
                continue  # this finger never got both poses recorded
            on, off = derive_finger_thresholds(
                {"min": cal.open_min, "max": cal.open_max},
                {"min": cal.closed_min, "max": cal.closed_max},
                margin_deg=self.cfg.margin_deg,
            )
            if on is None:
                print(f"  {finger}: ranges overlap — keeping the default threshold.")
                continue
            cal.set_thresholds(on, off)
        pinch = self.profile.pinch
        if pinch.closed_min is not None and pinch.open_min is not None:
            on, off = derive_pinch_thresholds(
                {"min": pinch.closed_min, "max": pinch.closed_max},
                {"min": pinch.open_min, "max": pinch.open_max},
                margin=self.cfg.pinch_margin,
            )
            if on is not None:
                pinch.set_thresholds(on, off)
        self.profile.updated = time.time()
        self._dirty = True

        lines = ["General gestures calibrated — thresholds now personalised:"]
        for finger in FINGERS:
            lines.append(f"  {finger:7s} {self.profile.fingers[finger].summary()}")
        lines.append(f"  pinch   {self.profile.pinch.summary()}")
        print("\n".join(lines))
        self._result_lines = lines

    # -- custom gesture recording ---------------------------------------------
    def start_calibration(self) -> None:
        """Begin the four-pose general calibration (web + keyboard front-end)."""
        print("\n--- General gesture calibration -------------------------------")
        print(f"Hold each pose ~{self.cfg.hold_seconds:.0f}s — follow the video window.")
        self._steps = list(_CALIBRATION_STEPS)
        self._step_i = 0
        self._state = "prep"
        self._prep_until = time.monotonic() + self.cfg.countdown_seconds

    _start_calibration = start_calibration

    def _record_custom(self) -> None:
        name = _prompt("\nName of the new gesture (letters/numbers, e.g. 'call_me'): ")
        if not name:
            print("Cancelled.")
            return
        if name.lower() in ("none", "custom"):
            print(f"'{name}' is reserved — pick another name.")
            return
        self._custom_name = name
        self._steps = [(f"custom", f"CUSTOM '{name.upper()}' POSE")]
        self._step_i = 0
        self._state = "prep"
        self._prep_until = time.monotonic() + self.cfg.countdown_seconds

    def _add_custom_from_recording(self) -> None:
        thresholds = {
            finger: self.profile.fingers[finger].on_deg or self.default_on
            for finger in FINGERS
        }
        pattern = self._recorder.pattern(thresholds)
        windows = self._recorder.windows(margin_deg=self.cfg.margin_deg)
        gesture = CustomGesture(name=self._custom_name, fingers=pattern,
                                 angle_windows=windows)
        try:
            self.profile.add_custom(gesture)
        except ValueError as exc:
            print(f"Could not store the gesture: {exc}")
            return
        self._dirty = True

        readable = ", ".join(
            f"{finger}: {'UP' if up else 'DOWN'}" for finger, up in pattern.items()
        )
        lines = [
            f"Custom gesture '{gesture.name}' recorded:",
            f"  pattern — {readable}",
            f"  angle windows — "
            + ", ".join(f"{f}: {lo:.0f}-{hi:.0f}" for f, (lo, hi) in windows.items()),
        ]
        print("\n".join(lines))
        if _confirm("Bind a command to this gesture now?"):
            self._bind_command(gesture_name=gesture.name)
        if gesture.command:
            lines.append(f"  command — {gesture.command}")
        self._result_lines = lines

    # -- bindings --------------------------------------------------------------
    def _bind_command(self, gesture_name: str | None = None) -> None:
        customs = list(self.profile.custom_gestures)
        choices = [g.name for g in customs] + list(BINDABLE_BUILTINS)
        if gesture_name is not None:
            idx = choices.index(gesture_name) if gesture_name in choices else None
        else:
            idx = _choose("\nBind a command to which gesture?", choices)
        if idx is None:
            print("Cancelled.")
            return
        choice = choices[idx]

        names = self.registry.names()
        desc = dict(self.registry.items())
        cidx = _choose(
            "Which command?",
            [f"{n} — {desc[n]}" for n in names],
        )
        if cidx is None:
            print("Cancelled.")
            return
        command = names[cidx]

        if idx < len(customs):
            self.profile.bind_custom_command(choice, command)
        else:
            self.profile.bind_builtin_command(choice, command)
        print(f"Bound: {choice} -> {command}")

    # -- manual thresholds ---------------------------------------------------
    def _manual_thresholds(self) -> None:
        print("\n--- Manual threshold entry ------------------------------------")
        print("Press Enter to keep the current value.")
        on, off = self.profile.global_thresholds(self.default_on, self.default_off)
        pon, poff = self.profile.pinch_thresholds(
            self.default_pinch_on, self.default_pinch_off
        )
        on = _prompt_float(f"extend ON angle  (deg) [{on:.0f}]: ", on)
        off = _prompt_float(f"extend OFF angle (deg) [{off:.0f}]: ", off)
        pon = _prompt_float(f"pinch ON  ratio [{pon:.2f}]: ", pon)
        poff = _prompt_float(f"pinch OFF ratio [{poff:.2f}]: ", poff)
        try:
            self.profile.set_manual(on, off, pon, poff)
        except ValueError as exc:
            print(f"Rejected — {exc}")
            return
        self._dirty = True
        print(f"Applied to every finger: on/off {on:.0f}/{off:.0f} deg, "
              f"pinch {pon:.2f}/{poff:.2f}.")

    # -- profiles ---------------------------------------------------------------
    def _save_profile(self) -> None:
        name = _prompt("\nProfile name to save as "
                       f"[{self.profile.name}]: ") or self.profile.name
        self.profile.name = name
        path = self.profile.save(self.cfg.profiles_dir)
        print(f"Saved -> {path}")

    def _load_profile(self) -> None:
        available = UserProfile.list_profiles(self.cfg.profiles_dir)
        if not available:
            print("No saved profiles yet — record a calibration first.")
            return
        idx = _choose("\nLoad which profile?", available)
        if idx is None:
            return
        name = available[idx]
        loaded = UserProfile.load(name, self.cfg.profiles_dir)
        if loaded is None:
            print(f"Could not load '{name}'.")
            return
        self.profile.replace_from(loaded)
        self._dirty = True
        print(f"Loaded profile '{name}'. Thresholds apply immediately.")

    def _reset_profile(self) -> None:
        if not _confirm("\nReset ALL calibration, custom gestures and bindings?"):
            return
        self.profile.reset()
        self._dirty = True
        print("Profile reset to factory defaults.")

    def _show_values(self) -> None:
        print("\n" + self.profile.describe())

    # ------------------------------------------------------------------
    # web dashboard front-end — no terminal I/O beyond log prints
    # ------------------------------------------------------------------
    def bindable_gestures(self) -> list:
        """Custom gesture names + the bindable built-ins, for the dashboard."""
        return [g.name for g in self.profile.custom_gestures] + list(BINDABLE_BUILTINS)

    def start_custom_recording(self, name: str) -> str | None:
        """Begin recording a custom gesture named ``name``.

        Returns an error message on invalid input, else ``None``.
        """
        name = (name or "").strip()
        if not name:
            return "A gesture name is required."
        if name.lower() in ("none", "custom"):
            return f"'{name}' is reserved — pick another name."
        existing = {g.name.lower() for g in self.profile.custom_gestures}
        if name.lower() in existing:
            return f"A gesture named '{name}' already exists."
        self._custom_name = name
        self._steps = [("custom", f"CUSTOM '{name.upper()}' POSE")]
        self._step_i = 0
        self._state = "prep"
        self._prep_until = time.monotonic() + self.cfg.countdown_seconds
        return None

    def bind_command_direct(self, gesture_name: str, command: str) -> str | None:
        """Bind ``command`` to ``gesture_name`` (custom or Open Palm)."""
        customs = list(self.profile.custom_gestures)
        if gesture_name in {g.name for g in customs}:
            if command not in self.registry:
                return f"Unknown command '{command}'."
            self.profile.bind_custom_command(gesture_name, command)
            return None
        if gesture_name in BINDABLE_BUILTINS:
            if command not in self.registry:
                return f"Unknown command '{command}'."
            self.profile.bind_builtin_command(gesture_name, command)
            return None
        return f"Unknown gesture '{gesture_name}'."

    def apply_manual(self, on: float, off: float, pinch_on: float,
                     pinch_off: float) -> str | None:
        """Manual threshold entry from the dashboard (raises nothing)."""
        try:
            self.profile.set_manual(on, off, pinch_on, pinch_off)
        except ValueError as exc:
            return str(exc)
        self._dirty = True
        print(f"Applied to every finger: on/off {on:.0f}/{off:.0f} deg, "
              f"pinch {pinch_on:.2f}/{pinch_off:.2f}.")
        return None

    def save_as(self, name: str | None = None) -> str:
        """Save the profile under ``name`` (or its current name)."""
        name = (name or "").strip() or self.profile.name
        self.profile.name = name
        return self.profile.save(self.cfg.profiles_dir)

    def load_named(self, name: str) -> str | None:
        """Load profile ``name``; returns an error message or None."""
        loaded = UserProfile.load(name, self.cfg.profiles_dir)
        if loaded is None:
            return f"Could not load '{name}'."
        self.profile.replace_from(loaded)
        self._dirty = True
        print(f"Loaded profile '{name}'. Thresholds apply immediately.")
        return None

    def reset_now(self) -> None:
        """Reset the profile to factory defaults (the UI confirms first)."""
        self.profile.reset()
        self._dirty = True
        print("Profile reset to factory defaults.")

    def web_state(self, now: float | None = None) -> dict:
        """JSON-friendly wizard state for the dashboard."""
        now = time.monotonic() if now is None else now
        state = {"active": self.active, "state": self._state,
                 "no_hand": bool(self._no_hand)}
        if self._steps and 0 <= self._step_i < len(self._steps):
            state["step_id"] = self._steps[self._step_i][0]
            state["step_index"] = self._step_i + 1
            state["step_count"] = len(self._steps)
            state["pose"] = self._pose_text()
        if self._state == "prep":
            state["countdown"] = max(0, int(math.ceil(self._prep_until - now)))
        elif self._state == "rec" and self._recorder is not None:
            state["progress"] = round(self._recorder.progress(now), 3)
        elif self._state == "result":
            state["result_lines"] = list(self._result_lines)
            state["result_seconds_left"] = max(0.0, self._result_until - now)
        return state
