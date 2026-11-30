"""Registry of commands that gestures can trigger.

Custom gestures (and the neutral Open Palm) can be bound to any command in
this registry from the Settings mode. Every command degrades gracefully:
if the underlying library or device is unavailable on the platform the
command is skipped with a log line instead of crashing the app.
"""

from __future__ import annotations

import logging
import os
import time

try:
    import pyautogui

    pyautogui.PAUSE = 0.0
    pyautogui.FAILSAFE = True
    _PYAUTOGUI_OK = True
except Exception:  # ImportError, missing DISPLAY, headless CI, ...
    _PYAUTOGUI_OK = False

logger = logging.getLogger(__name__)


class Command:
    """A named, described, guarded action."""

    __slots__ = ("name", "description", "_fn")

    def __init__(self, name: str, description: str, fn):
        self.name = name
        self.description = description
        self._fn = fn

    def run(self) -> None:
        self._fn()


class CommandRegistry:
    def __init__(self, commands: list):
        self._commands = {}
        for command in commands:
            if command.name in self._commands:
                raise ValueError(f"duplicate command name: {command.name}")
            self._commands[command.name] = command

    def __contains__(self, name: str) -> bool:
        return name in self._commands

    def names(self) -> list:
        return list(self._commands)

    def items(self) -> list:
        """``[(name, description), ...]`` for menus and docs."""
        return [(c.name, c.description) for c in self._commands.values()]

    def description(self, name: str):
        command = self._commands.get(name)
        return command.description if command else None

    def execute(self, name: str) -> bool:
        """Run a command; False when unknown or when it raised.

        Failures are logged, never raised — a gesture must not crash the app.
        """
        command = self._commands.get(name)
        if command is None:
            logger.warning("Unknown gesture command: %s", name)
            return False
        try:
            command.run()
            return True
        except Exception:
            logger.exception("Gesture command '%s' failed.", name)
            return False


# ----------------------------------------------------------------------
# guarded helpers
# ----------------------------------------------------------------------
def _need_pyautogui():
    if not _PYAUTOGUI_OK:
        logger.warning("pyautogui unavailable on this system — command skipped.")
        return False
    return True


def _press(key: str):
    if _need_pyautogui():
        pyautogui.press(key)


def _take_screenshot():
    if not _need_pyautogui():
        return
    directory = os.path.join(os.path.expanduser("~"), "hand_sign_screenshots")
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"shot_{int(time.time())}.png")
    pyautogui.screenshot().save(path)
    logger.info("Screenshot saved to %s", path)


# ----------------------------------------------------------------------
# registry construction
# ----------------------------------------------------------------------
def build_registry(mouse=None, volume=None, brightness=None) -> CommandRegistry:
    """Build the command registry wired to the app's controllers.

    The controllers already no-op safely when disabled, so the closures can
    simply call them; ``mouse`` is accepted for API symmetry (click/scroll
    commands go through pyautogui directly and honour its availability).
    """
    commands = []

    # -- system volume / brightness (via existing guarded controllers) --
    if volume is not None:
        commands += [
            Command("volume_up", "System volume +5%", lambda: volume.adjust(5.0)),
            Command("volume_down", "System volume -5%", lambda: volume.adjust(-5.0)),
            Command("volume_mute", "Mute system volume", lambda: volume.set_percent(0)),
        ]
    if brightness is not None:
        commands += [
            Command("brightness_up", "Screen brightness +10%", lambda: brightness.adjust(10.0)),
            Command("brightness_down", "Screen brightness -10%", lambda: brightness.adjust(-10.0)),
        ]

    # -- media keys ---------------------------------------------------------
    commands += [
        Command("media_playpause", "Play / pause media", lambda: _press("playpause")),
        Command("media_next", "Next track", lambda: _press("nexttrack")),
        Command("media_previous", "Previous track", lambda: _press("prevtrack")),
    ]

    # -- plain keyboard keys ------------------------------------------------
    commands += [
        Command("key_enter", "Press Enter", lambda: _press("enter")),
        Command("key_esc", "Press Escape", lambda: _press("esc")),
        Command("key_space", "Press Space", lambda: _press("space")),
        Command("key_backspace", "Press Backspace", lambda: _press("backspace")),
        Command("key_tab", "Press Tab", lambda: _press("tab")),
        Command("key_left", "Press Left arrow", lambda: _press("left")),
        Command("key_right", "Press Right arrow", lambda: _press("right")),
        Command("key_up", "Press Up arrow", lambda: _press("up")),
        Command("key_down", "Press Down arrow", lambda: _press("down")),
    ]

    # -- mouse (position untouched — acts at the current cursor) ------------
    commands += [
        Command("mouse_left_click", "Left mouse click", lambda: _click("click")),
        Command("mouse_double_click", "Double click", lambda: _click("doubleClick")),
        Command("mouse_right_click", "Right mouse click", lambda: _click("rightClick")),
        Command("scroll_up", "Scroll up", lambda: _scroll(10)),
        Command("scroll_down", "Scroll down", lambda: _scroll(-10)),
    ]

    # -- misc ------------------------------------------------------------------
    commands.append(Command("screenshot", "Save a screenshot (~/hand_sign_screenshots)",
                            _take_screenshot))

    return CommandRegistry(commands)


def _click(kind: str):
    if _need_pyautogui():
        getattr(pyautogui, kind)()


def _scroll(clicks: int):
    if _need_pyautogui():
        pyautogui.scroll(clicks)
