"""Master volume control (Windows via pycaw) with graceful fallback.

On non-Windows systems (or when pycaw is not installed) the controller
reports ``available = False`` and every operation becomes a no-op, so the
rest of the app keeps working and the HUD shows "N/A".
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)

try:
    from ctypes import POINTER, cast

    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

    _PYCAW_OK = True
except Exception:  # ImportError on non-Windows platforms
    _PYCAW_OK = False


class VolumeController:
    def __init__(self, enabled: bool = True):
        self.available = False
        self.enabled = enabled          # runtime toggle (web dashboard)
        self._volume = None
        if not enabled:
            logger.info("Volume control disabled by config.")
        elif not _PYCAW_OK:
            logger.warning(
                "pycaw/comtypes unavailable (Windows-only) — volume control disabled."
            )
        else:
            try:
                devices = AudioUtilities.GetSpeakers()
                interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                self._volume = cast(interface, POINTER(IAudioEndpointVolume))
                self.available = True
                logger.info("Volume control active (%s%%).", self.get_percent())
            except Exception as exc:
                logger.warning("Could not initialize system volume (%s) — disabled.", exc)

    def get_percent(self) -> Optional[int]:
        if not self.available:
            return None
        try:
            return int(round(self._volume.GetMasterVolumeLevelScalar() * 100))
        except Exception as exc:
            logger.warning("Reading volume failed: %s", exc)
            return None

    def set_percent(self, value: int) -> Optional[int]:
        if not self.available or not self.enabled:
            return None
        value = int(min(max(round(value), 0), 100))
        try:
            self._volume.SetMasterVolumeLevelScalar(value / 100.0, None)
        except Exception as exc:
            logger.warning("Setting volume failed: %s", exc)
        return value

    def adjust(self, delta_percent: float) -> Optional[int]:
        """Change volume by ``delta_percent`` points; returns the new value."""
        if not self.enabled:
            return None
        current = self.get_percent()
        if current is None:
            return None
        return self.set_percent(current + delta_percent)
