"""Screen brightness control with graceful fallback.

Prefers the real backlight via ``screen-brightness-control``. When that is
not possible, the controller still tracks a percentage so the pipeline can
fall back to a virtual dimming overlay on the preview window (like the
original ``main.py`` did, but as an explicit fallback, not a fake).
"""

import logging

logger = logging.getLogger(__name__)

try:
    import screen_brightness_control as sbc

    _SBC_OK = True
except Exception:
    _SBC_OK = False


class BrightnessController:
    def __init__(self, enabled: bool = True):
        self.available = False
        self.live = True               # runtime toggle (web dashboard)
        self._percent = 100
        if not enabled:
            logger.info("Brightness control disabled by config.")
        elif not _SBC_OK:
            logger.warning(
                "screen-brightness-control unavailable — using virtual (preview) dimming."
            )
        else:
            try:
                values = sbc.get_brightness()
                if values:
                    self._percent = int(min(max(int(values[0]), 0), 100))
                self.available = True
                logger.info("Brightness control active (%s%%).", self._percent)
            except Exception as exc:
                logger.warning(
                    "Could not read brightness (%s) — using virtual (preview) dimming.", exc
                )

    @property
    def percent(self) -> int:
        return self._percent

    def set_percent(self, value: int) -> int:
        value = int(min(max(round(value), 0), 100))
        if not self.live:
            return self._percent
        if self.available:
            try:
                sbc.set_brightness(value)
            except Exception as exc:
                logger.warning("Setting brightness failed: %s", exc)
        self._percent = value
        return value

    def adjust(self, delta_percent: float) -> int:
        """Change brightness by ``delta_percent`` points; returns the new value."""
        return self.set_percent(self._percent + delta_percent)

    def overlay_alpha(self) -> float:
        """Darkening alpha for virtual mode (0.0 at 100%, 0.75 at 0%)."""
        return (100 - self._percent) / 100.0 * 0.75
