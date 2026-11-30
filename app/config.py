"""Application-wide configuration (single source of truth).

Every tunable of the app lives here as a plain dataclass, so behaviour can be
adjusted from one place (or overridden from the CLI in ``app.__main__``).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CameraConfig:
    camera_id: int = 0
    width: int = 1280
    height: int = 720
    mirror: bool = True            # selfie view — feels natural for gestures
    max_read_retries: int = 30      # consecutive failed reads before giving up


@dataclass
class TrackerConfig:
    max_hands: int = 2
    detection_confidence: float = 0.7
    tracking_confidence: float = 0.6


@dataclass
class GestureConfig:
    # Finger extension is measured as the MCP-PIP-TIP joint angle (degrees).
    # Schmitt-trigger thresholds: opens at >= on, closes at <= off.
    extend_on_deg: float = 150.0
    extend_off_deg: float = 120.0
    # Pinch distance (thumb tip <-> index tip) normalized by hand size.
    pinch_on: float = 0.32
    pinch_off: float = 0.50
    # A gesture must repeat this many frames in a row before it is emitted.
    stable_frames: int = 3


@dataclass
class MouseConfig:
    enabled: bool = True
    # One-Euro filter tuning: lower min_cutoff = smoother/slower, higher
    # beta = more responsive to fast motion.
    min_cutoff: float = 1.5
    beta: float = 0.02
    # Dead margin of the camera frame that maps to the whole screen, so you
    # don't have to stretch your hand to the frame border to reach corners.
    frame_margin: float = 0.12
    # Scroll clicks generated per pixel of hand movement.
    scroll_gain: float = 0.25


@dataclass
class ActionConfig:
    volume: bool = True
    brightness: bool = True
    # Percent change per full-frame-width horizontal fist drag.
    drag_gain: float = 150.0


@dataclass
class SettingsConfig:
    """Settings mode (press ``S`` in the app window)."""

    profiles_dir: str = "profiles"          # where user profiles are stored
    default_profile: str = "default"         # auto-loaded at startup when present
    hold_seconds: float = 3.0               # how long each pose must be held
    min_samples: int = 15                   # frames needed before a recording ends
    countdown_seconds: int = 3              # get-ready countdown between poses
    result_display_seconds: float = 5.0     # how long the result panel is shown
    trim: float = 0.10                      # outlier fraction dropped per side
    margin_deg: float = 10.0                # safety margin when deriving thresholds
    pinch_margin: float = 0.06              # safety margin for pinch thresholds


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    mouse: MouseConfig = field(default_factory=MouseConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    settings: SettingsConfig = field(default_factory=SettingsConfig)
    profile_name: str | None = None    # explicit --profile NAME
    auto_profile: bool = True          # auto-load profiles/<default>.json at startup
    start_in_settings: bool = False    # --calibrate: open Settings at launch
    show_hud: bool = True
    window_name: str = "Naruto Hand Signs — Computer Control"
