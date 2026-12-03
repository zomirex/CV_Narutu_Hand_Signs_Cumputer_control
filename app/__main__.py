"""Command-line entry point — ``python -m app`` (or ``python run.py``).

Launches the web dashboard: the tracking service starts in a background
thread and the UI is served on a local HTTP server.
"""

import argparse
import logging

from .config import AppConfig
from .pipeline import HandControlApp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="app",
        description="Control your computer with Naruto hand signs (webcam + MediaPipe) "
                    "— now with a modern web dashboard.",
    )
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="capture height (default: 720)")
    parser.add_argument("--no-mouse", action="store_true", help="disable mouse control")
    parser.add_argument("--no-volume", action="store_true", help="disable volume control")
    parser.add_argument("--no-brightness", action="store_true", help="disable brightness control")
    parser.add_argument("--no-mirror", action="store_true", help="disable the mirrored (selfie) view")
    parser.add_argument("--profile", metavar="NAME",
                        help="load a saved user profile at startup (Settings → Save)")
    parser.add_argument("--no-profile", action="store_true",
                        help="do not auto-load the default profile at startup")
    parser.add_argument("--calibrate", action="store_true",
                        help="open Settings at launch and start the gesture calibration wizard")
    parser.add_argument("--host", default="127.0.0.1",
                        help="dashboard bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000,
                        help="dashboard port (default: 8000)")
    parser.add_argument("--no-browser", action="store_true",
                        help="do not open the dashboard in a browser automatically")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s"
    )

    # defer heavy imports so ``--help`` stays instant
    from .web.server import run as run_dashboard

    cfg = AppConfig()
    cfg.camera.camera_id = args.camera
    cfg.camera.width = args.width
    cfg.camera.height = args.height
    cfg.camera.mirror = not args.no_mirror
    cfg.mouse.enabled = not args.no_mouse
    cfg.action.volume = not args.no_volume
    cfg.action.brightness = not args.no_brightness
    cfg.profile_name = args.profile
    cfg.auto_profile = not args.no_profile
    cfg.start_in_settings = args.calibrate

    service = HandControlApp(cfg)
    service.start()          # camera runs in the background thread
    run_dashboard(service, host=args.host, port=args.port,
                  open_browser=not args.no_browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
