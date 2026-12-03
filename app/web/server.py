"""FastAPI server wiring the tracking service to the web dashboard.

* ``GET  /``             — the single-page dashboard (``static/index.html``)
* ``GET  /api/video``    — live annotated camera feed (MJPEG)
* ``GET  /api/state``    — one-shot state snapshot (JSON)
* ``WS   /ws``           — live state push (~7 Hz)
* ``POST /api/...``      — control endpoints (start/stop, settings,
                           calibration, custom gestures, profiles, sliders)

All mutations that touch the detection stack run on the worker thread via
:meth:`HandControlApp.submit` — the HTTP handlers only enqueue work.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import webbrowser
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ..pipeline import HandControlApp

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
BROADCAST_INTERVAL = 0.15   # seconds between WebSocket state pushes
MJPEG_INTERVAL = 1.0 / 30.0  # stream pacing


class ConnectionManager:
    """Keeps the WebSocket clients; broadcasts the state snapshot."""

    def __init__(self):
        self.clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket):
        await ws.accept()
        async with self._lock:
            self.clients.add(ws)

    async def disconnect(self, ws: WebSocket):
        async with self._lock:
            self.clients.discard(ws)

    async def broadcast(self, message: dict):
        if not self.clients:
            return
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_json(message)
            except Exception:  # noqa: BLE001 — a dropped client must not kill us
                dead.append(ws)
        for ws in dead:
            await self.disconnect(ws)


def create_app(service: HandControlApp) -> FastAPI:
    app = FastAPI(title="Naruto Hand Signs — Computer Control", docs_url=None,
                  redoc_url=None)
    manager = ConnectionManager()
    app.state.service = service
    app.state.manager = manager

    # ------------------------------------------------------------------
    # static dashboard
    # ------------------------------------------------------------------
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    async def index():
        return StreamingResponse(
            (STATIC_DIR / "index.html").open("rb"),
            media_type="text/html",
        )

    # ------------------------------------------------------------------
    # live video (MJPEG)
    # ------------------------------------------------------------------
    async def video_generator():
        boundary = b"--frame\r\n"
        while True:
            jpeg = service.latest_jpeg
            if jpeg:
                yield (boundary
                       + b"Content-Type: image/jpeg\r\nContent-Length: "
                       + str(len(jpeg)).encode() + b"\r\n\r\n"
                       + jpeg + b"\r\n")
            await asyncio.sleep(MJPEG_INTERVAL)

    @app.get("/api/video")
    async def video():
        return StreamingResponse(
            video_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    # ------------------------------------------------------------------
    # state
    # ------------------------------------------------------------------
    @app.get("/api/state")
    async def state():
        return service.snapshot()

    @app.get("/api/commands")
    async def commands():
        return {"commands": [{"name": n, "description": d}
                             for n, d in service.registry.items()]}

    @app.get("/api/profiles")
    async def profiles():
        from ..settings.profile import UserProfile
        return {"profiles": UserProfile.list_profiles(service.cfg.settings.profiles_dir)}

    @app.get("/api/bindable")
    async def bindable():
        return {"gestures": service.settings.bindable_gestures()}

    @app.get("/api/profile/describe")
    async def profile_describe():
        return {"describe": service.profile.describe()}

    # ------------------------------------------------------------------
    # tracking lifecycle
    # ------------------------------------------------------------------
    @app.post("/api/control/start")
    async def control_start():
        ok = service.start()
        return {"ok": ok, "error": service.last_error}

    @app.post("/api/control/stop")
    async def control_stop():
        service.stop()
        return {"ok": True, "error": None}

    @app.post("/api/control/restart")
    async def control_restart():
        ok = service.restart()
        return {"ok": ok, "error": service.last_error}

    @app.post("/api/control/mirror")
    async def control_mirror(enabled: bool):
        service.cfg.camera.mirror = bool(enabled)
        return {"ok": True, "mirror": service.cfg.camera.mirror}

    # ------------------------------------------------------------------
    # subsystem toggles + manual sliders
    # ------------------------------------------------------------------
    @app.post("/api/subsystem/{name}")
    async def subsystem(name: str, enabled: bool):
        if name == "mouse":
            service.cfg.mouse.enabled = bool(enabled)
            if not enabled:
                service.submit(lambda: service.mouse.reset())
        elif name == "volume":
            service.volume.enabled = bool(enabled)
        elif name == "brightness":
            service.brightness.live = bool(enabled)
        else:
            return JSONResponse({"ok": False, "error": "unknown subsystem"},
                                status_code=404)
        return {"ok": True, "subsystem": name, "enabled": bool(enabled)}

    @app.post("/api/volume")
    async def set_volume(percent: int):
        value = service.volume.set_percent(percent)
        return {"ok": value is not None, "percent": value}

    @app.post("/api/brightness")
    async def set_brightness(percent: int):
        value = service.brightness.set_percent(percent)
        return {"ok": True, "percent": value}

    # ------------------------------------------------------------------
    # settings / calibration (queued to the worker thread)
    # ------------------------------------------------------------------
    def _run(fn):
        ok, result = service.submit(fn)
        if ok:
            return {"ok": True, "result": result}
        return JSONResponse({"ok": False, "error": str(result)}, status_code=400)

    @app.post("/api/settings/enter")
    async def settings_enter():
        return _run(service._enter_settings)

    @app.post("/api/settings/exit")
    async def settings_exit():
        return _run(service._exit_settings)

    @app.post("/api/settings/calibrate")
    async def settings_calibrate():
        def task():
            if not service.settings.active:
                service.settings.enter()
            service.settings.start_calibration()
            return None
        return _run(task)

    @app.post("/api/settings/custom")
    async def settings_custom(name: str = ""):
        name = (name or "").strip()
        if not name:
            return JSONResponse({"ok": False, "error": "a gesture name is required"},
                                status_code=400)
        def task():
            if not service.settings.active:
                service.settings.enter()
            return service.settings.start_custom_recording(name)
        ok, result = service.submit(task)
        if not ok:
            return JSONResponse({"ok": False, "error": str(result)}, status_code=400)
        if result:  # validation error message
            return JSONResponse({"ok": False, "error": result}, status_code=400)
        return {"ok": True}

    @app.post("/api/settings/bind")
    async def settings_bind(gesture: str = "", command: str = ""):
        gesture = (gesture or "").strip()
        command = (command or "").strip()
        if not gesture or not command:
            return JSONResponse({"ok": False, "error": "gesture and command are required"},
                                status_code=400)
        return _run(lambda: service.settings.bind_command_direct(gesture, command))

    @app.post("/api/settings/manual")
    async def settings_manual(on: float, off: float, pinch_on: float, pinch_off: float):
        return _run(lambda: service.settings.apply_manual(on, off, pinch_on, pinch_off))

    # ------------------------------------------------------------------
    # profiles
    # ------------------------------------------------------------------
    @app.post("/api/profile/save")
    async def profile_save(name: str):
        def task():
            path = service.settings.save_as(name)
            service._profile_loaded = True
            return path
        return _run(task)

    @app.post("/api/profile/load")
    async def profile_load(name: str = ""):
        name = (name or "").strip()
        if not name:
            return JSONResponse({"ok": False, "error": "a profile name is required"},
                                status_code=400)
        def task():
            error = service.settings.load_named(name)
            if error is None:
                service._profile_loaded = True
                service._apply_profile()
            return error
        ok, result = service.submit(task)
        if not ok:
            return JSONResponse({"ok": False, "error": str(result)}, status_code=400)
        if result:
            return JSONResponse({"ok": False, "error": result}, status_code=400)
        return {"ok": True}

    @app.post("/api/profile/reset")
    async def profile_reset():
        def task():
            service.settings.reset_now()
            service._apply_profile()
            return None
        return _run(task)

    # ------------------------------------------------------------------
    # WebSocket — live state push
    # ------------------------------------------------------------------
    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await manager.connect(ws)
        try:
            await ws.send_json({"type": "state", **service.snapshot()})
            while True:
                # clients keep the socket warm; commands go over REST
                await ws.receive_text()
        except WebSocketDisconnect:
            pass
        except Exception:  # noqa: BLE001
            pass
        finally:
            await manager.disconnect(ws)

    async def broadcaster():
        """Push the snapshot to every client every BROADCAST_INTERVAL."""
        while True:
            try:
                await manager.broadcast({"type": "state", **service.snapshot()})
            except Exception:  # noqa: BLE001 — keep the loop alive
                logger.exception("Broadcast failed.")
            await asyncio.sleep(BROADCAST_INTERVAL)

    @app.on_event("startup")
    async def on_startup():
        app.state.broadcast_task = asyncio.create_task(broadcaster())

    @app.on_event("shutdown")
    async def on_shutdown():
        app.state.broadcast_task.cancel()
        service.stop()

    return app


def run(service: HandControlApp, host: str = "127.0.0.1", port: int = 8000,
        open_browser: bool = True) -> None:
    """Serve the dashboard until interrupted."""
    import uvicorn

    app = create_app(service)
    url = f"http://{host}:{port}"
    logger.info("Dashboard: %s", url)
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
