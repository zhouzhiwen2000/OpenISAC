"""Studio HTTP application. All configuration edits use the same draft validator."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import time
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from .runtime import Runtime
from .config import ConfigDocument
from .hardware import command, snapshot, uhd_settings
from .planner import allocate, isolation_reference
from . import executor, radios, uhd
from .threads import thread_layout
from .isolation import build_cpu_plan


def create_app(editor, secret=None, ttl=3600, *, program_dir=None):
    root = editor.repo_root
    runtime = Runtime(editor.build_dir, program_dir=program_dir)

    @asynccontextmanager
    async def lifespan(app):
        runtime.sampler.start()
        try:
            yield
        finally:
            await asyncio.to_thread(runtime.close)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    lock = RLock()
    radio_lock = RLock()
    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
    presets = {p.name: p for side in ("BS", "UE") for p in (root / "config").glob(side + "_*.yaml")}

    sessions = {}
    attempts = {}
    cookie = "__Host-studio"

    def authorized(request):
        if secret is None:
            return (
                request.client is not None
                and request.client.host in {"127.0.0.1", "::1", "testclient"}
                and request.url.hostname in {"localhost", "127.0.0.1", "::1", "testserver"}
            )
        return (
            request.url.scheme in {"https", "wss"}
            and sessions.get(request.cookies.get(cookie), 0) > time.monotonic()
        )

    @app.middleware("http")
    async def check_session(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"error": "Origin mismatch"}, 403)
        if (
            request.method == "POST"
            and request.headers.get("content-type", "").split(";")[0] != "application/json"
        ):
            return JSONResponse({"error": "JSON required"}, 415)
        if secret is not None and request.url.scheme != "https":
            return JSONResponse({"error": "HTTPS required"}, 403)
        if request.method == "GET" and request.url.path == "/icon.svg":
            return FileResponse(Path(__file__).with_name("icon.svg"), media_type="image/svg+xml")
        if not authorized(request) and request.url.path != "/api/login":
            if request.url.path == "/" and secret is not None:
                return FileResponse(
                    Path(__file__).with_name("login.html"), headers={"Cache-Control": "no-store"}
                )
            return JSONResponse({"error": "Sign in required"}, 401)
        result = await call_next(request)
        result.headers["Cache-Control"] = "no-store"
        result.headers["X-Frame-Options"] = "DENY"
        result.headers["X-Content-Type-Options"] = "nosniff"
        return result

    @app.post("/api/login")
    async def login(request: Request, payload: dict):
        if secret is None:
            return JSONResponse({"error": "Local only"}, 403)
        ip = request.client.host
        now = time.monotonic()
        attempts[ip] = [t for t in attempts.get(ip, []) if now - t < 60]
        if len(attempts[ip]) >= 8:
            return JSONResponse({"error": "Try later"}, 429)
        password = payload.get("password", "")
        if not isinstance(password, str) or not secrets.compare_digest(password.encode(), secret.encode()):
            attempts[ip].append(now)
            return JSONResponse({"error": "Invalid login"}, 401)
        for sid in [s for s, end in sessions.items() if end <= now]:
            sessions.pop(sid, None)
        token = secrets.token_urlsafe(32)
        sessions[token] = now + ttl
        response = JSONResponse({"ok": True})
        response.set_cookie(cookie, token, secure=True, httponly=True, samesite="strict", max_age=ttl)
        return response

    @app.post("/api/logout")
    async def logout(request: Request):
        sessions.pop(request.cookies.get(cookie), None)
        response = JSONResponse({"ok": True})
        response.delete_cookie(cookie, secure=True, httponly=True, samesite="strict")
        return response

    @app.post("/api/runtime")
    def control(payload: dict):
        action = payload.get("action")
        side = payload.get("side")
        with lock:
            if action == "start":
                if side not in ("bs", "ue") or payload.get("backend") not in ("cpu", "cuda"):
                    raise ValueError("Invalid program")
                if not radio_lock.acquire(blocking=False):
                    raise ValueError("Wait for radio discovery to finish")
                try:
                    return runtime.start(
                        side,
                        payload["backend"],
                        payload.get("uhd") is True
                        or (
                            payload.get("uhd") == "auto" and (editor.build_dir / "studio-uhd.conf").is_file()
                        ),
                        payload.get("scope") is True,
                    )
                finally:
                    radio_lock.release()
            if action == "profile":
                return runtime.profile(side, payload.get("module"), payload.get("enabled"))
            if action == "stop":
                return runtime.stop(side)
            if action in ("baseline", "compare"):
                return runtime.compare(int(payload.get("samples", 30)), action == "baseline")
            raise ValueError("Unknown action")

    @app.get("/api/runtime")
    def status(brief: bool = False):
        return runtime.status(brief=brief)

    @app.websocket("/ws/runtime")
    async def stream(ws: WebSocket):
        if not authorized(ws) or ws.headers.get("origin") != (
            "https" if secret else "http"
        ) + "://" + ws.headers.get("host", ""):
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            with runtime.lock:
                history = list(runtime.history)
            await ws.send_json({"history": history})
            while authorized(ws):
                await ws.send_json(await asyncio.to_thread(runtime.status))
                await asyncio.sleep(1)
            await ws.close(code=1008)
        except (WebSocketDisconnect, OSError):
            return

    @app.exception_handler(KeyError)
    @app.exception_handler(TypeError)
    @app.exception_handler(RuntimeError)
    @app.exception_handler(ValueError)
    @app.exception_handler(OSError)
    async def error(request, exc):
        return JSONResponse({"ok": False, "error": str(exc)}, 400)

    @app.get("/")
    def index():
        state = {"authenticated": secret is not None, "templates": sorted(presets)}
        html = Path(__file__).with_name("index.html").read_text()
        return HTMLResponse(html.replace("{{APP_STATE_JSON}}", json.dumps(state).replace("<", r"\u003c")))

    @app.get("/api/hardware")
    def hardware():
        result = snapshot()
        result["network"]["studio_uhd"] = uhd_settings(editor.build_dir / "studio-uhd.conf")
        return result

    @app.post("/api/radios")
    def discover(payload: dict):
        with radio_lock:
            device = payload.get("device")
            if device is not None and any(p.poll() is None for p, *_ in runtime.processes.values()):
                raise ValueError("Stop the active radio program before probing channels")
            try:
                devices = radios.discover(payload.get("backend"), device)
            except (FileNotFoundError, PermissionError):
                devices = []
            return {"devices": devices}

    @app.get("/api/radio-route")
    def route(addr: str):
        target = str(ipaddress.IPv4Address(addr))
        rows = json.loads(command("ip", "-j", "route", "get", target) or "[]")
        return {"interface": rows[0].get("dev") if rows else None}

    def document(name, template):
        tab = editor.tab_config(name)
        if template:
            if template not in presets or not template.startswith(name.upper() + "_"):
                raise ValueError("Invalid template")
            return ConfigDocument.load(name, presets[template])
        return ConfigDocument.load(name, tab.yaml_path, tab.sample_candidates)

    @app.get("/api/config")
    def load(name: str, template: str = ""):
        with lock:
            if not template:
                return editor.load_config(name)
            return {
                "ok": True,
                "template": template,
                "path": str(editor.tab_config(name).yaml_path),
                **document(name, template).form(),
            }

    @app.post("/api/config/save")
    def save(payload: dict):
        with lock:
            name = payload.get("name", "")
            draft = document(name, payload.get("template")).preview(payload)
            draft.path = editor.tab_config(name).yaml_path
            draft.save()
            return {**editor.load_config(name), "warnings": draft.warnings}

    @app.post("/api/cpu-plan")
    def plan(payload: dict):
        with lock:
            name = payload.get("name", "")
            source = document(name, payload.get("template")).preview(payload).sections
            peer = None
            if payload.get("isolate_both"):
                other = "ue" if name == "bs" else "bs"
                patch = payload.get("peer") or {}
                peer = document(other, patch.get("template")).preview(patch).sections
            return {
                "ok": True,
                **build_cpu_plan(
                    source,
                    name,
                    backend=payload.get("backend", "cpu"),
                    peer_data=peer,
                    peer_backend=payload.get("peer_backend", "cpu"),
                    isolate_enabled=payload.get("isolate_cpu", True),
                    override_isolate_spec=payload.get("isolate_cpu_spec"),
                ),
            }

    settings = editor.build_dir / "studio.json"

    @app.get("/api/settings")
    def read_settings():
        with lock:
            return json.loads(settings.read_text()) if settings.exists() else {}

    @app.post("/api/settings")
    def write_settings(payload: dict):
        with lock:
            settings.parent.mkdir(parents=True, exist_ok=True)
            temp = settings.with_suffix(".json.tmp")
            temp.write_text(json.dumps(payload, indent=2))
            temp.replace(settings)
        return {"ok": True}

    @app.post("/api/allocate")
    def placement(payload: dict):
        threads = []
        with lock:
            for name, patch in payload["drafts"].items():
                source = document(name, patch.get("template")).preview(patch).sections
                threads.extend(thread_layout(source, side=name, backend=patch.get("backend", "cpu")))
        host = snapshot(interval=0.08)
        if payload.get("reference") is True:
            return isolation_reference(host, threads, payload["options"])
        result = allocate(
            host,
            threads,
            payload["options"],
            payload.get("automatic", False),
            scope=payload.get("scope") is True,
        )
        running = runtime.status()["programs"]
        policies = {
            t["role"]: dict(policy=t["policy"], priority=t["priority"])
            for side, prog in running.items()
            if prog["code"] is None
            and side in payload["drafts"]
            and prog["backend"] == payload["drafts"][side].get("backend", "cpu")
            for t in prog["threads"]
            if t["role"]
        }
        for row in result["threads"]:
            row["running"] = policies.get(row["role"])
        return {**result, "devices": host["pci"]}

    @app.post("/api/tuning")
    def tune(payload: dict, request: Request):
        with lock:
            action = payload.get("action")
            if action in {"uhd-preview", "uhd-save"}:
                path, text = uhd.render(payload["values"], editor.build_dir, payload.get("bdf", ""))
                if action == "uhd-save":
                    if payload.get("expected", {}).get("content") != text:
                        raise ValueError("UHD settings changed. Preview again.")
                    path.parent.mkdir(exist_ok=True, parents=True)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(text)
                    tmp.replace(path)
                return {"path": str(path), "content": text}
            if action not in {
                "status",
                "apply",
                "restore",
                "preview",
                "driver-restore-preview",
                "driver-restore",
                "grub-preview",
                "grub-apply",
                "grub-restore",
                "grub-status",
            }:
                raise ValueError("Unknown tuning action")
            payload["peer"] = request.client.host
            try:
                return executor.call(payload)
            except (FileNotFoundError, ConnectionRefusedError, PermissionError) as exc:
                if action == "preview":
                    return {**executor.prepare(payload), "readonly": True}
                if action == "grub-preview":
                    return {"target": executor.grub_plan(payload["values"]), "readonly": True}
                raise RuntimeError("Studio tuning executor unavailable") from exc

    return app
