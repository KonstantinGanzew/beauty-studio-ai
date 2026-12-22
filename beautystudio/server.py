import hmac
import json
import logging
import mimetypes
import os
import secrets
import socket
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .engines import Engines
from .jobs import JobManager, purge_old_jobs
from .isolated_inference import IsolatedInference
from .model_store import MODEL_DIR, ROOT, manifest
from .pipeline import RunOptions

# Windows registry entries can label .js as text/plain. nosniff must stay enabled.
mimetypes.init()
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")


def data_home() -> Path:
    return Path(os.environ.get("BEAUTY_STUDIO_DATA", str(
        Path(os.environ.get("LOCALAPPDATA", Path.home())) / "BeautyStudioAI"
    )))


def create_app(manager: JobManager, token: str) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        yield
        manager.close()

    app = FastAPI(title="BEAUTY STUDIO AI", version=__version__, docs_url=None,
                  redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.middleware("http")
    async def boundary(request: Request, call_next):
        host = request.headers.get("host", "").split(":")[0]
        if host not in ("127.0.0.1", "localhost", "testserver"):
            return JSONResponse({"detail": "Loopback requests only"}, status_code=403)
        origin = request.headers.get("origin")
        expected = f"{request.url.scheme}://{request.headers.get('host')}"
        if origin and origin != expected:
            return JSONResponse({"detail": "Cross-origin requests are disabled"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; style-src 'self'; "
            "script-src 'self'; connect-src 'self'; frame-ancestors 'none'"
        )
        return response

    def authorized(request: Request):
        supplied = request.headers.get("authorization", "")
        if not hmac.compare_digest(supplied, "Bearer " + token):
            raise HTTPException(401, "Сервис требует локальный токен. Переподключите панель.")

    @app.exception_handler(KeyError)
    async def missing(request, error):
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    auth = [Depends(authorized)]

    @app.get("/v1/health", dependencies=auth)
    def health():
        face_parser_present = all((MODEL_DIR / "face_parser" / name).is_file()
                                  for name in ("model-card.json", "easyportrait-fpn-1024.onnx"))
        proposals_present = all((MODEL_DIR / "blemish_proposals" / name).is_file()
                                for name in ("model-card.json", "blemish-proposals.onnx"))
        return {"service": "beauty-studio-ai", "version": __version__,
                "models": {item["id"]: (MODEL_DIR / item["filename"]).is_file() for item in manifest()},
                "capabilities": {"skin_mask": True, "heal": "selection", "auto_heal": False,
                                 "face_protection": True, "skin_refinement": True,
                                 "white_teeth": face_parser_present, "detailed_face_skin": face_parser_present,
                                 "portrait_volumes": "experimental-face",
                                 "heal_proposals": proposals_present},
                "skin_provider": "MediaPipe CPU", "heal_provider": manager.engines.heal.provider,
                "inference_isolated": manager.runner is not None}

    @app.post("/v1/jobs", dependencies=auth)
    def create():
        return manager.create()

    @app.get("/v1/jobs/{job_id}", dependencies=auth)
    def status(job_id: str):
        return manager.snapshot(job_id)

    @app.put("/v1/jobs/{job_id}/upload/{kind}", dependencies=auth)
    async def upload(job_id: str, kind: str, request: Request):
        if kind not in ("input", "selection"):
            raise HTTPException(404)
        job = manager.get(job_id)
        if job.state != "created":
            raise HTTPException(409, "Задание уже запущено.")
        # Separate temporary names avoid observing a partial upload as an input.
        temporary = job.directory / f"upload-{secrets.token_hex(8)}.part"
        total = 0
        try:
            with temporary.open("wb") as stream:
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > 384 * 1024**2:
                        raise HTTPException(413, "PNG должен быть меньше 384 MiB.")
                    stream.write(chunk)
            from .imaging import load_mask, load_rgb
            if kind == "input":
                load_rgb(temporary)
            else:
                from PIL import Image
                with Image.open(job.directory / "input.png") as source:
                    load_mask(temporary, (source.height, source.width))
            with manager.lock:
                if job.state != "created":
                    raise HTTPException(409, "Задание уже запущено.")
                temporary.replace(job.directory / f"{kind}.png")
        except (OSError, ValueError) as error:
            raise HTTPException(400, str(error)) from error
        finally:
            temporary.unlink(missing_ok=True)
        return {"bytes": total}

    @app.post("/v1/jobs/{job_id}/run", dependencies=auth)
    def run(job_id: str, options: RunOptions):
        return manager.submit(job_id, options)

    @app.post("/v1/jobs/{job_id}/cancel", dependencies=auth)
    def cancel(job_id: str):
        return manager.cancel_job(job_id)

    @app.delete("/v1/jobs/{job_id}", dependencies=auth)
    def remove(job_id: str):
        manager.remove(job_id)
        return {"removed": True}

    @app.get("/v1/jobs/{job_id}/files/{filename}", dependencies=auth)
    def artifact(job_id: str, filename: str):
        if filename not in ("before.png", "after.png", "mask_preview.png", "effect.png", "mask.png",
                            "result.png", "report.json", "protected.png", "protection_preview.png"):
            raise HTTPException(404)
        job = manager.get(job_id)
        if job.state != "done":
            raise HTTPException(409, "Результат ещё не готов.")
        return FileResponse(job.directory / filename)

    @app.get("/")
    def index():
        return FileResponse(ROOT / "extension" / "index.html")

    app.mount("/js", StaticFiles(directory=ROOT / "extension" / "js"), name="js")
    app.mount("/css", StaticFiles(directory=ROOT / "extension" / "css"), name="css")
    return app


def serve(device: str = "auto") -> None:
    home = data_home()
    home.mkdir(parents=True, exist_ok=True)
    # Hold a single-instance lock for the service lifetime.
    lock = (home / "service.lock").open("a+b")
    lock.seek(0)
    if os.name == "nt":
        import msvcrt
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            lock.close()
            raise RuntimeError("Сервис уже запущен.") from error
    purge_old_jobs(home / "jobs")
    manager = JobManager(home / "jobs", Engines(device=device),
                         runner=IsolatedInference(home / "jobs", MODEL_DIR, device))
    token = secrets.token_urlsafe(32)
    app = create_app(manager, token)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    connection = {"port": port, "token": token, "pid": os.getpid(), "root": str(ROOT)}
    temporary = home / "connection.tmp"
    temporary.write_text(json.dumps(connection), encoding="utf-8")
    os.chmod(temporary, 0o600)
    temporary.replace(home / "connection.json")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # An abandoned upload/download must not retain the instance lock forever.
    # Uvicorn cancels pending HTTP tasks after this grace period; lifespan then
    # cancels inference and bounds unresponsive child termination through manager.close().
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False,
                                           timeout_graceful_shutdown=5))

    @app.post("/v1/shutdown")
    def shutdown(request: Request):
        if not hmac.compare_digest(request.headers.get("authorization", ""), "Bearer " + token):
            raise HTTPException(401)
        server.should_exit = True
        return {"stopping": True}

    try:
        server.run(sockets=[sock])
    finally:
        sock.close()
        (home / "connection.json").unlink(missing_ok=True)
        lock.close()
