"""Serve the local annotation editor, or export completed human annotations."""
import argparse
import hmac
import json
import secrets
import socket
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from .annotation import AnnotationStore, export_reviewed


def create_app(store, token):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    assets = Path(__file__).with_name("annotation_ui")

    @app.middleware("http")
    async def boundary(request, call_next):
        host = request.headers.get("host", "")
        if host.split(":")[0] not in ("127.0.0.1", "localhost", "testserver"):
            return JSONResponse({"detail": "Loopback only"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{host}":
            return JSONResponse({"detail": "Foreign origin rejected"}, status_code=403)
        response = await call_next(request)
        response.headers.update({"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                                 "Referrer-Policy": "no-referrer", "Content-Security-Policy":
                                 "default-src 'self'; img-src 'self' blob:; style-src 'self'; "
                                 "script-src 'self'; connect-src 'self'; frame-ancestors 'none'"})
        return response

    def authorize(request: Request):
        if not hmac.compare_digest(request.headers.get("authorization", ""), "Bearer " + token):
            raise HTTPException(401, "Откройте редактор через команду запуска.")

    @app.exception_handler(ValueError)
    async def invalid(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.exception_handler(KeyError)
    async def missing(request, error):
        return JSONResponse({"detail": "Unknown image or missing annotation field"}, status_code=404)

    @app.get("/")
    def index():
        return FileResponse(assets / "index.html", media_type="text/html")

    @app.get("/editor.js")
    def javascript():
        return FileResponse(assets / "editor.js", media_type="text/javascript")

    @app.get("/editor.css")
    def stylesheet():
        return FileResponse(assets / "editor.css", media_type="text/css")

    auth = [Depends(authorize)]

    @app.get("/api/workspace", dependencies=auth)
    def workspace():
        return store.summary()

    @app.get("/api/items/{identifier}", dependencies=auth)
    def annotation(identifier: str):
        return store.get(identifier)

    @app.get("/api/items/{identifier}/image", dependencies=auth)
    def image(identifier: str):
        return FileResponse(store.image_path(identifier), media_type="image/png")

    @app.get("/api/items/{identifier}/proposal", dependencies=auth)
    def proposal(identifier: str, threshold: float = .5):
        store.image_path(identifier)
        if not store.proposals or identifier not in store.proposals.rows:
            raise HTTPException(404, "No proposal for this image")
        return store.proposals.get(identifier, threshold)

    @app.put("/api/items/{identifier}", dependencies=auth)
    async def save(identifier: str, request: Request):
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > 16 * 1024**2:
                raise HTTPException(413, "Annotation exceeds 16 MiB.")
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeError) as error:
            raise HTTPException(400, "Invalid annotation JSON") from error
        if not isinstance(payload, dict):
            raise HTTPException(400, "Expected an annotation object")
        return store.save(identifier, payload)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--export", type=Path, help="New output directory; export reviewed masks only")
    parser.add_argument("--connection-file", type=Path)
    parser.add_argument("--proposals", type=Path, help="Optional unreviewed neural proposal manifest")
    parser.add_argument("--open", action="store_true", help="Open the local editor in your browser")
    args = parser.parse_args()
    if args.export:
        print(json.dumps(export_reviewed(args.workspace, args.export), indent=2))
        return
    store = AnnotationStore(args.workspace, args.proposals)
    token = secrets.token_urlsafe(32)
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    connection = args.connection_file or store.root / "annotation-connection.json"
    connection.parent.mkdir(parents=True, exist_ok=True)
    connection.write_text(json.dumps({"url": url, "token": token}), encoding="utf-8")
    if args.open:
        webbrowser.open(url + "/#" + token)
    print(f"Annotation editor: {len(store.rows)} images; {url}. Ctrl+C stops it.", flush=True)
    server = uvicorn.Server(uvicorn.Config(create_app(store, token), log_level="warning", access_log=False))
    try:
        server.run(sockets=[listener])
    finally:
        listener.close()
        connection.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
