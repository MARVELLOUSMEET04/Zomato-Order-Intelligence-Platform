"""Build and run the public container using a loopback-only Ollama service."""

import argparse
import os
import subprocess
import time
from contextlib import contextmanager
from urllib.error import URLError
from urllib.request import urlopen


@contextmanager
def ollama_server():
    service = subprocess.Popen(["ollama", "serve"])
    try:
        deadline = time.monotonic() + 45
        while True:
            if service.poll() is not None:
                raise RuntimeError("Ollama exited before becoming ready")
            try:
                with urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as response:
                    if response.status == 200:
                        break
            except (URLError, TimeoutError):
                if time.monotonic() >= deadline:
                    raise RuntimeError("Ollama did not become ready") from None
                time.sleep(0.5)
        yield
    finally:
        if service.poll() is None:
            service.terminate()
            try:
                service.wait(timeout=10)
            except subprocess.TimeoutExpired:
                service.kill()
                service.wait()


def prepare():
    from app.local_model import MODEL
    from app.retrieval import build_index, cross_encoder

    build_index()
    cross_encoder()
    with ollama_server():
        subprocess.run(["ollama", "pull", MODEL], check=True, timeout=900)


def serve():
    import uvicorn

    os.environ.pop("PARTD_EVAL_CACHE", None)
    with ollama_server():
        uvicorn.run("showcase:app", host="0.0.0.0", port=7860, access_log=False)


def make_app():
    from threading import Lock

    from fastapi.responses import JSONResponse, RedirectResponse

    from app.main import app as api

    support_slot = Lock()

    @api.middleware("http")
    async def showcase_routes(request, call_next):
        if request.method == "GET" and request.url.path == "/":
            return RedirectResponse("/journey/dispatch/")
        if request.method != "POST" or request.url.path != "/support/ask":
            return await call_next(request)
        if not support_slot.acquire(blocking=False):
            return JSONResponse({"detail": "Policy Desk is busy. Try again in a moment."}, status_code=503)
        try:
            return await call_next(request)
        finally:
            support_slot.release()

    return api


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "serve"))
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    else:
        serve()
else:
    app = make_app()
