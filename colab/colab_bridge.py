# Colab side of CCColab bridge.
# Usage in a Colab cell:
#     !pip install -q fastapi uvicorn pyngrok nest_asyncio python-multipart
#     import os; os.environ["NGROK_AUTHTOKEN"] = "YOUR_TOKEN_HERE"
#     %run colab_bridge.py
# The cell will print a URL + token; paste the printed `colab-run connect ...`
# line into your local WSL terminal.

import io
import json
import os
import pathlib
import secrets
import subprocess
import sys
import threading
import time
import traceback
import uuid
from contextlib import redirect_stderr, redirect_stdout

import nest_asyncio
import uvicorn
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pyngrok import conf, ngrok

nest_asyncio.apply()

PORT = 8000
WORKDIR = pathlib.Path("/content/colab_bridge_work")
WORKDIR.mkdir(exist_ok=True)
TOKEN = secrets.token_urlsafe(24)
JOBS: dict[str, dict] = {}
KERNEL_NS: dict = {"__name__": "__colab_bridge__"}
_kernel_lock = threading.Lock()

if os.environ.get("NGROK_AUTHTOKEN"):
    conf.get_default().auth_token = os.environ["NGROK_AUTHTOKEN"]

app = FastAPI()


def _auth(authorization: str | None):
    if authorization != f"Bearer {TOKEN}":
        raise HTTPException(401, "unauthorized")


class LiveBuffer(io.TextIOBase):
    def __init__(self, job_id: str, key: str):
        self.job_id = job_id
        self.key = key

    def write(self, s):
        JOBS[self.job_id][self.key] += s
        return len(s)

    def flush(self):
        pass


def _new_job() -> str:
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {
        "state": "running",
        "stdout": "",
        "stderr": "",
        "exit_code": None,
        "started": time.time(),
    }
    return job_id


def _run_exec(job_id: str, code: str):
    with _kernel_lock:
        out = LiveBuffer(job_id, "stdout")
        err = LiveBuffer(job_id, "stderr")
        try:
            with redirect_stdout(out), redirect_stderr(err):
                exec(compile(code, "<colab-bridge>", "exec"), KERNEL_NS)
            JOBS[job_id]["exit_code"] = 0
            JOBS[job_id]["state"] = "done"
        except SystemExit as e:
            JOBS[job_id]["exit_code"] = int(e.code) if isinstance(e.code, int) else 0
            JOBS[job_id]["state"] = "done"
        except BaseException:
            err.write(traceback.format_exc())
            JOBS[job_id]["exit_code"] = 1
            JOBS[job_id]["state"] = "failed"


def _run_script(job_id: str, script: str, args: list[str]):
    try:
        proc = subprocess.Popen(
            ["python", "-u", str(WORKDIR / script), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(WORKDIR),
            text=True,
            bufsize=1,
        )
    except Exception:
        JOBS[job_id]["stderr"] = traceback.format_exc()
        JOBS[job_id]["exit_code"] = 1
        JOBS[job_id]["state"] = "failed"
        return

    def pump(stream, key):
        for line in iter(stream.readline, ""):
            JOBS[job_id][key] += line
        stream.close()

    t_out = threading.Thread(target=pump, args=(proc.stdout, "stdout"), daemon=True)
    t_err = threading.Thread(target=pump, args=(proc.stderr, "stderr"), daemon=True)
    t_out.start()
    t_err.start()
    proc.wait()
    t_out.join()
    t_err.join()
    JOBS[job_id]["exit_code"] = proc.returncode
    JOBS[job_id]["state"] = "done" if proc.returncode == 0 else "failed"


@app.get("/health")
def health(authorization: str | None = Header(None)):
    _auth(authorization)
    info = {
        "ok": True,
        "cwd": str(WORKDIR),
        "python": sys.version.split()[0],
        "gpu": False,
        "gpu_name": None,
    }
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = True
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


@app.post("/jobs")
def create_job(
    mode: str = Form(...),
    code: str = Form(""),
    script: str = Form(""),
    args: str = Form("[]"),
    authorization: str | None = Header(None),
):
    _auth(authorization)
    job_id = _new_job()
    if mode == "exec":
        threading.Thread(target=_run_exec, args=(job_id, code), daemon=True).start()
    elif mode == "run":
        threading.Thread(
            target=_run_script, args=(job_id, script, json.loads(args)), daemon=True
        ).start()
    else:
        raise HTTPException(400, f"unknown mode: {mode}")
    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
def get_job(
    job_id: str, offset: int = 0, authorization: str | None = Header(None)
):
    _auth(authorization)
    if job_id not in JOBS:
        raise HTTPException(404, "unknown job")
    j = JOBS[job_id]
    return {
        "state": j["state"],
        "stdout_chunk": j["stdout"][offset:],
        "stdout_len": len(j["stdout"]),
        "stderr": j["stderr"] if j["state"] != "running" else "",
        "exit_code": j["exit_code"],
    }


@app.post("/files")
async def upload(
    path: str = Form(...),
    file: UploadFile = File(...),
    authorization: str | None = Header(None),
):
    _auth(authorization)
    dest = WORKDIR / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        f.write(await file.read())
    return {"path": str(dest.relative_to(WORKDIR)), "size": dest.stat().st_size}


@app.get("/files")
def download(path: str, authorization: str | None = Header(None)):
    _auth(authorization)
    p = WORKDIR / path
    if not p.exists() or not p.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(p)


@app.post("/reset")
def reset_kernel(authorization: str | None = Header(None)):
    _auth(authorization)
    global KERNEL_NS
    KERNEL_NS = {"__name__": "__colab_bridge__"}
    return {"ok": True}


def start():
    ngrok.kill()
    tunnel = ngrok.connect(PORT, "http")
    url = tunnel.public_url.replace("http://", "https://")
    bar = "=" * 64
    print(bar)
    print("COLAB BRIDGE READY")
    print(f"  URL:   {url}")
    print(f"  TOKEN: {TOKEN}")
    print()
    print("Paste this in your local WSL terminal:")
    print(f'  colab-run connect --url "{url}" --token "{TOKEN}"')
    print(bar)
    threading.Thread(
        target=lambda: uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning"),
        daemon=True,
    ).start()
    time.sleep(1)
    print("server running in background — keep this cell/runtime alive")


start()
