#!/usr/bin/env python3
"""MC5 thin client — Aufruf vermutlich: --repo <pfad> --task "<bug/task>" [--output-id X]

Unterstützt zusätzlich --index (No-op), falls der Harness wie bei MC3 aufruft.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

OUTPUT_DIR = Path(os.environ.get("MC5_OUTPUT_DIR", "/app/output"))
INDEX_DIR = Path(os.environ.get("MC5_INDEX_DIR", "/app/index"))
SOCK = INDEX_DIR / "server.sock"
PIDF = INDEX_DIR / "server.pid"
SERVER = Path(__file__).resolve().parent / "server.py"
RPC_TIMEOUT = 45.0


def log(*a):
    print("[client]", *a, file=sys.stderr, flush=True)


def rpc(req, timeout):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.settimeout(timeout)
        s.connect(str(SOCK))
        s.sendall((json.dumps(req) + "\n").encode())
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
        return json.loads(buf.split(b"\n", 1)[0].decode("utf-8", "replace"))
    finally:
        s.close()


def ping():
    try:
        return bool(rpc({"op": "ping"}, 0.8).get("ok"))
    except Exception:
        return False


def pid_alive():
    try:
        os.kill(int(PIDF.read_text().strip()), 0)
        return True
    except Exception:
        return False


def spawn():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    logf = open(INDEX_DIR / "server.log", "a")
    subprocess.Popen([sys.executable, str(SERVER)], stdout=logf, stderr=logf,
                     stdin=subprocess.DEVNULL, start_new_session=True, close_fds=True)


def ensure(deadline=25.0):
    t0 = time.time()
    if ping():
        return True
    spawned = 0
    while time.time() - t0 < deadline:
        if ping():
            return True
        if not pid_alive() and spawned < 2 and time.time() - t0 > 3:
            spawn()
            spawned += 1
        time.sleep(0.4)
    return ping()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=False, help="repository path")
    ap.add_argument("--task", required=False, help="bug report / task description")
    ap.add_argument("--output-id", default=None)
    ap.add_argument("--index", default=None, help="no-op for compatibility")
    args = ap.parse_args()

    oid = args.output_id or "output_" + str(int(time.time()))[-4:]
    result = {"patch": "", "files": [], "confidence": 0.0, "tests": "none"}
    if args.repo and args.task:
        if not ensure():
            log("server did not come up")
        else:
            try:
                r = rpc({"op": "fix", "repo": args.repo, "task": args.task}, RPC_TIMEOUT)
                if r.get("ok"):
                    result = {k: r.get(k, result[k]) for k in result}
            except Exception as exc:
                log("fix failed:", repr(exc))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / f"{oid}_output.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    log("wrote", str(out), "| files:", result["files"], "| tests:", result["tests"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
