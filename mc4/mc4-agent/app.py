#!/usr/bin/env python3
"""MC4 thin client — Contract vermutet wie MC3: pro Query ein neuer Prozess.

Aufruf (beide Varianten werden unterstützt, weil der echte Contract unbekannt ist):
    python3 app.py --query-id query_01 --query "…"
    python3 app.py --query "…" --query-id query_01
    python3 app.py --query "…"                 # query-id wird dann abgeleitet
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

OUTPUT_DIR = Path(os.environ.get("MC4_OUTPUT_DIR", "/app/output"))
INDEX_DIR = Path(os.environ.get("MC4_INDEX_DIR", "/app/index"))
SOCK = INDEX_DIR / "server.sock"
PIDF = INDEX_DIR / "server.pid"
SERVER = Path(__file__).resolve().parent / "server.py"

RPC_TIMEOUT = 25.0


def log(*a):
    print("[client]", *a, file=sys.stderr, flush=True)


def rpc(req: dict, timeout: float) -> dict:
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
        if b"\n" not in buf:
            raise RuntimeError("no reply")
        return json.loads(buf.split(b"\n", 1)[0].decode("utf-8", "replace"))
    finally:
        s.close()


def ping(t=0.8) -> bool:
    try:
        return bool(rpc({"op": "ping"}, t).get("ok"))
    except Exception:
        return False


def pid_alive() -> bool:
    try:
        pid = int(PIDF.read_text().strip())
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def spawn():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    logf = open(INDEX_DIR / "server.log", "a")
    subprocess.Popen([sys.executable, str(SERVER)], stdout=logf, stderr=logf,
                     stdin=subprocess.DEVNULL, start_new_session=True, close_fds=True)


def ensure_server(deadline: float = 20.0) -> bool:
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
    ap.add_argument("--query", help="natural-language request")
    ap.add_argument("--query-id", help="output stem")
    ap.add_argument("--corpus", help="ignored (MC3 contract compatibility)")
    ap.add_argument("--index", help="ignored (MC3 contract compatibility)")
    args = ap.parse_args()

    qid = args.query_id or ("query_" + str(int(time.time()))[-4:])
    query = args.query or ""

    answer, cites, conf = "", [], 0.0
    if query:
        if not ensure_server():
            log("server did not come up")
        else:
            try:
                r = rpc({"op": "query", "query": query}, RPC_TIMEOUT)
                if r.get("ok"):
                    answer = str(r.get("answer", ""))
                    cites = [str(c) for c in r.get("citations", [])]
                    conf = float(r.get("confidence", 0.0))
            except Exception as exc:
                log("query failed:", repr(exc))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / f"{qid}_output.json"
    out.write_text(json.dumps({"answer": answer, "citations": cites, "confidence": conf},
                              ensure_ascii=False), encoding="utf-8")
    log("wrote", str(out), "|", repr(answer)[:80], "|", cites[:2])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
