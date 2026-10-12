#!/usr/bin/env python3
"""MC3 thin client — the submission contract entry point.

Keeps the contract identical to the starter kit, but all heavy work lives in
server.py (one long-running process). Why:

  * The harness starts a NEW PROCESS for every question. Loading a model or
    re-parsing the corpus here would blow the 30 s per-question budget.
  * `--index` runs ONCE before any graded clock: it asks the daemon to walk and
    index the whole corpus (charged to the startup budget).
  * `--query` asks the daemon for an answer and writes it whole to
    /app/output/<query-id>_output.json — an answer that is never malformed,
    even if something goes wrong (we fall back to a valid refusal object).

The daemon is auto-started here if it is not running (the Dockerfile also
starts it at container start).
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

OUTPUT_DIR = Path(
    os.environ.get("MC3_OUTPUT_DIR")
    or os.environ.get("MC2_OUTPUT_DIR")
    or "/app/output"
)
INDEX_DIR = Path(os.environ.get("MC3_INDEX_DIR", "/app/index"))
SOCK_PATH = INDEX_DIR / "server.sock"
PID_PATH = INDEX_DIR / "server.pid"
SERVER_PATH = Path(__file__).resolve().parent / "server.py"
SERVER_LOG = INDEX_DIR / "server.log"

QUERY_RPC_TIMEOUT = 18.0   # seconds; per-question budget is 30 s end to end
QUERY_OVERALL_DEADLINE = 26.0


def _log(*a) -> None:
    print("[client]", *a, file=sys.stderr, flush=True)


def _rpc(req: dict, timeout: float) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.settimeout(timeout)
        s.connect(str(SOCK_PATH))
        s.sendall((json.dumps(req) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
        if b"\n" not in buf:
            raise RuntimeError("server closed connection without a reply")
        return json.loads(buf.split(b"\n", 1)[0].decode("utf-8", "replace"))
    finally:
        s.close()


def _ping(timeout: float = 1.0) -> bool:
    try:
        return bool(_rpc({"op": "ping"}, timeout).get("ok"))
    except Exception:
        return False


def _spawn_server() -> subprocess.Popen:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    logf = open(SERVER_LOG, "a")
    _log("spawning server:", SERVER_PATH)
    return subprocess.Popen(
        [sys.executable, str(SERVER_PATH)],
        stdout=logf,
        stderr=logf,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )


_SPAWN_COUNT = 0


def _pid_alive(pidfile: Path) -> bool:
    try:
        pid = int(pidfile.read_text().strip())
    except Exception:
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _try_spawn() -> None:
    global _SPAWN_COUNT
    if _SPAWN_COUNT >= 2:  # one initial spawn + at most one respawn per process
        return
    _SPAWN_COUNT += 1
    _spawn_server()


def _ensure_server(deadline_s: float) -> bool:
    """Return True once the daemon answers a ping, else False after timeout.

    Handles the startup race: while the daemon loads its models (up to a few
    minutes on cold start) it cannot answer yet. The daemon writes
    server.pid before loading, so a not-yet-answerable but LIVE server is
    waited on instead of being duplicated. Only if the pidfile is missing or
    its process is dead do we spawn (at most twice per client process).
    """
    t0 = time.time()
    if _ping():
        return True
    while time.time() - t0 < deadline_s:
        if _ping():
            return True
        # grace window: a just-spawned server needs a moment to write its
        # pidfile; only treat a missing pidfile as 'dead' after a few seconds
        if not _pid_alive(PID_PATH) and time.time() - t0 > 5.0:
            _try_spawn()
        time.sleep(0.5)
    return False


# --------------------------------------------------------------------------
# Contract functions
# --------------------------------------------------------------------------

def index(corpus: Path) -> None:
    """Ask the daemon to build and persist the index for `corpus`."""
    if not _ensure_server(deadline_s=600):
        raise RuntimeError("index: server did not come up in time")
    try:
        resp = _rpc({"op": "index", "corpus": str(corpus)}, timeout=900)
    except Exception as exc:  # noqa: BLE001 - one transparent retry
        _log("index rpc failed, retrying once:", repr(exc))
        if not _ensure_server(deadline_s=300):
            raise
        resp = _rpc({"op": "index", "corpus": str(corpus)}, timeout=900)
    if not resp.get("ok"):
        raise RuntimeError(f"index failed: {resp.get('error', resp)}")
    _log(
        "indexed:",
        f"files={resp.get('files')} chunks={resp.get('chunks')} "
        f"skipped={len(resp.get('skipped', []))} secs={resp.get('secs'):.1f}",
    )


def answer(corpus: Path, query: str) -> tuple[str, list[str], float]:
    """Ask the daemon for (answer, citations, confidence).

    Falls back to a valid refusal tuple on any failure — the output file must
    never be a malformed/partial write.
    """
    start = time.time()
    for attempt in (0, 1):
        try:
            if not _ensure_server(deadline_s=20 if attempt == 0 else 12):
                raise RuntimeError("server did not come up")
            resp = _rpc(
                {"op": "query", "query": query, "corpus": str(corpus)},
                timeout=QUERY_RPC_TIMEOUT,
            )
            if resp.get("ok"):
                return (
                    str(resp.get("answer", "")),
                    [str(c) for c in resp.get("citations", [])],
                    float(resp.get("confidence", 0.0)),
                )
            raise RuntimeError(f"query failed: {resp.get('error', resp)}")
        except Exception as exc:  # noqa: BLE001 - deliberate catch-all
            _log(f"query attempt {attempt + 1} failed: {exc!r}")
            if time.time() - start > QUERY_OVERALL_DEADLINE:
                break
            time.sleep(0.4)
    _log("returning refusal fallback")
    return "", [], 0.0


# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, help="build the index over this corpus, then exit")
    ap.add_argument("--corpus", type=Path, help="corpus root for a query")
    ap.add_argument("--query-id", help="output stem the harness assigns, e.g. query_01")
    ap.add_argument("--query", help="the question to answer")
    args = ap.parse_args()

    if args.index is not None:
        index(args.index)
        return 0

    if args.corpus is None or args.query is None or not args.query_id:
        ap.error("a query needs --corpus, --query-id and --query")

    text, citations, confidence = answer(args.corpus, args.query)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / (args.query_id + "_output.json")
    # Written whole rather than streamed: a partially-written file that the
    # harness reads mid-flush parses as invalid JSON and scores the query zero.
    out.write_text(
        json.dumps(
            {"answer": text, "citations": list(citations), "confidence": confidence},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _log(f"wrote {out}: answer={text!r} citations={citations}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
