#!/usr/bin/env python3
"""
Langlebiger Server-Prozess für Mini-Challenge 2.

Startet per Docker-CMD, lädt das Modell EINMAL und beantwortet Bild-Anfragen
über einen Unix-Socket. Damit bleibt der Per-Bild-Prozess (app.py) schnell und
das 30-Sekunden-Budget pro Bild wird nicht durch Modell-Loads gesprengt.

Protokoll (eine Zeile JSON je Richtung):
    -> {"path": "/app/input/image_01.png"}
    <- {"text": "...", "confidence": 0.94}
"""
from __future__ import annotations

import json
import os
import signal
import socket
import sys

from backend import load_backend

SOCKET_PATH = os.environ.get("OCR_SOCKET", "/tmp/ocr.sock")


def serve_forever() -> None:
    engine = load_backend()
    print(f"[server] Backend geladen: {engine.name}", flush=True)

    try:
        os.unlink(SOCKET_PATH)
    except FileNotFoundError:
        pass

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCKET_PATH)
    srv.listen(16)
    print(f"[server] bereit auf {SOCKET_PATH}", flush=True)

    running = True

    def _stop(signum, frame):  # noqa: ARG001
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    while running:
        try:
            conn, _ = srv.accept()
        except OSError:
            break
        with conn:
            try:
                buf = b""
                while not buf.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                req = json.loads(buf.decode("utf-8"))
                path = req.get("path", "")
                result = engine.recognize(path)
                conn.sendall((json.dumps(result, ensure_ascii=False) + "\n").encode("utf-8"))
            except Exception as exc:
                err = {"text": "", "confidence": 0.0, "error": str(exc)}
                try:
                    conn.sendall((json.dumps(err) + "\n").encode("utf-8"))
                except OSError:
                    pass
                print(f"[server] Fehler: {exc}", file=sys.stderr, flush=True)

    try:
        os.unlink(SOCKET_PATH)
    except FileNotFoundError:
        pass
    print("[server] beendet", flush=True)


if __name__ == "__main__":
    serve_forever()
