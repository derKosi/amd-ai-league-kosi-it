#!/usr/bin/env python3
"""
Mini-Challenge 2 — Einstiegspunkt nach Contract:

    python3 /app/app.py --input-image /app/input/image_01.png

Schreibt die Antwort als JSON nach /app/output/<name>_output.json:
    {"text": "7ABC123", "confidence": 0.94}

Dieses Skript ist ein DÜNNER CLIENT: Es schickt den Bildpfad an den langlebigen
Server-Prozess (Unix-Socket, hält das Modell im Speicher) und schreibt dessen
Antwort weg. Wenn kein Server erreichbar ist (lokale Entwicklung), fällt es auf
In-Process-Verarbeitung über backend.py zurück.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys

SOCKET_PATH = os.environ.get("OCR_SOCKET", "/tmp/ocr.sock")
OUT_DIR = os.environ.get("OCR_OUTDIR", "/app/output")
SOCKET_TIMEOUT = float(os.environ.get("OCR_TIMEOUT", "25"))  # Budget pro Bild: 30s


def ask_server(image_path: str) -> dict | None:
    """Fragt den Server-Prozess. Return None, wenn kein Server erreichbar ist."""
    if not os.path.exists(SOCKET_PATH):
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(SOCKET_TIMEOUT)
            s.connect(SOCKET_PATH)
            s.sendall((json.dumps({"path": image_path}) + "\n").encode("utf-8"))
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
            return json.loads(buf.decode("utf-8"))
    except Exception as exc:  # pragma: no cover - Fallback-Pfad
        print(f"[app] Server nicht erreichbar ({exc}); nutze In-Process-Fallback.", file=sys.stderr)
        return None


def run_inprocess(image_path: str) -> dict:
    """Fallback für lokale Entwicklung (KEIN Server läuft)."""
    from backend import load_backend

    engine = load_backend()
    return engine.recognize(image_path)


def write_output(image_path: str, result: dict, out_dir: str = OUT_DIR) -> str:
    stem = os.path.splitext(os.path.basename(image_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{stem}_output.json")
    payload = {"text": result.get("text", "") or ""}
    if result.get("confidence") is not None:
        payload["confidence"] = float(result["confidence"])
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-image", required=True, help="Pfad zum Bild (PNG/JPEG/TIFF)")
    args = parser.parse_args()

    image_path = args.input_image
    if not os.path.exists(image_path):
        # Fehlende Datei darf den Lauf nicht abstürzen lassen — leere Antwort schreiben.
        print(f"[app] WARNUNG: Datei nicht gefunden: {image_path}", file=sys.stderr)
        out = write_output(image_path, {"text": "", "confidence": 0.0})
        print(json.dumps({"ok": False, "reason": "missing-input", "output": out}))
        return 0

    try:
        result = ask_server(image_path)
        if result is None:
            result = run_inprocess(image_path)
        out = write_output(image_path, result)
        print(json.dumps({"ok": True, "output": out}))
        return 0
    except Exception as exc:
        # Fehler isolieren: leere Antwort + stderr-Log, Prozess endet sauber.
        print(f"[app] FEHLER bei {image_path}: {exc}", file=sys.stderr)
        out = write_output(image_path, {"text": "", "confidence": 0.0})
        print(json.dumps({"ok": False, "reason": str(exc), "output": out}))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
