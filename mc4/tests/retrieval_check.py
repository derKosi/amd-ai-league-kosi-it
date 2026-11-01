#!/usr/bin/env python3
"""Prüft ohne Modell: enthalten die geholten Seiten den erwarteten Wert?"""
import importlib.util
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("MC4_FAKE_MODELS", "1")
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("srv", HERE.parent / "mc4-agent" / "server.py")
srv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(srv)

sys.path.insert(0, str(HERE))
from selftest import TASKS  # noqa: E402


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def main():
    total = hit = 0
    for q, want in TASKS:
        if not want:
            continue
        total += 1
        try:
            pages = srv.gather(q)
        except Exception as exc:
            print(f"[ERR ] {q[:55]:55s} {exc!r}"[:120])
            continue
        where = [p["url"] for p in pages if norm(want) in norm(p["text"])]
        ok = bool(where)
        hit += ok
        print(f"[{'HIT ' if ok else 'MISS'}] {q[:55]:55s} pages={len(pages)}"
              + (f" | {where[0][:52]}" if where else ""))
    print(f"\nRETRIEVAL {hit}/{total}")


if __name__ == "__main__":
    main()
