#!/usr/bin/env python3
"""MC4-Selbsttest: 10 Aufgaben mit erwarteten Werten, Score-Ausgabe.

Nutzung:
    python3 selftest.py                 # schreibt Outputs über app.py, vergleicht
    python3 selftest.py --dry           # nur Contract/Plumbing (ohne Modell)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE.parent / "mc4-agent" / "app.py"
OUT = Path(os.environ.get("MC4_OUTPUT_DIR", "/tmp/mc4_selftest_out"))

TASKS = [
    ("Who is the CEO of AMD?", "Lisa Su"),
    ("In which year was the Eiffel Tower completed?", "1889"),
    ("What is the height of the Burj Khalifa in metres?", "828"),
    ("What is the newest stable version of the Python package requests?", None),
    ("What is the capital of Australia?", "Canberra"),
    ("Which company develops the Ryzen CPU line?", "AMD"),
    ("What is the boiling point of water at sea level in Celsius?", "100"),
    ("Who wrote the play Romeo and Juliet?", "Shakespeare"),
    ("What is the largest planet in the solar system?", "Jupiter"),
    ("In which country is the city of Kyoto?", "Japan"),
]


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def main() -> int:
    dry = "--dry" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["MC4_OUTPUT_DIR"] = str(OUT)
    ok = 0
    for i, (q, want) in enumerate(TASKS, 1):
        qid = f"t{i:02d}"
        r = subprocess.run([sys.executable, str(APP), "--query-id", qid, "--query", q],
                           capture_output=True, text=True, env=env, timeout=180)
        f = OUT / f"{qid}_output.json"
        got = json.loads(f.read_text()) if f.exists() else {}
        ans = got.get("answer", "")
        cites = got.get("citations", [])
        good = bool(want) and norm(want) in norm(ans)
        ok += good
        flag = "PASS" if good else ("n/a " if want is None else "MISS")
        print(f"{qid} [{flag}] {q[:58]:58s} -> got={ans[:34]!r} want={want!r} cites={len(cites)}")
        if r.returncode != 0 and not dry:
            print("   rc=", r.returncode, (r.stderr or "")[-160:])
    print(f"SCORE {ok}/{sum(1 for _, w in TASKS if w)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
