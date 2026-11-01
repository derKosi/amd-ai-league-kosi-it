#!/usr/bin/env python3
"""MC5-Benchmark: 5 synthetische Bug-Repos, echte Modell-Fixes, pytest-Verifikation.

Aufruf im Pod:  python3 tests/bench.py
Erzeugt /tmp/mc5_bench/<id> je Repo, ruft app.py, prüft Patch + Tests.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent / "mc5-agent"
BASE = Path("/tmp/mc5_bench")
OUT = Path(os.environ.get("MC5_OUTPUT_DIR", "/tmp/mc5_bench_out"))

TASKS = [
    ("bug01", "add(2, 3) returns -1 instead of 5. The addition in calc.py is broken; tests fail.",
     "calc.py", 'def add(a, b):\n    """Return the sum."""\n    return a - b\n', 'a + b',
     "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"),
    ("bug02", "sum_to(5) returns 10 instead of 15 — the loop in series.py misses the last number.",
     "series.py", 'def sum_to(n):\n    total = 0\n    for i in range(1, n):\n        total += i\n    return total\n', 'range(1, n + 1)',
     "from series import sum_to\n\ndef test_sum():\n    assert sum_to(5) == 15\n"),
    ("bug03", "average([]) raises ZeroDivisionError; it should return 0.0 for an empty list.",
     "stats.py", 'def average(values):\n    return sum(values) / len(values)\n', 'if not values:\n        return 0.0\n    return sum(values) / len(values)',
     "from stats import average\n\ndef test_empty():\n    assert average([]) == 0.0\n\ndef test_normal():\n    assert average([2, 4]) == 3.0\n"),
    ("bug04", "get_user() returns None for a missing key; callers need a dict with 'name': 'unknown'.",
     "users.py", 'def get_user(store, key):\n    return store.get(key, None)\n', "return store.get(key, {'name': 'unknown'})",
     "from users import get_user\n\ndef test_missing():\n    assert get_user({}, 'x') == {'name': 'unknown'}\n"),
    ("bug05", "slugify('Hello World') returns 'hello-world-' with a trailing dash; it should have none.",
     "slug.py", 'def slugify(text):\n    out = text.lower().replace(" ", "-")\n    return out + "-"\n', 'return out',
     "from slug import slugify\n\ndef test_slug():\n    assert slugify('Hello World') == 'hello-world'\n"),
]


def build(i, module, buggy, test_src):
    d = BASE / f"bug{i:02d}"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / module).write_text(buggy)
    (d / f"test_{module}").write_text(test_src)
    (d / "pytest.ini").write_text("[pytest]\n")
    return d


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["MC5_OUTPUT_DIR"] = str(OUT)
    ok = applied = 0
    total = len(TASKS)
    for i, (tid, task, module, buggy, _want, test_src) in enumerate(TASKS, 1):
        repo = build(i, module, buggy, test_src)
        r = subprocess.run([sys.executable, str(AGENT / "app.py"), "--repo", str(repo),
                            "--task", task, "--output-id", tid],
                           capture_output=True, text=True, env=env, timeout=600)
        f = OUT / f"{tid}_output.json"
        res = json.loads(f.read_text()) if f.exists() else {}
        patch = res.get("patch") or ""
        tests = res.get("tests")
        has_patch = bool(patch.strip())
        applied += has_patch
        good = tests == "passed"
        ok += good
        print(f"{tid} [{'PASS' if good else ('APPLIED' if has_patch else 'NOPATCH')}] "
              f"lines={len(patch.splitlines()):3d} tests={tests} files={res.get('files')}")
        if not good and r.returncode != 0:
            print("   rc=", r.returncode, (r.stderr or "")[-140:])
    print(f"\nFIXED {ok}/{total} | Patch erzeugt {applied}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
