#!/usr/bin/env python3
"""MC5-Selbsttest: Mini-Repo mit Bug, Patch anwenden, pytest verifizieren."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent / "mc5-agent"
WORK = Path("/tmp/mc5_demo")
OUT = Path("/tmp/mc5_out")
IDX = Path("/tmp/mc5_idx")

BUGGY = '''def add(a, b):
    """Return the sum of a and b."""
    return a - b          # BUG: should be a + b


def mul(a, b):
    return a * b
'''

TEST = '''from calc import add, mul


def test_add():
    assert add(2, 3) == 5


def test_mul():
    assert mul(2, 3) == 6
'''

GOOD_DIFF = '''--- a/calc.py
+++ b/calc.py
@@ -1,5 +1,5 @@
 def add(a, b):
     """Return the sum of a and b."""
-    return a - b          # BUG: should be a + b
+    return a + b
 
 
 def mul(a, b):
'''


def make_repo():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    (WORK / "calc.py").write_text(BUGGY)
    (WORK / "test_calc.py").write_text(TEST)
    (WORK / "pytest.ini").write_text("[pytest]\n")


def main() -> int:
    make_repo()
    for d in (OUT, IDX):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)

    task = "add(2, 3) returns -1 instead of 5 — the addition in calc.py looks wrong; tests fail."
    env = dict(os.environ)
    env.update({
        "MC5_FAKE_MODELS": "1",
        "MC5_INDEX_DIR": str(IDX),
        "MC5_OUTPUT_DIR": str(OUT),
        "MC5_FAKE_EDITS": json.dumps({"edits": [
            {"file": "calc.py",
             "find": "    return a - b          # BUG: should be a + b",
             "replace": "    return a + b"}]}),
    })
    log = open("/tmp/mc5_server.log", "w")
    srv = subprocess.Popen([sys.executable, str(AGENT / "server.py")], env=env,
                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(30):
        time.sleep(0.4)
        if "listening on" in Path("/tmp/mc5_server.log").read_text():
            break

    r = subprocess.run([sys.executable, str(AGENT / "app.py"), "--repo", str(WORK),
                        "--task", task, "--output-id", "t01"],
                       capture_output=True, text=True, env=env, timeout=300)
    out_file = OUT / "t01_output.json"
    res = json.loads(out_file.read_text()) if out_file.exists() else {}
    srv.terminate()

    print("client rc:", r.returncode)
    print("patch lines:", len((res.get("patch") or "").splitlines()))
    print("files:", res.get("files"))
    print("tests:", res.get("tests"))
    print("server log tail:", Path("/tmp/mc5_server.log").read_text()[-300:].replace("\n", " "))

    ok = res.get("tests") == "passed" and bool(res.get("patch"))
    # Gegenprobe: Bug-Repo muss ohne Patch fehlschlagen
    chk = subprocess.run(["python3", "-m", "pytest", "-q"], cwd=str(WORK),
                         capture_output=True, text=True)
    print("unfixed repo pytest rc:", chk.returncode, "(erwartet != 0)")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
