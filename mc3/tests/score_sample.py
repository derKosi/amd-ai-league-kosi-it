#!/usr/bin/env python3
"""Score the MC3 sample run: compare output JSONs against sample-questions.json.

Usage: score_sample.py <output_dir> <sample-questions.json>
"""
import json
import re
import sys
from pathlib import Path


def norm(s: str) -> str:
    """Same normalization as the challenge: uppercase, strip spaces and - . · _"""
    return re.sub(r"[\s\-.·_]", "", str(s).upper())


def main() -> int:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/app/output")
    sq_path = Path(sys.argv[2] if len(sys.argv) > 2 else "sample-questions.json")
    data = json.loads(sq_path.read_text(encoding="utf-8"))
    points = 0
    max_points = 0
    for q in data["queries"]:
        max_points += 20
        qid = "query_%02d" % q["n"]
        f = out_dir / (qid + "_output.json")
        if not f.exists():
            print(f"{qid} [FAIL] no output file")
            continue
        got = json.loads(f.read_text(encoding="utf-8"))
        ans = got.get("answer", "")
        cit = sorted(got.get("citations", []))
        exp_a = q.get("expected_answer", "")
        exp_c = sorted(q.get("expected_citations", []))
        aliases = q.get("answer_aliases", []) or []
        if norm(exp_a) == "":
            ok_a = norm(ans) == ""
        else:
            ok_a = any(norm(ans) == norm(c) for c in [exp_a] + aliases)
        ok_c = cit == exp_c
        mark = "PASS" if (ok_a and ok_c) else "FAIL"
        if ok_a and ok_c:
            points += 20
        print(f"{qid} [{mark}] ans got={ans!r} exp={exp_a!r} | cites got={cit} exp={exp_c}")
    print(f"SCORE: {points}/{max_points}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
