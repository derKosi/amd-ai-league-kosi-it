#!/usr/bin/env python3
"""MC2: Score output JSONs against the expected transcriptions (expected.json next to this file)."""
import json
import re
import sys
from pathlib import Path


def norm(s: str) -> str:
    s = str(s).upper()
    return re.sub(r"[\s\-.\u00b7_·]", "", s)


def main() -> int:
    base = Path(__file__).resolve().parent
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else (base / ".." / "out")
    exp = json.loads((base / "expected.json").read_text(encoding="utf-8"))
    ok = 0
    for name, want in exp.items():
        stem = name.rsplit(".", 1)[0]
        f = out_dir / (stem + "_output.json")
        got = None
        if f.exists():
            try:
                got = json.loads(f.read_text(encoding="utf-8")).get("text", "")
            except Exception as e:  # noqa: BLE001
                got = f"<bad json: {e}>"
        good = got is not None and norm(got) == norm(want)
        ok += good
        print(("PASS" if good else "FAIL"), name, "| got:", repr(got), "| want:", repr(want))
    print(f"SCORE {ok}/{len(exp)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
