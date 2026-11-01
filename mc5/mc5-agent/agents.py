"""Vier Agenten: Scanner → Analyst → Fixer → Verifier."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import shutil
import subprocess
import tempfile
from pathlib import Path

SKIP_DIRS = {".git", "node_modules", "vendor", "__pycache__", ".venv", "venv",
             "dist", "build", ".mypy_cache", ".pytest_cache"}
TEXT_EXT = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".c", ".h",
            ".cpp", ".rb", ".php", ".sh", ".md", ".txt", ".json", ".yml", ".yaml", ".toml"}
MAX_FILE_BYTES = 400_000


def _lang(p: Path) -> str:
    return {".py": "python", ".js": "javascript", ".ts": "typescript", ".tsx": "typescript",
            ".go": "go", ".rs": "rust", ".java": "java", ".c": "c", ".cpp": "cpp",
            ".rb": "ruby", ".php": "php"}.get(p.suffix.lower(), "other")


# ------------------------------------------------------------------ Scanner
def scan_repo(root: str) -> list[dict]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            try:
                if p.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            if p.suffix.lower() not in TEXT_EXT:
                continue
            out.append({"path": str(p.relative_to(root)), "lang": _lang(p),
                        "size": p.stat().st_size})
    return out


# ------------------------------------------------------------------ Analyst
_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
STOP = {"the", "and", "for", "with", "that", "this", "from", "when", "should",
        "would", "could", "does", "not", "but", "are", "was", "were", "have", "has"}


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _ID.findall(text or "")} - STOP


def pick_candidates(root: str, files: list[dict], task: str, k: int = 8) -> list[dict]:
    """Dateien nach Token-Überlappung mit der Aufgabe scoren (Identifier zählen doppelt)."""
    want = _tokens(task)
    if not want:
        return files[:k]
    scored = []
    for f in files:
        try:
            txt = (Path(root) / f["path"]).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        have = _tokens(txt[:20000])
        inter = want & have
        score = len(inter) + sum(2 for t in inter if any(c.isdigit() or "_" in t for c in t))
        score += sum(1 for t in inter if t in f["path"].lower())
        base = f["path"].lower().split("/")[-1]
        if any(t in base for t in want):
            score += 3                      # Dateiname passt zur Aufgabe
        if base.startswith("test_") or base.endswith("_test.py") or "/tests/" in f["path"]:
            score -= 2                      # Tests sind selten die Fehlerquelle
        if score > 0:
            scored.append((score, f, txt))
    scored.sort(key=lambda x: -x[0])
    return [{"path": f["path"], "score": s, "text": txt} for s, f, txt in scored[:k]]


# ------------------------------------------------------------------ Fixer
FIX_SYSTEM = (
    "You are a senior engineer fixing a bug in a repository. You get the task and the most "
    "relevant files. Reply with EXACTLY one unified diff in a single ```diff block and nothing else. "
    "Rules: minimal change; keep existing style; no new dependencies; no tests deletion. "
    "Paths in the diff are relative to the repository root (a/<path>, b/<path>). "
    "If you cannot fix it with confidence, reply with ```diff\\n``` (empty)."
)


def build_edit_prompt(task: str, candidates: list[dict], feedback: str = "") -> str:
    blocks = []
    for c in candidates:
        blocks.append(f"### file: {c['path']}\n```\n{c['text'][:4500]}\n```")
    fb = f"\n\nPrevious attempt failed:\n{feedback[:1000]}\n" if feedback else ""
    return (f"{FIX_SYSTEM}\n\nTask:\n{task}\n{fb}\nFiles:\n" + "\n\n".join(blocks) +
            "\n\nJSON:")


def parse_edits(raw: str) -> list[dict]:
    m = re.search(r"\{[\s\S]*\}", raw or "")
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except Exception:
        return []
    edits = data.get("edits") if isinstance(data, dict) else None
    if not isinstance(edits, list):
        return []
    out = []
    for e in edits:
        if not isinstance(e, dict):
            continue
        f, find, rep = e.get("file"), e.get("find"), e.get("replace")
        if isinstance(f, str) and isinstance(find, str) and isinstance(rep, str) and find:
            out.append({"file": f.strip().lstrip("./"), "find": find, "replace": rep})
    return out



def _locate_block(txt: str, find: str, max_trim: int = 4) -> tuple[int, int] | None:
    """Zeilenweise toleranter Treffer.

    Probiert zuerst den ganzen Block, danach mit schrittweise entfernten Randzeilen
    (das Modell erfindet beim Diff gern zusätzliche Kontextzeilen).
    """
    t_lines = txt.splitlines()
    f_lines = find.splitlines()
    if not f_lines:
        return None
    norm = lambda ls: [x.rstrip() for x in ls]
    t_n = norm(t_lines)

    for lead in range(0, min(max_trim, len(f_lines) - 1) + 1):
        for trail in range(0, min(max_trim, len(f_lines) - lead - 1) + 1):
            win = f_lines[lead:len(f_lines) - trail if trail else len(f_lines)]
            if not win:
                continue
            w_n = norm(win)
            hits = [i for i in range(len(t_n) - len(w_n) + 1)
                    if t_n[i:i + len(w_n)] == w_n]
            if len(hits) == 1:
                return (hits[0], hits[0] + len(w_n))
    return None


def replace_block(txt: str, find: str, replace: str) -> tuple[str | None, str]:
    """Ersetzt find durch replace: exakt, dann toleranter Zeilenblock."""
    if find in txt:
        if txt.count(find) > 1:
            return None, "ambiguous"
        return txt.replace(find, replace, 1), "exact"

    loc = _locate_block(txt, find)
    if loc:
        lines = txt.splitlines(True)
        a, b = loc
        new_lines = replace.splitlines(True)
        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines[-1] = new_lines[-1] + "\n"
        return "".join(lines[:a] + new_lines + lines[b:]), "fuzzy"

    # Letzter Ausweg: sehr kleine Dateien komplett ersetzen, wenn die erste
    # Codezeile übereinstimmt (Mini-Funktionen, bei denen Kontext fehlt).
    t_lines = txt.splitlines()
    r_lines = replace.splitlines()
    if len(t_lines) <= 20 and r_lines:
        first_code = next((ln for ln in find.splitlines() if ln.strip()), "")
        if first_code.strip() and any(ln.strip() == first_code.strip() for ln in t_lines):
            body = "\n".join(r_lines).rstrip() + "\n"
            return body, "whole-file"
    return None, "not found"


def repair(src_root: str, edits: list[dict]) -> tuple[bool, str, list[str], str, str]:
    """Edits anwenden, Tests laufen lassen, kanonischen Diff erzeugen.

    -> (ok, diff, changed_files, test_status, log)
    """
    import difflib

    work = tempfile.mkdtemp(prefix="mc5-work-")
    dst = Path(work) / "repo"
    shutil.copytree(src_root, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*SKIP_DIRS))
    changed: list[str] = []
    originals: dict[str, str] = {}
    try:
        for e in edits:
            f = dst / e["file"]
            if not f.exists():
                return False, "", [], "failed", f"file not found: {e['file']}"
            txt = f.read_text(encoding="utf-8", errors="replace")
            new_txt, how = replace_block(txt, e["find"], e["replace"])
            if new_txt is None:
                return False, "", [], "failed", f"{how} in {e['file']}"
            originals.setdefault(e["file"], txt)
            f.write_text(new_txt, encoding="utf-8")
            if e["file"] not in changed:
                changed.append(e["file"])

        ok, status, log = _test_copy(str(dst))
        chunks = []
        for rel in sorted(changed):
            new = (dst / rel).read_text(encoding="utf-8", errors="replace")
            old = originals.get(rel, "")
            chunks.append("".join(difflib.unified_diff(
                old.splitlines(True), new.splitlines(True),
                fromfile=f"a/{rel}", tofile=f"b/{rel}")))
        return ok, "".join(chunks), changed, status, log
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _test_copy(root: str) -> tuple[bool, str, str]:
    """Tests/Build in einer bereits geänderten Kopie ausführen."""
    dst = Path(root)
    has_tests = ((dst / "pytest.ini").exists() or (dst / "tests").is_dir()
                 or (dst / "test").is_dir()
                 or any(p.name.startswith("test_") for p in dst.glob("*.py")))
    if has_tests and importlib.util.find_spec("pytest") is not None:
        rc, out = _run([sys.executable, "-m", "pytest", "-q"], str(dst), 300)
        return rc == 0, ("passed" if rc == 0 else "failed"), out[-1200:]
    if (dst / "package.json").exists():
        rc, out = _run(["npm", "test", "--silent"], str(dst), 300)
        return rc == 0, ("passed" if rc == 0 else "failed"), out[-1000:]
    rc, out = _run([sys.executable, "-m", "compileall", "-q", "."], str(dst))
    return rc == 0, ("syntax-ok" if rc == 0 else "failed"), out[-600:]


def build_fix_prompt(task: str, candidates: list[dict], feedback: str = "") -> str:
    blocks = []
    for c in candidates:
        body = c["text"][:4500]
        blocks.append(f"### file: {c['path']}\n```\n{body}\n```")
    fb = f"\n\nPrevious attempt failed:\n{feedback[:1200]}\n" if feedback else ""
    return (f"{FIX_SYSTEM}\n\nTask:\n{task}\n{fb}\nFiles:\n" + "\n\n".join(blocks) +
            "\n\nUnified diff:")


def extract_diff(raw: str) -> str:
    m = re.search(r"```(?:diff)?\s*\n([\s\S]*?)```", raw or "")
    diff = m.group(1) if m else (raw or "")
    lines = [ln for ln in diff.splitlines() if ln.strip()]
    if not any(ln.startswith(("---", "+++", "@@", "diff ")) for ln in lines):
        return ""
    return "\n".join(diff.splitlines()) + "\n"


# ------------------------------------------------------------------ Verifier
def _run(cmd: list[str], cwd: str, timeout: int = 180) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except Exception as exc:
        return 1, repr(exc)


def apply_and_test(src_root: str, patch: str) -> tuple[bool, str, str]:
    """Patch in einer Kopie anwenden und Tests laufen lassen. -> (ok, status, log)"""
    if not patch.strip():
        return False, "none", "empty patch"
    work = tempfile.mkdtemp(prefix="mc5-verify-")
    try:
        dst = Path(work) / "repo"
        shutil.copytree(src_root, dst, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(*SKIP_DIRS))
        patch_file = Path(work) / "change.diff"
        patch_file.write_text(patch, encoding="utf-8")
        rc, out = _run(["patch", "-p1", "--batch", "--forward", "-i", str(patch_file)], str(dst))
        if rc != 0:
            rc2, out2 = _run(["git", "apply", "--unsafe-paths", str(patch_file)], str(dst))
            if rc2 != 0:
                return False, "failed", f"apply failed:\n{out[-600:]}\n{out2[-400:]}"
        has_tests = ((dst / "pytest.ini").exists() or (dst / "tests").is_dir()
                     or (dst / "test").is_dir()
                     or any(p.name.startswith("test_") for p in dst.glob("*.py")))
        if has_tests and importlib.util.find_spec("pytest") is not None:
            rc, out = _run([sys.executable, "-m", "pytest", "-q"], str(dst), 300)
            return rc == 0, ("passed" if rc == 0 else "failed"), out[-1500:]
        if (dst / "package.json").exists():
            rc, out = _run(["npm", "test", "--silent"], str(dst), 300)
            return rc == 0, ("passed" if rc == 0 else "failed"), out[-1200:]
        rc, out = _run([sys.executable, "-m", "compileall", "-q", "."], str(dst))
        return rc == 0, ("syntax-ok" if rc == 0 else "failed"), out[-800:]
    finally:
        shutil.rmtree(work, ignore_errors=True)

def diff_to_edits(diff_text: str, root: str) -> list[dict]:
    """Unified Diff -> Edit-Liste. Hunk-Header werden ignoriert (LLMs zählen falsch),
    stattdessen werden die Kontextzeilen im Original gesucht."""
    edits = []
    cur = None
    old_lines: list[str] = []
    new_lines: list[str] = []

    def flush():
        nonlocal old_lines, new_lines
        if cur and old_lines and (old_lines != new_lines):
            edits.append({"file": cur, "find": "\n".join(old_lines),
                          "replace": "\n".join(new_lines)})
        old_lines, new_lines = [], []

    for raw in (diff_text or "").splitlines():
        if raw.startswith("+++ "):
            flush()
            path = raw[4:].strip()
            if path.startswith("b/"):
                path = path[2:]
            cur = path.split("\t")[0].strip() or None
            continue
        if raw.startswith("--- ") or raw.startswith("diff --git") or raw.startswith("@@"):
            flush()
            continue
        if not cur:
            continue
        if raw.startswith("+"):
            new_lines.append(raw[1:])
        elif raw.startswith("-"):
            old_lines.append(raw[1:])
        elif raw.startswith(" "):
            old_lines.append(raw[1:])
            new_lines.append(raw[1:])
        elif raw.strip() == "":
            # Leerzeile im Hunk: als Kontext behandeln (kommt in Diffs als " " oder leer vor)
            old_lines.append("")
            new_lines.append("")
    flush()

    # Einzel-Einrückung je Datei trimmen, damit der Treffer wahrscheinlich ist
    for e in edits:
        if not e["find"].strip():
            continue
        f = Path(root) / e["file"]
        if not f.exists():
            continue
        txt = f.read_text(encoding="utf-8", errors="replace")
        if e["find"] in txt:
            continue
    return [e for e in edits if e["find"].strip()]
