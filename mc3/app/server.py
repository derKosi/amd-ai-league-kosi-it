#!/usr/bin/env python3
"""MC3 RAG daemon.

Long-running process inside the submission container: loads the embedding
model and the VLM ONCE, builds and holds the corpus index, and answers queries
from app.py (thin client) over a unix socket. This is what the contract's
"new process per question" trap is solved with.

Protocol — newline-delimited JSON over $MC3_INDEX_DIR/server.sock:
    {"op": "ping"}                            -> {"ok": true}
    {"op": "index", "corpus": "/app/corpus"}  -> {"ok": true, "files": .., "chunks": .., ...}
    {"op": "query", "query": "..."}           -> {"ok": true, "answer": .., "citations": [..], "confidence": ..}
    {"op": "status"}                          -> config/runtime info

Dev switches (never set in the graded image):
    MC3_FAKE_MODELS=1   -> no torch/transformers imports, deterministic stub
                           "models" for plumbing tests on a CPU-only box.
    MC3_DEVICE=cpu      -> place models on CPU (dev only; graded runs need GPU).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import sys
import time
import traceback
from pathlib import Path

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

INDEX_DIR = Path(os.environ.get("MC3_INDEX_DIR", "/app/index"))
MODELS_DIR = Path(os.environ.get("MC3_MODELS_DIR", "/models"))
EMBED_MODEL = os.environ.get("MC3_EMBED_MODEL", "BAAI/bge-base-en-v1.5")
VLM_MODEL = os.environ.get("MC3_VLM_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
DEVICE = os.environ.get("MC3_DEVICE", "cuda")
FAKE = os.environ.get("MC3_FAKE_MODELS") == "1"

SOCK_PATH = INDEX_DIR / "server.sock"
RECORDS_PATH = INDEX_DIR / "records.jsonl"
EMBEDS_NPY = INDEX_DIR / "embeddings.npy"
EMBEDS_JSON = INDEX_DIR / "embeddings.json"
META_PATH = INDEX_DIR / "meta.json"

MAX_FILE_BYTES = 25 * 1024 * 1024       # skip absurdly large files
MAX_CTX_CHARS = 14000                    # keep prompts small & fast
EMBED_BATCH = 32

TEXT_EXTS = {
    ".txt", ".log", ".py", ".md", ".json", ".yaml", ".yml", ".ini", ".cfg",
    ".sh", ".csv", ".tsv",
}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
PDF_EXTS = {".pdf"}
DOCX_EXTS = {".docx"}
XLSX_EXTS = {".xlsx", ".xlsm"}

IMAGE_EXTRACT_PROMPT = (
    "Extract ALL readable text and values from this image exactly as printed: "
    "labels, pin names, part numbers, revisions, codes, numbers, table cells. "
    "One item per line. Do not translate or reformat. If it is a diagram or "
    "table, enumerate each label together with its value."
)

QA_SYSTEM_PROMPT = (
    "You are the answer layer of a retrieval system. You receive one question "
    "and context blocks from a document corpus. Reply with exactly ONE JSON "
    "object and nothing else:\n"
    '{"answer": "<value only>", "files": ["<context file paths>"], "confidence": 0.0}\n'
    "Rules for \"answer\": the value only — a number, part number, version, "
    "quarter or code. No sentence, no restatement. Keep qualifiers that are "
    "part of the value: 'Q3 FY27' not 'Q3'; 'REV-C2' not 'C2'. If the answer "
    "is not in the context, use an empty string — never guess and never use "
    "outside knowledge.\n"
    "Rules for \"files\": the MINIMAL set of context files that are strictly "
    "necessary — cite a file only if removing it would make the answer "
    "impossible; relevance is not enough. If one file alone contains the "
    "answer, cite ONLY that file. Cite a second file only when you actually "
    "needed a value from it (a ticket number, error code or part number) to "
    "locate the answer in the other file. A file that merely discusses the "
    "topic, or mentions the same value in passing, is NOT a source. Extra "
    "citations turn a correct answer into zero points.\n"
    "Patterns:\n"
    "- The question names a ticket; the database row maps ticket → version; "
    "release notes list versions but no tickets. Files: [the database file].\n"
    "- A log line says the incident was logged against a ticket id; the "
    "database maps that ticket → version. Files: [the log file, the database file].\n"
    "- The question asks for a value that one file contains directly and another "
    "file only shares a related ticket id with. Files: [the file containing the value] only.\n"
    "- The question asks what is printed on a label, diagram or image; the value "
    "came from that image. Files: [the image file] only."
)


QA_RETRY_PROMPT = (
    "Second pass — extract the value if it is present. You receive a question "
    "and the best-matching excerpts of a document corpus. Look specifically for "
    "codes, numbers, part numbers, versions and other short values that answer "
    "the question, and copy the value EXACTLY as printed. Reply with exactly "
    'ONE JSON object: {"answer": "<value only>", "files": ["<context file '
    'paths>"], "confidence": 0.0}. If the value is not present in the excerpts, '
    "use an empty string — never guess and never use outside knowledge."
)


def log(*a) -> None:
    print(time.strftime("[server %H:%M:%S]"), *a, file=sys.stderr, flush=True)


def _from_pretrained(cls, src: str, dtype, is_local: bool):
    """Version-agnostic from_pretrained: transformers >=5 takes `dtype=`,
    older versions take `torch_dtype=`."""
    kw = dict(local_files_only=is_local)
    try:
        return cls.from_pretrained(src, dtype=dtype, **kw)
    except TypeError:
        return cls.from_pretrained(src, torch_dtype=dtype, **kw)


# --------------------------------------------------------------------------
# Models (loaded once)
# --------------------------------------------------------------------------

class FakeEmbedder:
    dim = 64

    def encode(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8", "replace")).digest()
            vec = [b / 255.0 for b in h[: self.dim]]
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            out.append([v / norm for v in vec])
        return out


class FakeVlm:
    def ask(self, prompt: str, image: str | None = None, max_new_tokens: int = 160) -> str:
        if image:
            return f"(fake image extraction for {image})"
        return '{"answer": "TEST-OK", "files": [], "confidence": 0.3}'


class Embedder:
    def __init__(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        src = _model_src(EMBED_MODEL)
        log("loading embedder:", src)
        is_local = Path(src).is_dir()
        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(src, local_files_only=is_local)
        self._model = _from_pretrained(AutoModel, src, torch.float32, is_local)
        self._model.eval()
        self._model.to(DEVICE)
        self._cls = "bge" in EMBED_MODEL.lower()

    def encode(self, texts: list[str]) -> list[list[float]]:
        torch = self._torch
        vecs: list[list[float]] = []
        with torch.inference_mode():
            for i in range(0, len(texts), EMBED_BATCH):
                batch = texts[i : i + EMBED_BATCH]
                enc = self._tok(
                    batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
                )
                enc = {k: v.to(DEVICE) for k, v in enc.items()}
                out = self._model(**enc)
                hidden = out.last_hidden_state
                if self._cls:
                    pooled = hidden[:, 0]
                else:
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vecs.extend(pooled.float().cpu().tolist())
        return vecs


class Vlm:
    def __init__(self) -> None:
        import torch
        from transformers import AutoProcessor

        model_cls = None
        for name in ("Qwen2_5_VLForConditionalGeneration", "Qwen2VLForConditionalGeneration"):
            try:
                model_cls = getattr(__import__("transformers", fromlist=[name]), name)
                break
            except AttributeError:
                continue
        if model_cls is None:
            raise RuntimeError("no Qwen-VL model class found in installed transformers")

        src = _model_src(VLM_MODEL)
        log("loading VLM:", src)
        is_local = Path(src).is_dir()
        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(src, local_files_only=is_local)
        self._model = _from_pretrained(
            model_cls, src, torch.bfloat16 if DEVICE != "cpu" else torch.float32, is_local
        )
        self._model.eval()
        self._model.to(DEVICE)

    def ask(self, prompt: str, image: str | None = None, max_new_tokens: int = 160) -> str:
        from qwen_vl_utils import process_vision_info

        torch = self._torch
        content: list[dict] = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt"
        ).to(DEVICE)
        with torch.inference_mode():
            out = self._model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        trimmed = [o[len(i) :] for i, o in zip(inputs.input_ids, out)]
        return self._processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


MODELS: dict = {"embedder": None, "vlm": None}


def _model_src(name: str) -> str:
    """Prefer weights shipped in the image (/models/<basename>), fall back to id."""
    cand = MODELS_DIR / name.split("/")[-1]
    if cand.is_dir():
        return str(cand)
    if Path(name).is_dir():
        return name
    return name  # dev: fetch from HF hub


def load_models() -> None:
    if FAKE:
        MODELS["embedder"] = FakeEmbedder()
        MODELS["vlm"] = FakeVlm()
        log("FAKE models active")
        return
    t0 = time.time()
    MODELS["embedder"] = Embedder()
    MODELS["vlm"] = Vlm()
    log(f"models loaded in {time.time() - t0:.1f}s on {DEVICE}")
    # warmup so first query does not pay kernel-init
    try:
        MODELS["embedder"].encode(["warmup"])
        MODELS["vlm"].ask("Reply with the word OK.", max_new_tokens=4)
        log("warmup done")
    except Exception as exc:  # noqa: BLE001
        log("warmup failed (non-fatal):", repr(exc))


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

class Unsupported(Exception):
    """File that we deliberately skip (unknown type, encrypted, unreadable)."""


def _read_text(p: Path) -> str:
    raw = p.read_bytes()
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def parse_pdf(p: Path) -> list[dict]:
    try:
        import pymupdf as fitz  # PyMuPDF ≥ 1.24
    except ImportError:  # pragma: no cover
        import fitz  # type: ignore

    doc = fitz.open(p)
    if getattr(doc, "needs_pass", False):
        raise Unsupported("encrypted pdf")
    pages: list[str] = []
    for page in doc:
        pages.append(page.get_text("text") or "")
    total = sum(len(t) for t in pages)
    if total < 150 and len(doc) > 0:
        # Likely a scanned/image PDF: render a few pages and read them with the VLM.
        tmp = INDEX_DIR / "tmp_pages"
        tmp.mkdir(parents=True, exist_ok=True)
        for i, page in enumerate(doc):
            if i >= 4:
                break
            try:
                pix = page.get_pixmap(dpi=160)
                img = tmp / f"{p.stem[:40]}_{i}.png"
                pix.save(str(img))
                pages[i] = MODELS["vlm"].ask(IMAGE_EXTRACT_PROMPT, image=str(img), max_new_tokens=512)
            except Exception as exc:  # noqa: BLE001
                log(f"scan-fallback page {i} of {p.name} failed: {exc!r}")
    doc.close()
    text = "\n".join(pages).strip()
    if not text:
        raise Unsupported("pdf yielded no text")
    return [{"kind": "pdf", "text": text}]


def parse_docx(p: Path) -> list[dict]:
    from docx import Document

    doc = Document(str(p))
    parts: list[str] = [par.text for par in doc.paragraphs if par.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            line = " | ".join(c for c in cells if c)
            if line:
                parts.append(line)
    text = "\n".join(parts).strip()
    if not text:
        raise Unsupported("docx yielded no text")
    return [{"kind": "docx", "text": text}]


def parse_xlsx(p: Path) -> list[dict]:
    import openpyxl

    wb = openpyxl.load_workbook(str(p), data_only=True, read_only=True)
    parts: list[str] = []
    for ws in wb.worksheets:
        parts.append(f"# sheet: {ws.title}")
        for row in ws.iter_rows(values_only=True):
            vals = [str(v) for v in row if v is not None and str(v).strip()]
            if vals:
                parts.append(" | ".join(vals))
    wb.close()
    text = "\n".join(parts).strip()
    if not text:
        raise Unsupported("xlsx yielded no text")
    return [{"kind": "xlsx", "text": text}]


def parse_image(p: Path) -> list[dict]:
    text = MODELS["vlm"].ask(IMAGE_EXTRACT_PROMPT, image=str(p), max_new_tokens=512)
    if not text.strip():
        raise Unsupported("image yielded no text")
    return [{"kind": "image", "text": text.strip()}]


def parse_file(p: Path, rel: str) -> list[dict]:
    ext = p.suffix.lower()
    if ext in PDF_EXTS:
        chunks = parse_pdf(p)
    elif ext in DOCX_EXTS:
        chunks = parse_docx(p)
    elif ext in XLSX_EXTS:
        chunks = parse_xlsx(p)
    elif ext in IMAGE_EXTS:
        chunks = parse_image(p)
    elif ext in TEXT_EXTS:
        text = _read_text(p).strip()
        if not text:
            raise Unsupported("empty text file")
        chunks = [{"kind": "text", "text": text}]
    else:
        raise Unsupported(f"no parser for {ext or '(no extension)'}")
    # chunk every payload
    out: list[dict] = []
    for ch in chunks:
        for piece in chunk_text(ch["text"]):
            out.append({"kind": ch["kind"], "text": piece})
    return out


def chunk_text(text: str, size: int = 900, overlap: int = 120) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    out: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + size)
        if end < n:
            cut = text.rfind("\n", start + size // 2, end)
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return out


# --------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------

class Index:
    def __init__(self, records: list[dict], vectors: list[list[float]], meta: dict) -> None:
        self.records = records
        self.vectors = vectors  # list of lists (float)
        self.meta = meta
        self._mat = None

    # -- build -------------------------------------------------------------
    @classmethod
    def build(cls, corpus: Path) -> "Index":
        t0 = time.time()
        records: list[dict] = []
        errors: list[dict] = []
        files_ok = 0
        for root, dirs, files in os.walk(corpus):
            dirs.sort()
            for fn in sorted(files):
                p = Path(root) / fn
                rel = p.relative_to(corpus).as_posix()
                try:
                    if p.stat().st_size > MAX_FILE_BYTES:
                        raise Unsupported(f"file too large ({p.stat().st_size} bytes)")
                    pieces = parse_file(p, rel)
                except Unsupported as exc:
                    errors.append({"path": rel, "reason": f"skipped: {exc}"})
                    log(f"file SKIP {rel}: {exc}")
                    continue
                except Exception as exc:  # noqa: BLE001 — one bad file must not kill the walk
                    errors.append({"path": rel, "reason": f"{type(exc).__name__}: {exc}"})
                    log(f"file ERROR {rel}: {type(exc).__name__}: {exc}")
                    continue
                files_ok += 1
                log(f"file OK {rel} ({len(pieces)} chunks)")
                for i, piece in enumerate(pieces):
                    records.append(
                        {"path": rel, "i": i, "kind": piece["kind"], "text": piece["text"]}
                    )
        log(f"walk done: {files_ok} files parsed, {len(records)} chunks, {len(errors)} skipped")
        texts = [r["text"] for r in records]
        vectors: list[list[float]] = []
        if texts:
            eb = MODELS["embedder"].encode(texts)
            vectors = eb
        meta = {
            "corpus": str(corpus),
            "files": files_ok,
            "chunks": len(records),
            "errors": errors,
            "embed_model": EMBED_MODEL,
            "vlm_model": VLM_MODEL,
            "device": DEVICE,
            "secs": time.time() - t0,
        }
        return cls(records, vectors, meta)

    # -- persistence -------------------------------------------------------
    def save(self) -> None:
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        with RECORDS_PATH.open("w", encoding="utf-8") as fh:
            for r in self.records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        try:
            import numpy as np

            np.save(EMBEDS_NPY, np.asarray(self.vectors, dtype="float32"))
        except Exception:  # pragma: no cover — dev fallback without numpy
            EMBEDS_JSON.write_text(json.dumps(self.vectors), encoding="utf-8")
        META_PATH.write_text(json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls) -> "Index":
        if not RECORDS_PATH.exists():
            raise FileNotFoundError("no persisted index")
        records = [
            json.loads(line)
            for line in RECORDS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        vectors: list[list[float]] = []
        try:
            import numpy as np

            if EMBEDS_NPY.exists():
                vectors = np.load(EMBEDS_NPY).astype("float32").tolist()
        except Exception:  # pragma: no cover
            pass
        if not vectors and EMBEDS_JSON.exists():
            vectors = json.loads(EMBEDS_JSON.read_text(encoding="utf-8"))
        meta = (
            json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
        )
        return cls(records, vectors, meta)

    # -- retrieval ---------------------------------------------------------
    def _matrix(self):
        if self._mat is None:
            try:
                import numpy as np

                self._mat = np.asarray(self.vectors, dtype="float32")
            except Exception:  # pragma: no cover
                self._mat = None
        return self._mat

    def retrieve(self, query: str, k_embed: int = 12, k_lex: int = 8, cap: int = 18) -> list[int]:
        if not self.records or not self.vectors or len(self.vectors) != len(self.records):
            return []
        qv = MODELS["embedder"].encode([query])[0]
        ids: list[int] = []

        mat = self._matrix()
        if mat is not None:
            import numpy as np

            sims = mat @ np.asarray(qv, dtype="float32")
            order = np.argsort(-sims)[:k_embed]
            ids.extend(int(i) for i in order)
        else:  # pragma: no cover
            scored = []
            for i, v in enumerate(self.vectors):
                s = sum(a * b for a, b in zip(v, qv))
                scored.append((s, i))
            scored.sort(reverse=True)
            ids.extend(i for _, i in scored[:k_embed])

        # always surface image-extraction chunks: image questions are rare but
        # unanswerable if retrieval never sees the image chunk (its extracted
        # text may embed poorly).
        for i, r in enumerate(self.records):
            if r.get("kind") == "image":
                ids.append(i)

        # lexical pass — catches identifiers (tickets, part numbers) that
        # embeddings miss, which matters for multi-hop questions.
        toks = _query_tokens(query)
        if toks:
            lex = []
            for i, r in enumerate(self.records):
                low = r["text"].lower()
                flat = re.sub(r"[^a-z0-9]", "", low)
                score = 0
                for t in toks:
                    flat_t = re.sub(r"[^a-z0-9]", "", t)
                    if t in low or (flat_t and flat_t in flat):
                        score += 2 if any(c.isdigit() for c in t) else 1
                if score:
                    lex.append((score, i))
            lex.sort(reverse=True)
            ids.extend(i for _, i in lex[:k_lex])

        seen: set[int] = set()
        out: list[int] = []
        for i in ids:
            if i not in seen:
                seen.add(i)
                out.append(i)
        return out[:cap]


STOPWORDS = {
    "the", "a", "an", "of", "is", "are", "was", "were", "in", "on", "at",
    "to", "for", "and", "or", "what", "which", "who", "when", "where", "how",
    "does", "do", "did", "with", "that", "this", "it", "its", "be", "by",
    "from", "as", "after", "before", "into", "per", "any", "all",
}


def _query_tokens(query: str) -> list[str]:
    toks = []
    for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-_.#]*", query):
        t = t.strip("-_.#").lower()
        if not t or t in STOPWORDS:
            continue
        if len(t) < 3 and not any(c.isdigit() for c in t):
            continue
        toks.append(t)
    return toks


# --------------------------------------------------------------------------
# Answering
# --------------------------------------------------------------------------

def _norm_for_match(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _parse_model_json(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        # last resort: maybe the model answered a bare value
        return {"answer": raw.strip().strip('"'), "files": [], "confidence": 0.2}
    try:
        data = json.loads(m.group(0))
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {"answer": "", "files": [], "confidence": 0.0}


def _normalize_cite(c: str, corpus: Path | None) -> str:
    c = c.strip().strip('"').replace("\\", "/").lstrip("./")
    prefixes = ["/app/corpus/", str(corpus) + "/" if corpus else ""]
    for pref in prefixes:
        if pref and c.startswith(pref):
            c = c[len(pref):]
    # drop a leading sample-corpus folder name if the model echoed it
    if corpus is not None:
        c = re.sub(rf"^{re.escape(corpus.name)}/", "", c)
    return c


_ID_TOK = re.compile(r"[A-Z]{2,}-\d{2,}[A-Z0-9]*")
_PIN_TOK = re.compile(r"\b[A-Z]\d{1,3}\b")


def _id_tokens(s: str) -> set:
    su = s.upper()
    return set(_ID_TOK.findall(su)) | set(_PIN_TOK.findall(su))


def _apply_necessity_filter(answer: str, question: str, cites: list, idx: "Index") -> list:
    """Post-filter over-cited files: keep only files that (a) contain the
    normalized answer, or (b) share an identifier-like token (ticket id, part
    number, pin code) with the question or with a kept file — i.e. files that
    are actually on the reasoning chain. Ordered like the input."""
    if len(cites) <= 1 or not answer:
        return cites
    na = _norm_for_match(answer)
    texts: dict = {}
    for r in idx.records:
        texts.setdefault(r["path"], []).append(r["text"])
    norm_text = {p: _norm_for_match(" ".join(ts)) for p, ts in texts.items()}
    keep = [c for c in cites if na and na in norm_text.get(c, "")]
    if not keep:
        return cites
    anchor = _id_tokens(question)
    for c in keep:
        anchor |= _id_tokens(" ".join(texts.get(c, [])))
    out = []
    for c in cites:
        if c in keep or (_id_tokens(" ".join(texts.get(c, []))) & anchor):
            out.append(c)
    return out or cites


_AUDIT_PROMPT = (
    "CITATION AUDIT. Question: {q}\n"
    "Answer given: {a}\n\n"
    "Candidate source files:\n{blocks}\n\n"
    "Return the MINIMAL set of files that are strictly necessary for this answer: "
    "a file belongs in the set only if removing it would make the answer impossible. "
    "The answer must come from the file(s) the question describes; a file that merely "
    "mentions the same value in passing, or that shares an id which was not needed, "
    "is NOT a source. If an identifier from one file had to be resolved in another "
    "file, both files are necessary. Reply with exactly: {{\"files\": [\"<path>\", ...]}}"
)


def _audit_citations(query: str, answer: str, texts: dict, known: set):
    """Second-pass citation audit: let the model select the truly necessary
    files (necessity, not relevance) from all files that were in the context.
    Returns a validated list, or None if the audit is unusable."""
    if not answer or not texts:
        return None
    blocks = []
    for path, text in texts.items():
        t = text if len(text) <= 1600 else text[:1600]
        blocks.append(f"### file: {path}\n{t}")
    prompt = _AUDIT_PROMPT.format(q=query, a=answer, blocks="\n\n".join(blocks))
    try:
        raw = MODELS["vlm"].ask(prompt, max_new_tokens=140)
    except Exception as exc:  # noqa: BLE001
        log("audit call failed:", repr(exc))
        return None
    log("audit raw reply:", raw[:220].replace("\n", " "))
    data = _parse_model_json(raw)
    files = data.get("files")
    if not isinstance(files, list):
        return None
    out = []
    for f in files:
        f = str(f).strip().strip('"').replace("\\", "/")
        for pref in ("/app/corpus/", "./"):
            if f.startswith(pref):
                f = f[len(pref):]
        if f in known and f not in out:
            out.append(f)
    return out


def _run_qa(prompt_text: str):
    """One QA generation pass: ask the model, parse JSON, normalize the answer."""
    raw = MODELS["vlm"].ask(prompt_text, max_new_tokens=200)
    log("model raw reply:", raw[:300].replace("\n", " "))
    data = _parse_model_json(raw)
    ans = str(data.get("answer", "") or "").strip()
    ans = re.sub(r"^(answer|value)\s*[:=]\s*", "", ans, flags=re.I)
    ans = ans.strip().strip("`").strip('"').strip()
    if ans.lower() in {"none", "null", "n/a", "unknown", "i don't know"}:
        ans = ""
    return ans, data


_CODE_LIKE = re.compile(r"\b[A-Z]{1,4}[- ]?\d{2,6}[A-Z0-9-]*\b")
_CODE_KEYS = ("code", "error", "serial", "part", "version", "revision", "firmware")


def _code_fallback(query: str, kept: list) -> str | None:
    """Deterministic last resort: find a code-like token on an excerpt line
    that shares content words with the question. Conservative - returns a
    value only when there is exactly one unambiguous candidate."""
    ql = query.lower()
    if not any(k in ql for k in _CODE_KEYS):
        return None
    qs = query.upper()
    if _CODE_LIKE.search(qs):
        return None
    qw = {t for t in re.findall(r"[a-z0-9]+", ql) if t not in STOPWORDS and len(t) > 2}
    if not qw:
        return None
    cands: dict = {}
    for b in kept[:8]:
        for line in b["text"].splitlines():
            lw = {t for t in re.findall(r"[a-z0-9]+", line.lower()) if t not in STOPWORDS and len(t) > 2}
            if len(qw & lw) < 2:
                continue
            for tok in _CODE_LIKE.findall(line.upper()):
                tok = tok.strip()
                if len(tok) < 4 or tok in qs:
                    continue
                cands[tok] = cands.get(tok, 0) + 1
    if len(cands) == 1:
        return next(iter(cands))
    return None


def answer_query(query: str, corpus: Path | None) -> dict:
    idx: Index | None = STATE.get("index")
    if idx is None:
        try:
            idx = Index.load()
            STATE["index"] = idx
            log("loaded persisted index from disk")
        except FileNotFoundError:
            return {"ok": True, "answer": "", "citations": [], "confidence": 0.0}
    ids = idx.retrieve(query)
    if not ids:
        return {"ok": True, "answer": "", "citations": [], "confidence": 0.0}

    # assemble context grouped by file, best chunks first
    blocks: list[dict] = []
    for i in ids:
        blocks.append({"path": idx.records[i]["path"], "text": idx.records[i]["text"]})
    # trim to prompt budget
    total = 0
    kept: list[dict] = []
    for b in blocks:
        if total + len(b["text"]) > MAX_CTX_CHARS:
            continue
        kept.append(b)
        total += len(b["text"])
    by_file: dict[str, list[str]] = {}
    for b in kept:
        by_file.setdefault(b["path"], []).append(b["text"])
    context = "\n\n".join(
        f"### file: {path}\n" + "\n---\n".join(texts) for path, texts in by_file.items()
    )
    prompt = f"{QA_SYSTEM_PROMPT}\n\nQuestion: {query}\n\nContext:\n{context}\n\nJSON:"
    answer, data = _run_qa(prompt)

    if not answer:
        # second chance: the first pass refused. Retry on a narrower context
        # with an extraction-focused prompt; truly-absent values stay empty.
        retry_ctx = "\n\n".join(
            f"### file: {b['path']}\n{b['text']}" for b in kept[:6]
        )
        retry_prompt = f"{QA_RETRY_PROMPT}\n\nQuestion: {query}\n\nContext:\n{retry_ctx}\n\nJSON:"
        answer, data = _run_qa(retry_prompt)
        if answer:
            log("retry pass produced an answer:", answer[:80])

    if not answer:
        # deterministic last resort for code-like values (error codes etc.)
        fb = _code_fallback(query, kept)
        if fb:
            answer = fb
            data = {"answer": fb, "files": [], "confidence": 0.3}
            log("deterministic code fallback:", fb)

    files_raw = data.get("files", [])
    if not isinstance(files_raw, list):
        files_raw = []
    known = {r["path"] for r in idx.records}
    cites: list[str] = []
    for c in files_raw:
        c = _normalize_cite(str(c), corpus)
        if c in known and c not in cites:
            cites.append(c)

    if answer and cites:
        cites = _apply_necessity_filter(answer, query, cites, idx)
        # second-pass audit: necessity judgement over every context file
        audit_texts: dict = {}
        for p, ts in by_file.items():
            audit_texts[p] = "\n---\n".join(ts)
        aud = _audit_citations(query, answer, audit_texts, known)
        # accept the audit only when it REMOVES files — its additions were not
        # reliable (it tends to pull in related-but-unnecessary files)
        if aud and set(aud).issubset(set(cites)):
            cites = aud
        # image questions: if the question points at a visual artifact and the
        # answer lives in an image file, cite the image file(s) only
        visual_words = (
            "label", "printed", "print", "image", "picture", "photo",
            "diagram", "sticker", "nameplate", "shown", "visible", "reads", "scan",
        )
        if any(w in query.lower() for w in visual_words):
            kinds: dict = {}
            texts_all: dict = {}
            for r in idx.records:
                kinds.setdefault(r["path"], r.get("kind", ""))
                texts_all.setdefault(r["path"], []).append(r["text"])
            na2 = _norm_for_match(answer)
            imgs = [
                c
                for c in cites
                if kinds.get(c) == "image"
                and na2 in _norm_for_match(" ".join(texts_all.get(c, [])))
            ]
            if imgs:
                cites = imgs

    if answer and not cites:
        # rule-based fallback: cite files whose text contains the answer value
        na = _norm_for_match(answer)
        if na:
            for path, texts in by_file.items():
                if any(na in _norm_for_match(t) for t in texts) and path not in cites:
                    cites.append(path)
        if not cites and kept:
            cites = [kept[0]["path"]]  # last resort: top-ranked file

    if not answer:
        cites = []

    conf = data.get("confidence", 0.0)
    try:
        conf = max(0.0, min(1.0, float(conf)))
    except (TypeError, ValueError):
        conf = 0.0

    return {"ok": True, "answer": answer, "citations": cites[:3], "confidence": conf}


# --------------------------------------------------------------------------
# Server loop
# --------------------------------------------------------------------------

STATE: dict = {"index": None}


def handle(req: dict) -> dict:
    op = req.get("op")
    if op == "ping":
        return {"ok": True, "ready": MODELS["vlm"] is not None}
    if op == "status":
        idx = STATE.get("index")
        return {
            "ok": True,
            "device": DEVICE,
            "fake": FAKE,
            "embed_model": EMBED_MODEL,
            "vlm_model": VLM_MODEL,
            "index_chunks": len(idx.records) if idx else 0,
        }
    if op == "index":
        corpus = Path(str(req.get("corpus", "/app/corpus")))
        t0 = time.time()
        log("index: begin", str(corpus))
        idx = Index.build(corpus)
        idx.save()
        STATE["index"] = idx
        log(f"index: saved ({idx.meta.get('chunks')} chunks, {len(idx.meta.get('errors', []))} skipped) in {time.time() - t0:.1f}s")
        return {
            "ok": True,
            "files": idx.meta.get("files"),
            "chunks": idx.meta.get("chunks"),
            "skipped": [e["path"] for e in idx.meta.get("errors", [])],
            "secs": time.time() - t0,
        }
    if op == "query":
        corpus = req.get("corpus")
        return answer_query(str(req.get("query", "")), Path(corpus) if corpus else None)
    return {"ok": False, "error": f"unknown op: {op!r}"}


def serve_forever() -> None:
    if SOCK_PATH.exists():
        SOCK_PATH.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(SOCK_PATH))
    srv.listen(8)
    log("listening on", str(SOCK_PATH))
    while True:
        conn, _ = srv.accept()
        try:
            conn.settimeout(600)
            data = b""
            while b"\n" not in data:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                data += chunk
            if not data:
                continue
            req = json.loads(data.split(b"\n", 1)[0].decode("utf-8", "replace"))
            resp = handle(req)
            conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            log("request error:", repr(exc))
            log(traceback.format_exc(limit=4))
            try:
                conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode("utf-8"))
            except Exception:  # noqa: BLE001
                pass
        finally:
            conn.close()


def _configure_torch() -> None:
    if FAKE:
        return
    try:
        import torch

        # ROCm/MIOpen workaround: Qwen2.5-VL's bf16 conv3d (the vision patch
        # embed) segfaults through the MIOpen conv fast path on this stack
        # (verified 2026-10-12 on MI300X VF / torch 2.9 rocm6.4, both with
        # transformers 4.55.dev and 5.19). Disabling the MIOpen conv
        # acceleration keeps every op on the GPU and is stable; image QA still
        # runs in ~5 s.
        torch.backends.cudnn.enabled = False
        log("torch: cudnn/miopen conv acceleration disabled (vision-crash workaround)")
    except Exception as exc:  # noqa: BLE001
        log("torch configure failed:", repr(exc))


def main() -> int:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    import faulthandler

    faulthandler.enable()  # crash visibility: hard faults print a traceback to stderr
    # Write the pidfile FIRST: clients use it to tell "starting" from "dead", so
    # it must exist before the (slow) torch import / model load to avoid a
    # duplicate server being spawned while we are still initialising.
    (INDEX_DIR / "server.pid").write_text(str(os.getpid()), encoding="utf-8")
    try:
        (INDEX_DIR / "server.pid").chmod(0o600)
    except OSError:
        pass
    _configure_torch()
    log(
        "starting;",
        f"device={DEVICE} fake={FAKE} index_dir={INDEX_DIR}",
    )
    load_models()
    # singleton guard: if another server is already answering, step aside
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(1.0)
        s.connect(str(SOCK_PATH))
        s.sendall(b'{"op": "ping"}\n')
        reply = s.recv(4096)
        s.close()
        if b'"ok": true' in reply or b'"ok":true' in reply:
            log("another server is already active on this socket; exiting")
            return 0
    except Exception:
        pass
    # adopt a persisted index if present (survives daemon restarts)
    try:
        STATE["index"] = Index.load()
        log("adopted persisted index:", len(STATE["index"].records), "chunks")
    except FileNotFoundError:
        pass
    serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
