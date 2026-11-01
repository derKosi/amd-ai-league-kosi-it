#!/usr/bin/env python3
"""MC5 daemon — Multi-Agent Code Repair (Scanner → Analyst → Fixer → Verifier)."""
from __future__ import annotations

import json
import os
import re
import socket
import sys
import time
import traceback
from pathlib import Path

import agents as A

INDEX_DIR = Path(os.environ.get("MC5_INDEX_DIR", "/app/index"))
MODELS_DIR = Path(os.environ.get("MC5_MODELS_DIR", "/models"))
VLM_MODEL = os.environ.get("MC5_VLM_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
DEVICE = os.environ.get("MC5_DEVICE", "cuda")
FAKE = os.environ.get("MC5_FAKE_MODELS") == "1"
SOCK = INDEX_DIR / "server.sock"
PIDF = INDEX_DIR / "server.pid"


def log(*a):
    print(time.strftime("[server %H:%M:%S]"), *a, file=sys.stderr, flush=True)


class FakeModel:
    """Test-Double: gibt einen vorgegebenen Diff zurück (MC5_FAKE_DIFF), sonst leer."""

    def ask(self, prompt, max_new_tokens=700):
        return os.environ.get("MC5_FAKE_EDITS", '{"edits": []}')


class Model:
    def __init__(self):
        import torch
        from transformers import AutoProcessor

        torch.backends.cudnn.enabled = False
        src = str(MODELS_DIR / VLM_MODEL.split("/")[-1])
        if not Path(src).is_dir():
            src = VLM_MODEL
        local = Path(src).is_dir()
        log("loading model:", src)
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as Cls
        except ImportError:
            from transformers import Qwen2VLForConditionalGeneration as Cls
        self._torch = torch
        self.proc = AutoProcessor.from_pretrained(src, local_files_only=local)
        dtype = torch.bfloat16 if DEVICE != "cpu" else torch.float32
        try:
            self.model = Cls.from_pretrained(src, dtype=dtype, local_files_only=local)
        except TypeError:
            self.model = Cls.from_pretrained(src, torch_dtype=dtype, local_files_only=local)
        self.model.eval().to(DEVICE)

    def ask(self, prompt, max_new_tokens=700):
        import torch

        msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


MODELS = {"m": None}


def load_models():
    MODELS["m"] = FakeModel() if FAKE else Model()
    log("models ready")


def fix(repo: str, task: str, max_rounds: int = 2) -> dict:
    root = Path(repo)
    if not root.is_dir():
        return {"ok": False, "error": f"repo not found: {repo}"}
    files = A.scan_repo(str(root))
    log(f"scan: {len(files)} text files")
    cands = A.pick_candidates(str(root), files, task, k=8)
    log("candidates:", [c["path"] for c in cands][:8])
    if not cands:
        return {"ok": True, "patch": "", "files": [], "confidence": 0.0, "tests": "none"}

    feedback = ""
    diff, status = "", "none"
    for rnd in range(max_rounds):
        raw = MODELS["m"].ask(A.build_edit_prompt(task, cands, feedback), max_new_tokens=900)
        edits = A.parse_edits(raw)
        if not edits:
            edits = A.diff_to_edits(raw, str(root))
        log(f"round {rnd + 1}: edits={len(edits)} raw={raw[:300]!r}")
        if not edits:
            return {"ok": True, "patch": "", "files": [c["path"] for c in cands[:2]],
                    "confidence": 0.2, "tests": "none"}
        ok, diff, changed, status, out = A.repair(str(root), edits)
        log("verify:", status, out[-160:].replace("\n", " "))
        if ok:
            return {"ok": True, "patch": diff, "files": changed,
                    "confidence": 0.85, "tests": status}
        feedback = out
    return {"ok": True, "patch": diff, "files": [], "confidence": 0.3, "tests": status}


def handle(req):
    op = req.get("op")
    if op == "ping":
        return {"ok": True, "ready": MODELS["m"] is not None}
    if op == "status":
        return {"ok": True, "device": DEVICE, "fake": FAKE, "model": VLM_MODEL}
    if op == "fix":
        return fix(str(req.get("repo", "")), str(req.get("task", "")))
    return {"ok": False, "error": f"unknown op {op!r}"}


def serve():
    if SOCK.exists():
        SOCK.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(SOCK))
    srv.listen(8)
    log("listening on", str(SOCK))
    while True:
        conn, _ = srv.accept()
        try:
            conn.settimeout(300)
            data = b""
            while b"\n" not in data:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                data += chunk
            if not data:
                continue
            resp = handle(json.loads(data.split(b"\n", 1)[0].decode("utf-8", "replace")))
            conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode())
        except Exception as exc:
            log("request error:", repr(exc))
            log(traceback.format_exc(limit=3))
            try:
                conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode())
            except Exception:
                pass
        finally:
            conn.close()


def main():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    PIDF.write_text(str(os.getpid()), encoding="utf-8")
    import faulthandler

    faulthandler.enable()
    log("starting; device=", DEVICE, "fake=", FAKE)
    load_models()
    serve()


if __name__ == "__main__":
    raise SystemExit(main())
