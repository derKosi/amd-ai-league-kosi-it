#!/usr/bin/env python3
"""
Modell-Backends für Mini-Challenge 2 (OCR).

- StubBackend: erzeugt leere Antworten — nur für Plumbing-/Contract-Tests.
- VLMBackend:  Qwen2.5-VL-3B — auf der MI300X (gfx942) validiert.

Auswahl per Umgebungsvariablen:
    OCR_BACKEND=stub|vlm
    OCR_MODEL=<pfad-oder-hf-id>   (default: /models/Qwen2.5-VL-3B-Instruct,
                                   fallback: Qwen/Qwen2.5-VL-3B-Instruct)
    OCR_DEVICE=cuda               (ROCm nutzt in torch die "cuda"-Device-API)
"""
from __future__ import annotations

import os
import sys

DEFAULT_MODEL_LOCAL = "/models/Qwen2.5-VL-3B-Instruct"
DEFAULT_MODEL_HUB = "Qwen/Qwen2.5-VL-3B-Instruct"

# Transkriptions-Konvention aus dem offiziellen Briefing:
#  - Kennzeichen: Text RUND um die Nummer weglassen (Staat/Slogan); chinesische
#    Provinzzeichen bleiben Teil der Nummer;
#  - Schilder: Text wie gedruckt; reine Zahlen-Plakette: nur die Zahl, ohne Einheit;
#  - mehrzeilig: von oben nach unten, mit einzelnen Leerzeichen verbinden;
#  - NUR die Zeichen ausgeben — keine Labels, keine Erklärungen.
PROMPT = (
    "Read the characters in this image exactly as they appear. "
    "If it is a license plate, return only the plate's registration number — "
    "drop text printed around it such as the state name or a slogan; on a Chinese "
    "plate keep the leading province character and letter, they are part of the "
    "registration. For other signs, return the text printed on the sign; for a "
    "number-only plaque return just the number, without units. Read top to bottom "
    "and join multiple lines with single spaces. Output ONLY the characters — "
    "no labels, no explanations."
)


class StubBackend:
    name = "stub"

    def recognize(self, image_path: str) -> dict:
        print(f"[backend:stub] Antwort für {image_path} ist leer (Plumbing-Test).", file=sys.stderr)
        return {"text": "", "confidence": 0.0}


class VLMBackend:
    name = "vlm"

    def __init__(self, model_id: str | None = None, device: str | None = None) -> None:
        import torch
        from transformers import AutoProcessor

        # ROCm/MIOpen-Workaround (auf MI300X validiert): bf16-conv3d im Vision-
        # Tower kann über den MIOpen-Fast-Path hart crashen; deaktivieren hält
        # alles auf der GPU und ist stabil (~5 s pro Bild).
        torch.backends.cudnn.enabled = False

        mid = model_id or os.environ.get("OCR_MODEL") or (
            DEFAULT_MODEL_LOCAL if os.path.isdir(DEFAULT_MODEL_LOCAL) else DEFAULT_MODEL_HUB
        )
        self.model_id = mid
        self.device = device or os.environ.get("OCR_DEVICE", "cuda")
        is_local = os.path.isdir(mid)

        print(f"[backend:vlm] Lade {mid} auf {self.device} ...", flush=True)

        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
        except ImportError:  # ältere transformers
            from transformers import Qwen2VLForConditionalGeneration as ModelCls

        from qwen_vl_utils import process_vision_info

        self._process_vision_info = process_vision_info
        self.processor = AutoProcessor.from_pretrained(mid, local_files_only=is_local)
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        try:
            self.model = ModelCls.from_pretrained(mid, dtype=dtype, local_files_only=is_local)
        except TypeError:  # transformers < 5
            self.model = ModelCls.from_pretrained(mid, torch_dtype=dtype, local_files_only=is_local)
        self.model.eval()
        self.model.to(self.device)

        # Warmup (Kernel-Init), nicht fatal falls es scheitert
        try:
            from PIL import Image

            warm = Image.new("RGB", (64, 64), "white")
            self._generate(warm, max_new_tokens=4)
            print("[backend:vlm] warmup ok", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[backend:vlm] warmup fehlgeschlagen (nicht fatal): {exc}", file=sys.stderr)

    def _generate(self, image, max_new_tokens: int = 64) -> str:
        import torch

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = self._process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    def recognize(self, image_path: str) -> dict:
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        answer = self._generate(image, max_new_tokens=64)
        # Nur leichtes Cleanup — der Grader normalisiert selbst (case/space/punct).
        return {"text": answer, "confidence": 0.95}


def load_backend():
    choice = os.environ.get("OCR_BACKEND", "stub").lower()
    if choice == "vlm":
        return VLMBackend()
    return StubBackend()
