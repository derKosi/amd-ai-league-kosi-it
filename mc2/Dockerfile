# AMD AI Academy Challenge — MC2 (OCR) — Starter-Kit
# PFLICHT-Basis-Image aus dem offiziellen Briefing.
# WICHTIG: nicht ersetzen, nicht squashen/flatten — die Evaluation prüft die Layer-Identität.
FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0

ENV PYTHONUNBUFFERED=1 \
    OCR_BACKEND=vlm \
    OCR_MODEL=/models/Qwen2.5-VL-3B-Instruct \
    OCR_SOCKET=/tmp/ocr.sock \
    HF_HOME=/models/hf

WORKDIR /app

# Abhängigkeiten in zwei Schritten:
# 1) "sichere" Pakete normal installieren.
# 2) Torch-nahe Pakete NUR mit --no-deps — sonst zieht pip eine CUDA-torch-Version
#    über das ROCm-torch aus dem Basisimage (stiller Fehler, siehe NOTES.md).
# 3) Danach hart verifizieren, dass torch noch der ROCm-Build ist.
COPY requirements.txt requirements-nodeps.txt /app/
RUN pip install --no-cache-dir -r /app/requirements.txt \
 && pip install --no-cache-dir --no-deps -U -r /app/requirements-nodeps.txt \
 && python3 -c "import torch; v=torch.__version__; assert '+rocm' in v, f'FALSCHES torch im Image: {v}'; print('torch OK:', v)"

# Gewichte ins Image backen (Bewertung läuft auch ohne Netz; Build hat Netz).
# Reihenfolge: nach den pip-Installs (huggingface_hub vorhanden), vor COPY app,
# damit Code-Änderungen diese große Schicht nicht neu bauen.
RUN python3 -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen2.5-VL-3B-Instruct', local_dir='/models/Qwen2.5-VL-3B-Instruct')"

COPY app.py server.py backend.py /app/
RUN mkdir -p /app/input /app/output /models

# Container bleibt am Leben; app.py wird pro Bild per docker exec aufgerufen.
CMD ["python3", "-u", "/app/server.py"]
