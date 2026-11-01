# MC4 — Web-Retrieval-Agent (Contract wie MC3 vermutet)
FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0

ENV PYTHONUNBUFFERED=1 \
    MC4_INDEX_DIR=/app/index \
    MC4_OUTPUT_DIR=/app/output \
    MC4_MODELS_DIR=/models \
    HF_HOME=/models/hf

WORKDIR /app

COPY requirements.txt requirements-nodeps.txt /app/
RUN pip install --no-cache-dir -r /app/requirements.txt \
 && pip install --no-cache-dir --no-deps -U -r /app/requirements-nodeps.txt \
 && python3 -c "import torch; v=torch.__version__; assert '+rocm' in v, v; print('torch OK', v)"

RUN python3 -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen2.5-VL-3B-Instruct', local_dir='/models/Qwen2.5-VL-3B-Instruct')"

COPY app.py server.py /app/
RUN mkdir -p /app/output /app/index

CMD ["bash", "-lc", "python3 /app/server.py >>/app/server.log 2>&1 & exec sleep infinity"]
