# Your image MUST be built on the ROCm base image AMD mandates. This is checked
# by layer identity before your container is run -- we compare the lower layers
# of your image against the base itself, not the name you gave it -- and an
# image that is not built on it is disqualified.
#
# It is the same image your development session runs, and it supports both
# gfx942 (MI300X, CDNA) and gfx1100 (Navi 31, RDNA3), so one submission runs on
# whichever GPU you are given.
FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0

WORKDIR /app

# ---------------------------------------------------------------------------
# Python deps. Two rules:
#  1. packages that do not depend on torch may be installed normally;
#  2. torch-adjacent packages (transformers & friends) are installed with
#     --no-deps ONLY, so pip can never swap the ROCm torch of the base image
#     for a CUDA build (the challenge brief's trap #2). A hard assert after
#     every install step guards against regressions.
#  Versions are pinned to what was validated end-to-end on an MI300X:
#  transformers 4.55.4 + tokenizers 0.21.x (the 5.x line silently corrupted
#  image answers on this stack — see DEVELOPMENT notes).
# ---------------------------------------------------------------------------
COPY app/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt && \
    pip install --no-cache-dir --no-deps -U \
        "transformers>=4.55,<4.56" "tokenizers>=0.21,<0.22" safetensors qwen-vl-utils einops && \
    python3 -c "import torch; assert '+rocm' in torch.__version__, torch.__version__" && \
    python3 -c "import transformers, torch; print('transformers', transformers.__version__, '| torch', torch.__version__)"

# ⚠️ SHIP YOUR WEIGHTS IN THE IMAGE. The graded container has NO outbound
# network access -- code that downloads a model at evaluation time will hang
# and then time out, scoring zero. Weights are fetched at BUILD time (build
# machines have network) and baked in under /models (server.py looks there).
RUN python3 -c "from huggingface_hub import snapshot_download as s; s('BAAI/bge-base-en-v1.5', local_dir='/models/bge-base-en-v1.5'); s('Qwen/Qwen2.5-VL-3B-Instruct', local_dir='/models/Qwen2.5-VL-3B-Instruct')"

# App code last: code-only changes then rebuild just this tiny layer instead
# of invalidating the slow weights layer above.
COPY app/ /app/

# The harness copies the corpus in and reads /app/output; both directories are
# created if missing at evaluation, but doing it here makes local runs identical.
RUN mkdir -p /app/corpus /app/output /app/index

# The daemon loads the models once; the container stays up for execs.
CMD ["bash", "-lc", "python3 /app/server.py >>/app/server.log 2>&1 & exec sleep infinity"]
