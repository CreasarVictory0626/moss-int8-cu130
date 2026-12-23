# Slim public-safe runtime for MOSS-Image-SFT 8-Step DMD INT8 ConvRot (cu130 + ComfyUI + Tailscale)
# Optimizations vs v1:
#   - python:3.12-slim-bookworm (~47MB) instead of nvidia/cuda:13.0-runtime (~1.6GB) — torch+cu130 bundles its own CUDA runtime!
#   - Static tailscale/tailscaled copied from official image (zero apt repo bloat)
#   - Drops torchaudio, openssh-server, ComfyUI/.git, and pip/apt caches
#   - PYTHONUNBUFFERED=1 for instant container logs; NVIDIA_VISIBLE_DEVICES/CAPABILITIES set for GPU passthrough
FROM tailscale/tailscale:stable AS ts

FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_XET_HIGH_PERFORMANCE=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    WORK_ROOT=/workspace/moss_int8

# Copy official static Tailscale binaries (userspace networking)
COPY --from=ts /usr/local/bin/tailscale /usr/local/bin/tailscaled /usr/local/bin/

# Only minimal C toolchain (gcc + libc6-dev for Triton driver.c; Python.h is already in python:3.12-slim!) + git/curl
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
        git curl ca-certificates gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/* \
    && test -f /usr/local/include/python3.12/Python.h

# Install PyTorch cu130 (no torchaudio) + ComfyUI + Gradio directly into container Python (no duplicate venv)
RUN pip install --upgrade pip && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 && \
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git ${WORK_ROOT}/ComfyUI && \
    rm -rf ${WORK_ROOT}/ComfyUI/.git && \
    pip install -r ${WORK_ROOT}/ComfyUI/requirements.txt \
        "pillow<13.0" "huggingface_hub>=0.30.0" "requests" "comfy-kitchen" "gradio>=5.0" && \
    rm -rf /root/.cache /tmp/*

COPY gradio_hub.py ${WORK_ROOT}/kit/gradio_hub.py
COPY entrypoint_ts.sh ${WORK_ROOT}/kit/entrypoint_ts.sh
RUN chmod +x ${WORK_ROOT}/kit/entrypoint_ts.sh

EXPOSE 7860
ENTRYPOINT ["/workspace/moss_int8/kit/entrypoint_ts.sh"]
