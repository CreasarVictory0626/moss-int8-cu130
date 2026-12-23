# Public-safe pre-baked runtime for MOSS-Image-SFT 8-Step DMD INT8 ConvRot (cu130 + ComfyUI + Tailscale)
# ZERO secrets, ZERO model weights, ZERO personal configs inside this image!
# Model weights (14.35 GiB) and TS_AUTH_KEY are fetched/passed at container startup.
FROM nvidia/cuda:13.0.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    HF_XET_HIGH_PERFORMANCE=1 \
    WORK_ROOT=/workspace/moss_int8

RUN apt-get update -qq && apt-get install -y -qq \
    git curl ca-certificates gcc python3 python3-venv python3-dev python3.12-dev \
    openssh-server openssh-client \
    && curl -fsSL https://tailscale.com/install.sh | sh \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv ${WORK_ROOT}/venv
ENV PATH="${WORK_ROOT}/venv/bin:${PATH}"

RUN pip install --upgrade pip && \
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130 && \
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git ${WORK_ROOT}/ComfyUI && \
    pip install -r ${WORK_ROOT}/ComfyUI/requirements.txt \
        "pillow<13.0" "huggingface_hub>=0.30.0" "requests" "comfy-kitchen" "gradio>=5.0"

COPY gradio_hub.py ${WORK_ROOT}/kit/gradio_hub.py
COPY entrypoint_ts.sh ${WORK_ROOT}/kit/entrypoint_ts.sh
RUN chmod +x ${WORK_ROOT}/kit/entrypoint_ts.sh

EXPOSE 22 7860 8888
ENTRYPOINT ["/workspace/moss_int8/kit/entrypoint_ts.sh"]
