#!/usr/bin/env bash
set -euo pipefail

# Container entrypoint for public-safe MOSS-Image INT8 ConvRot (cu130 + optional Tailscale).
# Pass TS_AUTH_KEY (ephemeral, single-use!) as an env var at runtime for private passwordless Gradio.
# If TS_AUTH_KEY is omitted, falls back to Gradio share=True with mandatory strong random password.

WORK_ROOT="${MOSS_WORK_ROOT:-/workspace/moss_int8}"
COMFY_DIR="${WORK_ROOT}/ComfyUI"
export HF_XET_HIGH_PERFORMANCE=1
export PATH="${WORK_ROOT}/venv/bin:${PATH}"
mkdir -p "${WORK_ROOT}/pids"

# 1. Start SSH if configured by Clore platform / authorized_keys exists
if [[ -f /root/.ssh/authorized_keys ]] && command -v sshd >/dev/null 2>&1; then
  mkdir -p /run/sshd
  sshd || true
fi

# 2. Download INT8 ConvRot weights (14.35 GiB) if not already present
python - <<'PY'
import os, shutil, time
from pathlib import Path
from huggingface_hub import hf_hub_download

comfy = Path(os.environ.get("MOSS_WORK_ROOT", "/workspace/moss_int8")) / "ComfyUI"
work = comfy.parent
diff_dir = comfy / "models" / "diffusion_models"
clip_dir = comfy / "models" / "text_encoders"
vae_dir = comfy / "models" / "vae"
tmp_te = work / "hf_te"
tmp_vae = work / "hf_vae"
for d in (diff_dir, clip_dir, vae_dir, tmp_te, tmp_vae):
    d.mkdir(parents=True, exist_ok=True)

t0 = time.time()
if not (diff_dir / "moss_image_sft_8stepdmd_int8_convrot.safetensors").is_file():
    hf_hub_download("Spectrallic/MOSS-Image-SFT-8step-DMD-int8-convrot",
                    "moss_image_sft_8stepdmd_int8_convrot.safetensors", local_dir=str(diff_dir))
if not (clip_dir / "qwen3.5_9b_int8_convrot.safetensors").is_file():
    p = hf_hub_download("Comfy-Org/MOSS-Image",
                        "text_encoders/qwen3.5_9b_int8_convrot.safetensors", local_dir=str(tmp_te))
    shutil.move(p, str(clip_dir / "qwen3.5_9b_int8_convrot.safetensors"))
if not (vae_dir / "flux2-vae_small.safetensors").is_file():
    p = hf_hub_download("Comfy-Org/MOSS-Image",
                        "vae/flux2-vae_small.safetensors", local_dir=str(tmp_vae))
    shutil.move(p, str(vae_dir / "flux2-vae_small.safetensors"))
shutil.rmtree(tmp_te, ignore_errors=True)
shutil.rmtree(tmp_vae, ignore_errors=True)
print(f"[Weights] Ready in {time.time()-t0:.1f}s", flush=True)
PY

# 3. Tailscale private mode vs Gradio share mode
if [[ -n "${TS_AUTH_KEY:-}" ]]; then
  echo "[Net] Starting userspace Tailscale (ephemeral, /tmp/tailscale only)..."
  mkdir -p /tmp/tailscale
  setsid tailscaled --tun=userspace-networking --state=/tmp/tailscale/tailscaled.state \
    --socket=/tmp/tailscaled.sock --socks5-server=127.0.0.1:1055 >/dev/null 2>&1 < /dev/null &
  echo $! > "${WORK_ROOT}/pids/tailscaled.pid"
  sleep 2
  tailscale --socket=/tmp/tailscaled.sock up --authkey="${TS_AUTH_KEY}" \
    --hostname="${TAILSCALE_HOSTNAME:-clore-moss}" --accept-dns=false
  TS_IP="$(tailscale --socket=/tmp/tailscaled.sock ip -4 | head -n1)"
  echo "[Net] Tailscale LIVE -> http://${TS_IP}:7860 (private, NO public share, NO auth needed)"
  export MOSS_SHARE=0
  export MOSS_API_TOKEN=""
  export MOSS_TAILSCALE_IP="${TS_IP}"
else
  echo "[Net] No TS_AUTH_KEY provided -> Gradio share=True WITH strong password"
  export MOSS_SHARE=1
  if [[ -z "${MOSS_API_TOKEN:-}" ]]; then
    MOSS_API_TOKEN="$(python -c 'import secrets,string;a=string.ascii_letters+string.digits;print("".join(secrets.choice(a) for _ in range(18)))')"
    export MOSS_API_TOKEN
    echo "[Auth] Generated Gradio user=moss pass=${MOSS_API_TOKEN}"
  fi
fi

# 4. Launch one ComfyUI worker per visible GPU
N_GPU=$(python -c "import torch; print(torch.cuda.device_count())")
ENDPOINTS=""
for idx in $(seq 0 $((N_GPU - 1))); do
  PORT=$((8188 + idx))
  mkdir -p "${WORK_ROOT}/out_gpu${idx}" "${WORK_ROOT}/tmp_gpu${idx}"
  CUDA_VISIBLE_DEVICES="${idx}" setsid python "${COMFY_DIR}/main.py" \
    --listen 127.0.0.1 --port "${PORT}" --disable-auto-launch \
    --output-directory "${WORK_ROOT}/out_gpu${idx}" \
    --temp-directory "${WORK_ROOT}/tmp_gpu${idx}" \
    > "${WORK_ROOT}/comfy_gpu${idx}.log" 2>&1 < /dev/null &
  echo $! > "${WORK_ROOT}/pids/comfy_${idx}.pid"
  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${PORT}/api/system_stats" >/dev/null 2>&1 || curl -sf "http://127.0.0.1:${PORT}/system_stats" >/dev/null 2>&1; then
      echo "[ComfyUI] GPU${idx} UP @ 127.0.0.1:${PORT}"
      break
    fi
    sleep 1
  done
  [[ -n "${ENDPOINTS}" ]] && ENDPOINTS="${ENDPOINTS},"
  ENDPOINTS="${ENDPOINTS}gpu${idx}=http://127.0.0.1:${PORT}"
done

export COMFY_ENDPOINTS="${ENDPOINTS}"
export MOSS_WORK_ROOT="${WORK_ROOT}"
exec python -u "${WORK_ROOT}/kit/gradio_hub.py"
