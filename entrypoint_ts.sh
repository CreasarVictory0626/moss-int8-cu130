#!/usr/bin/env bash
set -euo pipefail

# Parallelized fast-boot entrypoint for MOSS-Image-SFT INT8 ConvRot (cu130 + ComfyUI + Tailscale).
# Privacy: ComfyUI output/temp and Gradio temp live strictly in RAM tmpfs (/dev/shm) and
# gradio_hub.py keeps all originals + previews + prompts 100% in RAM (zero user-image disk writes!).

WORK_ROOT="${MOSS_WORK_ROOT:-/workspace/moss_int8}"
COMFY_DIR="${WORK_ROOT}/ComfyUI"
export PYTHONUNBUFFERED=1
export HF_XET_HIGH_PERFORMANCE=1
export TRITON_CACHE_DIR="${WORK_ROOT}/triton_cache"
mkdir -p "${WORK_ROOT}/pids" "${TRITON_CACHE_DIR}" \
         "${COMFY_DIR}/models/diffusion_models" \
         "${COMFY_DIR}/models/text_encoders" \
         "${COMFY_DIR}/models/vae"

# Route all transient image buffers to RAM tmpfs (/dev/shm) when writable
if [[ -d /dev/shm && -w /dev/shm ]]; then
  RAM_SCRATCH="/dev/shm/moss_comfy"
  export GRADIO_TEMP_DIR="/dev/shm/moss_gradio_tmp"
else
  RAM_SCRATCH="${WORK_ROOT}/transient_comfy"
  export GRADIO_TEMP_DIR="${WORK_ROOT}/transient_gradio"
fi
mkdir -p "${RAM_SCRATCH}" "${GRADIO_TEMP_DIR}"
export MOSS_RAM_GALLERY_MB="${MOSS_RAM_GALLERY_MB:-512}"

T_BOOT=$(date +%s)

# 1. Start Tailscale in background (parallel with downloads & ComfyUI boot!)
TS_IP_FILE="${WORK_ROOT}/ts_ip.txt"
rm -f "${TS_IP_FILE}"
if [[ -n "${TS_AUTH_KEY:-}" ]]; then
  echo "[Boot+0s] Starting userspace Tailscale in parallel..."
  (
    mkdir -p /tmp/tailscale
    setsid tailscaled --tun=userspace-networking --state=/tmp/tailscale/tailscaled.state \
      --socket=/tmp/tailscaled.sock --socks5-server=127.0.0.1:1055 >/dev/null 2>&1 < /dev/null &
    echo $! > "${WORK_ROOT}/pids/tailscaled.pid"
    for _ in $(seq 1 30); do
      [[ -S /tmp/tailscaled.sock ]] && break
      sleep 0.2
    done
    tailscale --socket=/tmp/tailscaled.sock up --authkey="${TS_AUTH_KEY}" \
      --hostname="${TAILSCALE_HOSTNAME:-clore-moss}" --accept-dns=false
    tailscale --socket=/tmp/tailscaled.sock ip -4 | head -n1 > "${TS_IP_FILE}"
    echo "[Net] Tailscale LIVE -> http://$(cat "${TS_IP_FILE}"):7860 (private, NO public share, NO auth)"
  ) &
  TS_BG_PID=$!
else
  TS_BG_PID=""
fi

# 2. Pre-launch ComfyUI worker(s) in parallel (output & temp strictly in RAM tmpfs!)
N_GPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
ENDPOINTS=""
OUT_DIRS=""
for idx in $(seq 0 $((N_GPU - 1))); do
  PORT=$((8188 + idx))
  OUT_DIR="${RAM_SCRATCH}/out_gpu${idx}"
  TMP_DIR="${RAM_SCRATCH}/tmp_gpu${idx}"
  mkdir -p "${OUT_DIR}" "${TMP_DIR}"
  CUDA_VISIBLE_DEVICES="${idx}" setsid python3 "${COMFY_DIR}/main.py" \
    --listen 127.0.0.1 --port "${PORT}" --disable-auto-launch \
    --output-directory "${OUT_DIR}" \
    --temp-directory "${TMP_DIR}" \
    > "${WORK_ROOT}/comfy_gpu${idx}.log" 2>&1 < /dev/null &
  echo $! > "${WORK_ROOT}/pids/comfy_${idx}.pid"
  [[ -n "${ENDPOINTS}" ]] && ENDPOINTS="${ENDPOINTS},"
  ENDPOINTS="${ENDPOINTS}gpu${idx}=http://127.0.0.1:${PORT}"
  [[ -n "${OUT_DIRS}" ]] && OUT_DIRS="${OUT_DIRS},"
  OUT_DIRS="${OUT_DIRS}gpu${idx}=${OUT_DIR}"
done
echo "[Boot] Started ${N_GPU} ComfyUI worker(s) (RAM tmpfs scratch: ${RAM_SCRATCH}) while downloading weights..."

# 3. Download all 3 INT8 ConvRot weight files CONCURRENTLY (saturates full host bandwidth!)
python3 - <<'PY'
import os, shutil, time
from concurrent.futures import ThreadPoolExecutor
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

token = os.environ.get("HF_TOKEN", "").strip() or None
t0 = time.time()

def dl_diff():
    dst = diff_dir / "moss_image_sft_8stepdmd_int8_convrot.safetensors"
    if not dst.is_file():
        hf_hub_download("Spectrallic/MOSS-Image-SFT-8step-DMD-int8-convrot", dst.name, local_dir=str(diff_dir), token=token)
    return f"diff={dst.stat().st_size/1024**3:.2f}GiB"

def dl_clip():
    dst = clip_dir / "qwen3.5_9b_int8_convrot.safetensors"
    if not dst.is_file():
        p = hf_hub_download("Comfy-Org/MOSS-Image", f"text_encoders/{dst.name}", local_dir=str(tmp_te), token=token)
        shutil.move(p, str(dst))
    return f"clip={dst.stat().st_size/1024**3:.2f}GiB"

def dl_vae():
    dst = vae_dir / "flux2-vae_small.safetensors"
    if not dst.is_file():
        p = hf_hub_download("Comfy-Org/MOSS-Image", f"vae/{dst.name}", local_dir=str(tmp_vae), token=token)
        shutil.move(p, str(dst))
    return f"vae={dst.stat().st_size/1024**3:.2f}GiB"

with ThreadPoolExecutor(max_workers=3) as ex:
    futs = [ex.submit(dl_diff), ex.submit(dl_clip), ex.submit(dl_vae)]
    summary = [f.result() for f in futs]

shutil.rmtree(tmp_te, ignore_errors=True)
shutil.rmtree(tmp_vae, ignore_errors=True)
print(f"[Weights] Concurrent download ready in {time.time()-t0:.1f}s ({', '.join(summary)})", flush=True)
PY

# 4. Ensure Tailscale finished (usually long done before weights finish!)
if [[ -n "${TS_BG_PID}" ]]; then
  wait "${TS_BG_PID}"
  export MOSS_SHARE=0
  export MOSS_API_TOKEN=""
  export MOSS_TAILSCALE_IP="$(cat "${TS_IP_FILE}")"
else
  echo "[Net] No TS_AUTH_KEY -> Gradio share=True WITH strong random password"
  export MOSS_SHARE=1
  if [[ -z "${MOSS_API_TOKEN:-}" ]]; then
    MOSS_API_TOKEN="$(python3 -c 'import secrets,string;a=string.ascii_letters+string.digits;print("".join(secrets.choice(a) for _ in range(18)))')"
    export MOSS_API_TOKEN
    echo "[Auth] Generated Gradio user=moss pass=${MOSS_API_TOKEN}"
  fi
fi

# 5. Verify ComfyUI worker(s) are responsive (normally already UP by now -> 0s wait!)
for idx in $(seq 0 $((N_GPU - 1))); do
  PORT=$((8188 + idx))
  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${PORT}/api/system_stats" >/dev/null 2>&1 || curl -sf "http://127.0.0.1:${PORT}/system_stats" >/dev/null 2>&1; then
      echo "[ComfyUI] GPU${idx} READY @ 127.0.0.1:${PORT}"
      break
    fi
    sleep 0.5
  done
done

echo "[Boot] Total pre-launch elapsed: $(($(date +%s) - T_BOOT))s — launching RAM-only Gradio hub..."
export COMFY_ENDPOINTS="${ENDPOINTS}"
export MOSS_COMFY_OUT_DIRS="${OUT_DIRS}"
export MOSS_WORK_ROOT="${WORK_ROOT}"
export MOSS_ASYNC_WARMUP="${MOSS_ASYNC_WARMUP:-1}"
exec python3 -u "${WORK_ROOT}/kit/gradio_hub.py"
