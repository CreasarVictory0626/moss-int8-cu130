# MOSS-Image-SFT 8-Step DMD · INT8 ConvRot (CUDA 13.0 + ComfyUI + Tailscale)

Public-safe pre-baked `linux/amd64` Docker runtime for **MOSS-Image-SFT INT8 ConvRot** (`~3.7–4.4s/img` on RTX 5060 Ti 16GB with PyTorch `cu130` + `comfy_kitchen` CUDA/Triton).

- **Zero secrets, zero model weights, zero personal configs** are stored in this repo or image.
- `14.35 GiB` model weights are downloaded from Hugging Face on container boot.

## Usage on Clore.ai / Any NVIDIA Docker Host

- **Image**: `ghcr.io/creasarvictory0626/moss-int8-cu130:latest`
- **Ports**: `22/TCP` (optional SSH)
- **Env var (recommended — private passwordless Tailscale mode)**:
  - `TS_AUTH_KEY`: a single-use **Ephemeral** Tailscale auth key (auto-removed when container is destroyed; state lives in `/tmp/tailscale` only).
  - Starts Gradio bound strictly to `127.0.0.1:7860` (`MOSS_SHARE=0`, no public link, no login prompt).
  - Access URL: `http://<tailscale-ip>:7860` (API: `_ui_gen`).
- **Fallback (without `TS_AUTH_KEY`)**:
  - Automatically falls back to `share=True` with a mandatory strong random password (`user=moss`), printed to container stdout and saved to `/workspace/moss_int8/live_info.json`.
