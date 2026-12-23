#!/usr/bin/env python3
"""Lightweight Gradio share=True dispatcher pooling multiple ComfyUI INT8 workers.

100% compatible with moss-studio-android (GRADIO mode: _ui_gen, auth=(user, pass), PNG output).
"""
import io
import json
import os
import queue
import threading
import time
import uuid
from pathlib import Path

import gradio as gr
import requests
from PIL import Image

WIDTH = int(os.environ.get("MOSS_WIDTH", "768"))
HEIGHT = int(os.environ.get("MOSS_HEIGHT", "1360"))
STEPS = int(os.environ.get("MOSS_STEPS", "8"))
GRADIO_PORT = int(os.environ.get("MOSS_GRADIO_PORT", "7860"))
GRADIO_USER = os.environ.get("MOSS_GRADIO_USER", "moss")
MOSS_API_TOKEN = os.environ.get("MOSS_API_TOKEN", "").strip()
WORK_ROOT = Path(os.environ.get("MOSS_WORK_ROOT", "/root/moss_int8"))

DIFF_NAME = "moss_image_sft_8stepdmd_int8_convrot.safetensors"
CLIP_NAME = "qwen3.5_9b_int8_convrot.safetensors"
VAE_NAME = "flux2-vae_small.safetensors"

# Comma-separated list of label=url, e.g. "nodeA_UA=http://127.0.0.1:8188,nodeB_BR=http://127.0.0.1:8189"
RAW_ENDPOINTS = os.environ.get("COMFY_ENDPOINTS", "nodeA=http://127.0.0.1:8188")


def parse_endpoints():
    res = []
    for i, part in enumerate(RAW_ENDPOINTS.split(",")):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            wid, url = part.split("=", 1)
        else:
            wid, url = f"node{i}", part
        res.append({"id": wid.strip(), "url": url.strip().rstrip("/")})
    return res


def build_workflow(prompt: str, seed: int) -> dict:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": DIFF_NAME, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP_NAME, "type": "moss_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_NAME}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": WIDTH, "height": HEIGHT, "batch_size": 1}},
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0],
                "seed": int(seed),
                "steps": STEPS,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "moss_int8"}},
    }


def gen_on(w: dict, prompt: str, seed: int, timeout_s: int = 300):
    t_s = time.time()
    url = w["url"]
    wf = build_workflow(prompt, seed)
    r = requests.post(f"{url}/prompt", json={"prompt": wf, "client_id": str(uuid.uuid4())}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"{w['id']} /prompt HTTP {r.status_code}: {r.text[:400]}")
    pid = r.json()["prompt_id"]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        h = requests.get(f"{url}/history/{pid}", timeout=30).json()
        if pid in h:
            entry = h[pid]
            st = entry.get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError(f"{w['id']} error: {json.dumps(st)[:500]}")
            imgs = entry.get("outputs", {}).get("9", {}).get("images", [])
            if imgs:
                info = imgs[0]
                v = requests.get(
                    f"{url}/view",
                    params={
                        "filename": info["filename"],
                        "subfolder": info.get("subfolder", ""),
                        "type": info.get("type", "output"),
                    },
                    timeout=60,
                )
                v.raise_for_status()
                return v.content, round(time.time() - t_s, 2), w["id"]
        time.sleep(0.3)
    raise TimeoutError(f"{w['id']} timed out after {timeout_s}s")


def main():
    endpoints = parse_endpoints()
    healthy = []
    for ep in endpoints:
        try:
            r = requests.get(f"{ep['url']}/system_stats", timeout=6)
            if r.status_code == 200:
                healthy.append(ep)
                print(f"[Hub] Healthy: {ep['id']} -> {ep['url']}", flush=True)
            else:
                print(f"[Hub] Unhealthy HTTP {r.status_code}: {ep['id']} -> {ep['url']}", flush=True)
        except Exception as e:
            print(f"[Hub] Unreachable: {ep['id']} -> {ep['url']} ({e})", flush=True)
    assert healthy, "No healthy ComfyUI workers reachable!"

    primary = healthy[0]
    pool: queue.Queue = queue.Queue()
    for ep in healthy:
        pool.put(ep)

    def dispatch(prompt: str, seed: int):
        w = pool.get()
        try:
            try:
                return gen_on(w, prompt, seed)
            except Exception as e:
                if w is not primary:
                    print(f"[Hub] {w['id']} failed ({e}), falling back to {primary['id']}", flush=True)
                    return gen_on(primary, prompt, seed)
                raise
        finally:
            pool.put(w)

    def _run_bench():
        t0 = time.time()
        res = []
        p_test = "editorial portrait of a white ceramic vase with eucalyptus on warm stone, soft natural morning light, 35mm grain"

        def _b(i):
            try:
                png, dt, wid = dispatch(p_test, 500 + i)
                res.append({"worker": wid, "sec": dt, "kb": len(png) // 1024})
            except Exception as e:
                res.append({"worker": "ERR", "err": repr(e)})

        ths = [threading.Thread(target=_b, args=(i,)) for i in range(len(healthy))]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        bench = {"workers": [w["id"] for w in healthy], "wall_sec": round(time.time() - t0, 2), "results": res}
        print(f"[Bench Parallel] {json.dumps(bench, ensure_ascii=False)}", flush=True)
        (WORK_ROOT / "cluster_bench.json").write_text(json.dumps(bench, indent=2))

    async_warmup = os.environ.get("MOSS_ASYNC_WARMUP", "0") == "1"
    if os.environ.get("MOSS_SKIP_BENCH", "0") != "1" and not async_warmup:
        _run_bench()

    counter = {"n": 0}
    lock = threading.Lock()
    boot_ts = time.time()
    last_ts = {"ts": time.time()}

    def _ui_gen(prompt, seed, lora_scale=1.0):
        last_ts["ts"] = time.time()
        if not prompt or not str(prompt).strip():
            raise gr.Error("请输入提示词")
        s_val = int(seed) if seed is not None else 42
        png_bytes, dt, wid = dispatch(str(prompt).strip(), s_val)
        with lock:
            counter["n"] += 1
            seq = counter["n"]
        last_ts["ts"] = time.time()
        img = Image.open(io.BytesIO(png_bytes))
        stats = json.dumps(
            {
                "engine": "comfyui-int8-convrot",
                "worker": wid,
                "workers": len(healthy),
                "width": WIDTH,
                "height": HEIGHT,
                "steps": STEPS,
                "seed": s_val,
                "elapsed_sec": dt,
                "generated": seq,
            },
            ensure_ascii=False,
            indent=2,
        )
        print(f"[gen #{seq}] worker={wid} seed={s_val} elapsed={dt}s ({len(png_bytes)//1024} KB)", flush=True)
        return img, stats

    with gr.Blocks(title=f"MOSS-Image INT8 × {len(healthy)} RTX 5060 Ti · 9:16") as demo:
        gr.Markdown(
            f"### MOSS-Image-SFT INT8 ConvRot · **{len(healthy)}× RTX 5060 Ti 16G 并行集群**（`{WIDTH}×{HEIGHT}` · `9:16` · `{STEPS}` 步 DMD）"
        )
        with gr.Row():
            with gr.Column():
                prompt_in = gr.Textbox(label="Prompt", lines=4, placeholder="输入提示词（支持中英文 / JSON 布局）...")
                seed_in = gr.Number(label="Seed", value=42, precision=0)
                scale_in = gr.Slider(label="LoRA 强度（已合并，留 1.0 即可）", minimum=0.0, maximum=1.2, value=1.0, step=0.05)
                btn = gr.Button("生成 768×1360 (9:16)", variant="primary")
            with gr.Column():
                img_out = gr.Image(label="Output (PNG 无损)", type="pil", format="png")
                info_out = gr.Code(label="Run Stats", language="json")
        btn.click(_ui_gen, inputs=[prompt_in, seed_in, scale_in], outputs=[img_out, info_out], api_name="_ui_gen")

    use_share = os.environ.get("MOSS_SHARE", "1") == "1"
    ts_ip = os.environ.get("MOSS_TAILSCALE_IP", "").strip()
    use_auth = use_share or len(MOSS_API_TOKEN) >= 1
    if use_share and not MOSS_API_TOKEN:
        raise SystemExit("ERROR: MOSS_SHARE=1 requires MOSS_API_TOKEN to prevent unauthorized public access!")
    auth_arg = (GRADIO_USER, MOSS_API_TOKEN) if (len(MOSS_API_TOKEN) >= 1) else None
    demo.queue(default_concurrency_limit=len(healthy))
    demo.launch(
        server_name="127.0.0.1",
        server_port=GRADIO_PORT,
        share=use_share,
        auth=auth_arg,
        prevent_thread_lock=True,
        quiet=False,
    )
    share_url = getattr(demo, "share_url", None)
    access_url = share_url if use_share else (f"http://{ts_ip}:{GRADIO_PORT}" if ts_ip else f"http://127.0.0.1:{GRADIO_PORT}")
    live = {
        "gradio_url": access_url,
        "mode": "share_auth" if use_share else "tailscale_private_no_auth",
        "api_name": "_ui_gen",
        "auth_user": GRADIO_USER if auth_arg else "",
        "workers": [w["id"] for w in healthy],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }
    (WORK_ROOT / "live_info.json").write_text(json.dumps(live, indent=2))
    print("=== CLUSTER GRADIO LIVE ===", flush=True)
    print(json.dumps(live, indent=2), flush=True)

    if os.environ.get("MOSS_SKIP_BENCH", "0") != "1" and async_warmup:
        print("[Hub] Starting background warmup so endpoint is reachable immediately...", flush=True)
        threading.Thread(target=_run_bench, daemon=True).start()

    while True:
        time.sleep(60)
        print(
            f"[hb] up={(time.time()-boot_ts)/60:.1f}m idle={(time.time()-last_ts['ts'])/60:.1f}m gen={counter['n']} url={access_url}",
            flush=True,
        )


if __name__ == "__main__":
    main()
