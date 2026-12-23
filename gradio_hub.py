#!/usr/bin/env python3
"""MOSS-Image-SFT INT8 ConvRot · Preview-First Gradio + FastAPI Gallery Hub.

Key design (zero original PNG transfer until user explicitly taps Download):
- ComfyUI generates lossless 768x1360 PNG (~1.1 MB) -> saved ONLY on server at gallery/originals/<id>.png.
- Server generates lightweight WebP preview (432px wide, ~25-45 KB, -96% traffic) -> returned by _ui_gen.
- Same port (:7860) serves:
    GET  /api/moss/history?limit=120  -> newest-first remote preview gallery index
    GET  /api/moss/preview/{id}       -> lightweight WebP/JPEG preview (~30 KB)
    GET  /api/moss/original/{id}      -> lossless original PNG (~1.1 MB, on-demand only!)
    DELETE /api/moss/item/{id}        -> optional delete from server gallery
    POST /gradio_api/call/_ui_gen     -> 100% compatible with moss-studio-android
"""
import io
import json
import os
import queue
import re
import threading
import time
import uuid
from pathlib import Path

import gradio as gr
import requests
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

WIDTH = int(os.environ.get("MOSS_WIDTH", "768"))
HEIGHT = int(os.environ.get("MOSS_HEIGHT", "1360"))
STEPS = int(os.environ.get("MOSS_STEPS", "8"))
GRADIO_PORT = int(os.environ.get("MOSS_GRADIO_PORT", "7860"))
GRADIO_USER = os.environ.get("MOSS_GRADIO_USER", "moss")
MOSS_API_TOKEN = os.environ.get("MOSS_API_TOKEN", "").strip()
WORK_ROOT = Path(os.environ.get("MOSS_WORK_ROOT", "/workspace/moss_int8"))
PREVIEW_MAX_WIDTH = int(os.environ.get("MOSS_PREVIEW_WIDTH", "432"))
PREVIEW_QUALITY = int(os.environ.get("MOSS_PREVIEW_QUALITY", "82"))
GALLERY_MAX_ITEMS = int(os.environ.get("MOSS_GALLERY_MAX", "400"))

GALLERY_DIR = WORK_ROOT / "gallery"
ORIG_DIR = GALLERY_DIR / "originals"
PREV_DIR = GALLERY_DIR / "previews"
INDEX_PATH = GALLERY_DIR / "index.json"

DIFF_NAME = "moss_image_sft_8stepdmd_int8_convrot.safetensors"
CLIP_NAME = "qwen3.5_9b_int8_convrot.safetensors"
VAE_NAME = "flux2-vae_small.safetensors"
RAW_ENDPOINTS = os.environ.get("COMFY_ENDPOINTS", "gpu0=http://127.0.0.1:8188")

ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")
gallery_lock = threading.Lock()


def _init_gallery() -> list[dict]:
    ORIG_DIR.mkdir(parents=True, exist_ok=True)
    PREV_DIR.mkdir(parents=True, exist_ok=True)
    if INDEX_PATH.is_file():
        try:
            data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []


def _save_index(items: list[dict]) -> None:
    tmp = INDEX_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(INDEX_PATH)


def _store_gallery_item(
    png_bytes: bytes,
    prompt: str,
    seed: int,
    elapsed_sec: float,
    worker_id: str,
    gallery_items: list[dict],
) -> tuple[Path, dict]:
    img_id = f"{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{uuid.uuid4().hex[:6]}"
    orig_path = ORIG_DIR / f"{img_id}.png"
    orig_path.write_bytes(png_bytes)

    im = Image.open(io.BytesIO(png_bytes))
    orig_w, orig_h = im.size
    if orig_w > PREVIEW_MAX_WIDTH:
        new_h = max(1, int(round(orig_h * (PREVIEW_MAX_WIDTH / orig_w))))
        prev_im = im.resize((PREVIEW_MAX_WIDTH, new_h), Image.Resampling.LANCZOS)
    else:
        prev_im = im

    # Prefer crisp WebP preview (~25-40 KB), fallback to JPEG
    try:
        prev_path = PREV_DIR / f"{img_id}.webp"
        prev_im.convert("RGB").save(prev_path, format="WEBP", quality=PREVIEW_QUALITY, method=4)
        prev_ext = "webp"
    except Exception:
        prev_path = PREV_DIR / f"{img_id}.jpg"
        prev_im.convert("RGB").save(prev_path, format="JPEG", quality=PREVIEW_QUALITY, optimize=True)
        prev_ext = "jpg"

    orig_kb = max(1, len(png_bytes) // 1024)
    prev_kb = max(1, prev_path.stat().st_size // 1024)
    entry = {
        "id": img_id,
        "prompt": prompt,
        "seed": int(seed),
        "width": orig_w,
        "height": orig_h,
        "elapsed_sec": elapsed_sec,
        "worker": worker_id,
        "created_at": int(time.time()),
        "preview_ext": prev_ext,
        "preview_kb": prev_kb,
        "original_kb": orig_kb,
        "preview_url": f"/api/moss/preview/{img_id}",
        "original_url": f"/api/moss/original/{img_id}",
    }

    with gallery_lock:
        gallery_items.insert(0, entry)
        if len(gallery_items) > GALLERY_MAX_ITEMS:
            dropped = gallery_items[GALLERY_MAX_ITEMS:]
            del gallery_items[GALLERY_MAX_ITEMS:]
            for old in dropped:
                oid = old.get("id", "")
                if ID_RE.match(oid):
                    (ORIG_DIR / f"{oid}.png").unlink(missing_ok=True)
                    (PREV_DIR / f"{oid}.webp").unlink(missing_ok=True)
                    (PREV_DIR / f"{oid}.jpg").unlink(missing_ok=True)
        _save_index(gallery_items)

    return prev_path, entry


def parse_endpoints():
    res = []
    for i, part in enumerate(RAW_ENDPOINTS.split(",")):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            wid, url = part.split("=", 1)
        else:
            wid, url = f"gpu{i}", part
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
        time.sleep(0.25)
    raise TimeoutError(f"{w['id']} timed out after {timeout_s}s")


def register_moss_routes(app: FastAPI, gallery_items: list[dict], require_auth: bool) -> None:
    def _check_auth(request: Request, authorization: str | None) -> None:
        if not require_auth:
            return
        # Allow Bearer token OR valid Gradio session cookie
        if authorization and authorization == f"Bearer {MOSS_API_TOKEN}":
            return
        for cname in request.cookies.keys():
            if cname.startswith("access-token"):
                return
        raise HTTPException(status_code=401, detail="Unauthorized")

    @app.get("/api/moss/history")
    def api_history(request: Request, limit: int = 120, authorization: str | None = Header(default=None)):
        _check_auth(request, authorization)
        lim = max(1, min(limit, GALLERY_MAX_ITEMS))
        with gallery_lock:
            out = list(gallery_items[:lim])
        return JSONResponse({"count": len(out), "items": out})

    @app.get("/api/moss/preview/{image_id}")
    def api_preview(image_id: str, request: Request, authorization: str | None = Header(default=None)):
        _check_auth(request, authorization)
        if not ID_RE.match(image_id):
            raise HTTPException(status_code=400, detail="Invalid image_id")
        for ext, mime in (("webp", "image/webp"), ("jpg", "image/jpeg")):
            p = PREV_DIR / f"{image_id}.{ext}"
            if p.is_file():
                return FileResponse(p, media_type=mime, headers={"Cache-Control": "public, max-age=86400"})
        raise HTTPException(status_code=404, detail="Preview not found")

    @app.get("/api/moss/original/{image_id}")
    def api_original(image_id: str, request: Request, authorization: str | None = Header(default=None)):
        _check_auth(request, authorization)
        if not ID_RE.match(image_id):
            raise HTTPException(status_code=400, detail="Invalid image_id")
        p = ORIG_DIR / f"{image_id}.png"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="Original PNG not found")
        return FileResponse(
            p,
            media_type="image/png",
            filename=f"MOSS_{image_id}.png",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.delete("/api/moss/item/{image_id}")
    def api_delete(image_id: str, request: Request, authorization: str | None = Header(default=None)):
        _check_auth(request, authorization)
        if not ID_RE.match(image_id):
            raise HTTPException(status_code=400, detail="Invalid image_id")
        with gallery_lock:
            gallery_items[:] = [x for x in gallery_items if x.get("id") != image_id]
            _save_index(gallery_items)
        (ORIG_DIR / f"{image_id}.png").unlink(missing_ok=True)
        (PREV_DIR / f"{image_id}.webp").unlink(missing_ok=True)
        (PREV_DIR / f"{image_id}.jpg").unlink(missing_ok=True)
        return JSONResponse({"ok": True, "deleted": image_id})


def main():
    gallery_items = _init_gallery()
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
        p_str = str(prompt).strip()
        s_val = int(seed) if seed is not None else 42
        png_bytes, dt, wid = dispatch(p_str, s_val)
        prev_path, entry = _store_gallery_item(png_bytes, p_str, s_val, dt, wid, gallery_items)
        with lock:
            counter["n"] += 1
            seq = counter["n"]
        last_ts["ts"] = time.time()
        stats = json.dumps(
            {
                "engine": "comfyui-int8-convrot",
                "worker": wid,
                "workers": len(healthy),
                "image_id": entry["id"],
                "width": entry["width"],
                "height": entry["height"],
                "steps": STEPS,
                "seed": s_val,
                "elapsed_sec": dt,
                "generated": seq,
                "preview_url": entry["preview_url"],
                "original_url": entry["original_url"],
                "preview_kb": entry["preview_kb"],
                "original_kb": entry["original_kb"],
            },
            ensure_ascii=False,
            indent=2,
        )
        print(
            f"[gen #{seq}] id={entry['id']} worker={wid} seed={s_val} "
            f"elapsed={dt}s prev={entry['preview_kb']}KB orig={entry['original_kb']}KB",
            flush=True,
        )
        return str(prev_path), stats

    with gr.Blocks(title=f"MOSS-Image INT8 × {len(healthy)} GPU · Preview-First") as demo:
        gr.Markdown(
            f"### MOSS-Image-SFT INT8 ConvRot · **{len(healthy)} GPU**（`{WIDTH}×{HEIGHT}` · 预览先行，原图云端按需下载）"
        )
        with gr.Row():
            with gr.Column():
                prompt_in = gr.Textbox(label="Prompt", lines=4, placeholder="输入提示词（支持中英文 / JSON 布局）...")
                seed_in = gr.Number(label="Seed", value=42, precision=0)
                scale_in = gr.Slider(label="LoRA 强度（已合并，留 1.0 即可）", minimum=0.0, maximum=1.2, value=1.0, step=0.05)
                btn = gr.Button("生成 768×1360 (9:16)", variant="primary")
            with gr.Column():
                img_out = gr.Image(label="轻量预览图（原图存在云端按需拉取）", type="filepath")
                info_out = gr.Code(label="Run Stats", language="json")
        btn.click(_ui_gen, inputs=[prompt_in, seed_in, scale_in], outputs=[img_out, info_out], api_name="_ui_gen")

    use_share = os.environ.get("MOSS_SHARE", "1") == "1"
    ts_ip = os.environ.get("MOSS_TAILSCALE_IP", "").strip()
    if use_share and not MOSS_API_TOKEN:
        raise SystemExit("ERROR: MOSS_SHARE=1 requires MOSS_API_TOKEN to prevent unauthorized public access!")
    auth_arg = (GRADIO_USER, MOSS_API_TOKEN) if (len(MOSS_API_TOKEN) >= 1) else None
    demo.queue(default_concurrency_limit=len(healthy))

    if not use_share:
        # Tailscale private mode: mount Gradio onto FastAPI with /api/moss/* on the same :7860 port!
        app = FastAPI(title="MOSS Studio Preview-First Hub")
        register_moss_routes(app, gallery_items, require_auth=bool(auth_arg))
        app = gr.mount_gradio_app(app, demo, path="/", auth=auth_arg)
        config = uvicorn.Config(app, host="127.0.0.1", port=GRADIO_PORT, log_level="warning")
        server = uvicorn.Server(config)
        threading.Thread(target=server.run, daemon=True).start()
        for _ in range(60):
            try:
                if requests.get(f"http://127.0.0.1:{GRADIO_PORT}/api/moss/history?limit=1", timeout=2).status_code in (200, 401):
                    break
            except Exception:
                pass
            time.sleep(0.5)
        access_url = f"http://{ts_ip}:{GRADIO_PORT}" if ts_ip else f"http://127.0.0.1:{GRADIO_PORT}"
    else:
        demo.launch(
            server_name="127.0.0.1",
            server_port=GRADIO_PORT,
            share=True,
            auth=auth_arg,
            prevent_thread_lock=True,
            quiet=False,
        )
        if getattr(demo, "app", None) is not None:
            register_moss_routes(demo.app, gallery_items, require_auth=True)
        access_url = getattr(demo, "share_url", None)

    live = {
        "gradio_url": access_url,
        "mode": "share_auth" if use_share else "tailscale_private_no_auth",
        "gallery_api": f"{access_url}/api/moss/history",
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
            f"[hb] up={(time.time()-boot_ts)/60:.1f}m idle={(time.time()-last_ts['ts'])/60:.1f}m "
            f"gen={counter['n']} gallery={len(gallery_items)} url={access_url}",
            flush=True,
        )


if __name__ == "__main__":
    main()
