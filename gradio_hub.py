#!/usr/bin/env python3
"""MOSS-Image-SFT INT8 ConvRot · 100% RAM-Only Zero-Disk Preview-First Hub.

Privacy & Traffic Architecture:
- ZERO user images and ZERO user prompts are written to container disk (SSD/overlay).
- ComfyUI outputs transiently to RAM tmpfs (/dev/shm) and each PNG is immediately
  unlinked (~10ms lifetime) right after being read into Python process RAM; ComfyUI's
  own prompt history entry is also deleted right away.
- All lossless originals (768x1360 PNG, ~1.1 MB) and lightweight WebP previews
  (432px wide, ~25-45 KB) plus metadata live strictly in Python process RAM
  (OrderedDict with automatic oldest-first eviction at MOSS_RAM_GALLERY_MB, default 512 MB).
- Container stop / restart / POST /api/moss/clear wipes all images from RAM instantly.
- Same port (:7860) serves:
    GET    /api/moss/history?limit=120 -> newest-first RAM preview gallery index
    GET    /api/moss/preview/{id}      -> lightweight WebP/JPEG preview straight from RAM
    GET    /api/moss/original/{id}     -> lossless original PNG straight from RAM (on-demand!)
    DELETE /api/moss/item/{id}         -> delete single item from RAM
    POST   /api/moss/clear             -> wipe entire RAM gallery immediately
    POST   /gradio_api/call/_ui_gen    -> 100% compatible with MOSS Studio Android v1.5+
"""
import io
import json
import os
import queue
import re
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

# Ensure Gradio's internal temp dir stays in RAM tmpfs (/dev/shm) before importing gradio!
_SHM_GRADIO_DIR = Path("/dev/shm/moss_gradio_tmp")
if "GRADIO_TEMP_DIR" not in os.environ and os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
    _SHM_GRADIO_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["GRADIO_TEMP_DIR"] = str(_SHM_GRADIO_DIR)

import gradio as gr
import requests
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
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
GALLERY_MAX_ITEMS = int(os.environ.get("MOSS_GALLERY_MAX", "500"))
RAM_GALLERY_LIMIT_MB = max(32, int(os.environ.get("MOSS_RAM_GALLERY_MB", "512")))
RAM_GALLERY_LIMIT_BYTES = RAM_GALLERY_LIMIT_MB * 1024 * 1024

DIFF_NAME = "moss_image_sft_8stepdmd_int8_convrot.safetensors"
CLIP_NAME = "qwen3.5_9b_int8_convrot.safetensors"
VAE_NAME = "flux2-vae_small.safetensors"
RAW_ENDPOINTS = os.environ.get("COMFY_ENDPOINTS", "gpu0=http://127.0.0.1:8188")
RAW_OUT_DIRS = os.environ.get("MOSS_COMFY_OUT_DIRS", "")

ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


def _parse_out_dirs() -> dict[str, Path]:
    res: dict[str, Path] = {}
    for part in RAW_OUT_DIRS.split(","):
        part = part.strip()
        if "=" in part:
            wid, p = part.split("=", 1)
            res[wid.strip()] = Path(p.strip())
    return res


COMFY_OUT_DIRS = _parse_out_dirs()


class RamGallery:
    """Thread-safe 100% in-memory gallery (zero disk writes, FIFO eviction by RAM budget)."""

    def __init__(self, max_bytes: int, max_items: int) -> None:
        self._lock = threading.Lock()
        self._items: OrderedDict[str, dict] = OrderedDict()
        self._total_bytes = 0
        self._max_bytes = max_bytes
        self._max_items = max_items

    def add(
        self,
        png_bytes: bytes,
        prompt: str,
        seed: int,
        elapsed_sec: float,
        worker_id: str,
    ) -> tuple[Image.Image, dict]:
        img_id = f"{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{uuid.uuid4().hex[:6]}"
        im = Image.open(io.BytesIO(png_bytes))
        orig_w, orig_h = im.size
        if orig_w > PREVIEW_MAX_WIDTH:
            new_h = max(1, int(round(orig_h * (PREVIEW_MAX_WIDTH / orig_w))))
            lanczos = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
            prev_im = im.resize((PREVIEW_MAX_WIDTH, new_h), lanczos).convert("RGB")
        else:
            prev_im = im.convert("RGB")

        buf = io.BytesIO()
        try:
            prev_im.save(buf, format="WEBP", quality=PREVIEW_QUALITY, method=4)
            prev_ext = "webp"
            prev_mime = "image/webp"
        except Exception:
            buf = io.BytesIO()
            prev_im.save(buf, format="JPEG", quality=PREVIEW_QUALITY, optimize=True)
            prev_ext = "jpg"
            prev_mime = "image/jpeg"
        prev_bytes = buf.getvalue()

        orig_kb = max(1, len(png_bytes) // 1024)
        prev_kb = max(1, len(prev_bytes) // 1024)
        entry_bytes = len(png_bytes) + len(prev_bytes)

        meta = {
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
        record = {
            "meta": meta,
            "orig_bytes": png_bytes,
            "prev_bytes": prev_bytes,
            "prev_mime": prev_mime,
            "size_bytes": entry_bytes,
        }

        with self._lock:
            self._items[img_id] = record
            self._items.move_to_end(img_id, last=False)  # newest first
            self._total_bytes += entry_bytes
            while len(self._items) > 1 and (
                len(self._items) > self._max_items or self._total_bytes > self._max_bytes
            ):
                _, dropped = self._items.popitem(last=True)  # evict oldest
                self._total_bytes -= dropped["size_bytes"]

        return prev_im, meta

    def list_meta(self, limit: int) -> tuple[list[dict], float]:
        with self._lock:
            out = [rec["meta"] for _, rec in list(self._items.items())[:limit]]
            ram_mb = round(self._total_bytes / (1024 * 1024), 2)
        return out, ram_mb

    def get_preview(self, img_id: str) -> tuple[bytes, str] | None:
        with self._lock:
            rec = self._items.get(img_id)
            if rec is None:
                return None
            return rec["prev_bytes"], rec["prev_mime"]

    def get_original(self, img_id: str) -> bytes | None:
        with self._lock:
            rec = self._items.get(img_id)
            return None if rec is None else rec["orig_bytes"]

    def delete(self, img_id: str) -> bool:
        with self._lock:
            rec = self._items.pop(img_id, None)
            if rec is None:
                return False
            self._total_bytes = max(0, self._total_bytes - rec["size_bytes"])
            return True

    def clear(self) -> int:
        with self._lock:
            n = len(self._items)
            self._items.clear()
            self._total_bytes = 0
            return n

    def stats(self) -> tuple[int, float]:
        with self._lock:
            return len(self._items), round(self._total_bytes / (1024 * 1024), 2)


def _sweep_gradio_shm_loop() -> None:
    """Keep /dev/shm Gradio preview cache tiny by removing files older than 60s."""
    gdir_env = os.environ.get("GRADIO_TEMP_DIR", "")
    if not gdir_env:
        return
    gdir = Path(gdir_env)
    while True:
        time.sleep(30)
        try:
            if not gdir.is_dir():
                continue
            cutoff = time.time() - 60
            for p in gdir.rglob("*"):
                if p.is_file():
                    try:
                        if p.stat().st_mtime < cutoff:
                            p.unlink(missing_ok=True)
                    except OSError:
                        pass
        except Exception:
            pass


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
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "moss_ram"}},
    }


def _cleanup_comfy_transient(worker_id: str, url: str, pid: str, imgs: list[dict]) -> None:
    """Immediately delete transient ComfyUI PNG in /dev/shm and purge ComfyUI prompt history."""
    out_dir = COMFY_OUT_DIRS.get(worker_id)
    if out_dir is not None:
        base_resolved = out_dir.resolve()
        for info in imgs:
            fname = info.get("filename", "")
            sub = info.get("subfolder", "")
            if not fname:
                continue
            try:
                target = (out_dir / sub / fname).resolve() if sub else (out_dir / fname).resolve()
                if str(target).startswith(str(base_resolved)):
                    target.unlink(missing_ok=True)
            except Exception:
                pass
    try:
        requests.post(f"{url}/history", json={"delete": [pid]}, timeout=5)
    except Exception:
        pass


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
                _cleanup_comfy_transient(w["id"], url, pid, [])
                raise RuntimeError(f"{w['id']} error: {json.dumps(st)[:500]}")
            imgs = entry.get("outputs", {}).get("9", {}).get("images", [])
            if imgs:
                info = imgs[0]
                try:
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
                    png_bytes = v.content
                finally:
                    _cleanup_comfy_transient(w["id"], url, pid, imgs)
                return png_bytes, round(time.time() - t_s, 2), w["id"]
        time.sleep(0.25)
    raise TimeoutError(f"{w['id']} timed out after {timeout_s}s")


def register_moss_routes(app: FastAPI, gallery: RamGallery, require_auth: bool) -> None:
    def _check_auth(request: Request, authorization: str | None) -> None:
        if not require_auth:
            return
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
        items, ram_mb = gallery.list_meta(lim)
        return JSONResponse(
            {
                "count": len(items),
                "storage": "ram_only",
                "ram_mb": ram_mb,
                "ram_limit_mb": RAM_GALLERY_LIMIT_MB,
                "items": items,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/moss/preview/{image_id}")
    def api_preview(image_id: str, request: Request, authorization: str | None = Header(default=None)):
        _check_auth(request, authorization)
        if not ID_RE.match(image_id):
            raise HTTPException(status_code=400, detail="Invalid image_id")
        res = gallery.get_preview(image_id)
        if res is None:
            raise HTTPException(status_code=404, detail="Preview not found in RAM")
        prev_bytes, prev_mime = res
        return Response(
            content=prev_bytes,
            media_type=prev_mime,
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/moss/original/{image_id}")
    def api_original(image_id: str, request: Request, authorization: str | None = Header(default=None)):
        _check_auth(request, authorization)
        if not ID_RE.match(image_id):
            raise HTTPException(status_code=400, detail="Invalid image_id")
        orig_bytes = gallery.get_original(image_id)
        if orig_bytes is None:
            raise HTTPException(status_code=404, detail="Original PNG not found in RAM")
        return Response(
            content=orig_bytes,
            media_type="image/png",
            headers={
                "Content-Disposition": f'attachment; filename="MOSS_{image_id}.png"',
                "Cache-Control": "no-store",
            },
        )

    @app.delete("/api/moss/item/{image_id}")
    def api_delete(image_id: str, request: Request, authorization: str | None = Header(default=None)):
        _check_auth(request, authorization)
        if not ID_RE.match(image_id):
            raise HTTPException(status_code=400, detail="Invalid image_id")
        removed = gallery.delete(image_id)
        return JSONResponse({"ok": True, "deleted": image_id, "existed": removed})

    @app.post("/api/moss/clear")
    def api_clear(request: Request, authorization: str | None = Header(default=None)):
        _check_auth(request, authorization)
        wiped = gallery.clear()
        return JSONResponse({"ok": True, "wiped": wiped, "storage": "ram_only"})


def main():
    gallery = RamGallery(max_bytes=RAM_GALLERY_LIMIT_BYTES, max_items=GALLERY_MAX_ITEMS)
    threading.Thread(target=_sweep_gradio_shm_loop, daemon=True).start()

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
        prev_im, entry = gallery.add(png_bytes, p_str, s_val, dt, wid)
        with lock:
            counter["n"] += 1
            seq = counter["n"]
        last_ts["ts"] = time.time()
        cnt, ram_mb = gallery.stats()
        stats = json.dumps(
            {
                "engine": "comfyui-int8-convrot",
                "storage": "ram_only",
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
                "ram_items": cnt,
                "ram_mb": ram_mb,
            },
            ensure_ascii=False,
            indent=2,
        )
        # Never log user prompts to stdout or disk!
        print(
            f"[gen #{seq}] id={entry['id']} worker={wid} seed={s_val} "
            f"elapsed={dt}s prev={entry['preview_kb']}KB orig={entry['original_kb']}KB "
            f"ram={ram_mb}/{RAM_GALLERY_LIMIT_MB}MB ({cnt} items)",
            flush=True,
        )
        return prev_im, stats

    with gr.Blocks(title=f"MOSS-Image INT8 × {len(healthy)} GPU · RAM-Only Privacy Hub") as demo:
        gr.Markdown(
            f"### MOSS-Image-SFT INT8 ConvRot · **{len(healthy)} GPU**（`{WIDTH}×{HEIGHT}` · **纯内存零落盘**，原图按需下载）"
        )
        with gr.Row():
            with gr.Column():
                prompt_in = gr.Textbox(label="Prompt", lines=4, placeholder="输入提示词（支持中英文 / JSON 布局）...")
                seed_in = gr.Number(label="Seed", value=42, precision=0)
                scale_in = gr.Slider(label="LoRA 强度（已合并，留 1.0 即可）", minimum=0.0, maximum=1.2, value=1.0, step=0.05)
                btn = gr.Button("生成 768×1360 (9:16)", variant="primary")
            with gr.Column():
                img_out = gr.Image(label="轻量预览图（纯内存托管，零落盘）", type="pil")
                info_out = gr.Code(label="Run Stats", language="json")
        btn.click(_ui_gen, inputs=[prompt_in, seed_in, scale_in], outputs=[img_out, info_out], api_name="_ui_gen")

    use_share = os.environ.get("MOSS_SHARE", "1") == "1"
    ts_ip = os.environ.get("MOSS_TAILSCALE_IP", "").strip()
    if use_share and not MOSS_API_TOKEN:
        raise SystemExit("ERROR: MOSS_SHARE=1 requires MOSS_API_TOKEN to prevent unauthorized public access!")
    auth_arg = (GRADIO_USER, MOSS_API_TOKEN) if (len(MOSS_API_TOKEN) >= 1) else None
    demo.queue(default_concurrency_limit=len(healthy))

    if not use_share:
        app = FastAPI(title="MOSS Studio RAM-Only Privacy Hub")
        register_moss_routes(app, gallery, require_auth=bool(auth_arg))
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
            register_moss_routes(demo.app, gallery, require_auth=True)
        access_url = getattr(demo, "share_url", None)

    live = {
        "gradio_url": access_url,
        "mode": "share_auth" if use_share else "tailscale_private_no_auth",
        "storage": "ram_only_zero_disk",
        "ram_limit_mb": RAM_GALLERY_LIMIT_MB,
        "gallery_api": f"{access_url}/api/moss/history",
        "api_name": "_ui_gen",
        "auth_user": GRADIO_USER if auth_arg else "",
        "workers": [w["id"] for w in healthy],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }
    (WORK_ROOT / "live_info.json").write_text(json.dumps(live, indent=2))
    print("=== CLUSTER GRADIO LIVE (RAM-ONLY ZERO-DISK) ===", flush=True)
    print(json.dumps(live, indent=2), flush=True)

    if os.environ.get("MOSS_SKIP_BENCH", "0") != "1" and async_warmup:
        print("[Hub] Starting background warmup so endpoint is reachable immediately...", flush=True)
        threading.Thread(target=_run_bench, daemon=True).start()

    while True:
        time.sleep(60)
        cnt, ram_mb = gallery.stats()
        print(
            f"[hb] up={(time.time()-boot_ts)/60:.1f}m idle={(time.time()-last_ts['ts'])/60:.1f}m "
            f"gen={counter['n']} ram_gallery={cnt} ({ram_mb}/{RAM_GALLERY_LIMIT_MB}MB) url={access_url}",
            flush=True,
        )


if __name__ == "__main__":
    main()
