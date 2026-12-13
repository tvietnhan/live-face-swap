"""FastAPI + WebSocket Web UI backend for Live Face Swap (RTX 3050 GPU)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
MODELS_DIR = ROOT_DIR / "models"
WEB_DIR = SRC_DIR / "web"
TMP_DIR = ROOT_DIR / "tmp_web"
TMP_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from face_engine import FaceSwapEngine
from media_processor import process_video_file

app = FastAPI(title="Live Face Swap Web", version="1.0.0")

_engine: Optional[FaceSwapEngine] = None
_engine_lock = threading.Lock()
_video_jobs: Dict[str, Dict[str, Any]] = {}


def get_engine() -> FaceSwapEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = FaceSwapEngine(MODELS_DIR, use_gpu=True)
    return _engine


def _parse_det_size(size_val: Any) -> Tuple[int, int]:
    try:
        s = int(size_val)
        if s in (320, 480, 640):
            return (s, s)
    except (TypeError, ValueError):
        pass
    return (320, 320)


@app.on_event("startup")
def _startup() -> None:
    # Preload GPU models in background so HTTP server binds immediately
    threading.Thread(target=get_engine, daemon=True).start()


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = WEB_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/status")
def api_status() -> JSONResponse:
    ready = _engine is not None
    has_source = bool(_engine and _engine.source_latent is not None)
    thumb_b64 = None
    if _engine and _engine.source_preview is not None:
        ok, buf = cv2.imencode(".jpg", _engine.source_preview)
        if ok:
            thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    return JSONResponse(
        {
            "ready": ready,
            "device": _engine.active_device if _engine else "Đang nạp model GPU...",
            "has_source": has_source,
            "source_thumb": thumb_b64,
        }
    )


@app.post("/api/source")
async def api_set_source(file: UploadFile = File(...)) -> JSONResponse:
    data = await file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Không thể đọc file ảnh nguồn.")

    engine = get_engine()
    with _engine_lock:
        ok, msg = engine.set_source_image(img)

    if not ok:
        return JSONResponse({"ok": False, "message": msg}, status_code=400)

    thumb_b64 = None
    if engine.source_preview is not None:
        enc_ok, buf = cv2.imencode(".jpg", engine.source_preview)
        if enc_ok:
            thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    return JSONResponse({"ok": True, "message": msg, "source_thumb": thumb_b64})


@app.post("/api/swap-image")
async def api_swap_image(
    file: UploadFile = File(...),
    swap_all: bool = Form(False),
    sharpen: float = Form(0.25),
    color_match: float = Form(0.55),
    opacity: float = Form(1.0),
) -> Response:
    engine = get_engine()
    if engine.source_latent is None:
        raise HTTPException(status_code=400, detail="Vui lòng chọn ảnh khuôn mặt nguồn trước.")

    data = await file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Không thể đọc ảnh đích.")

    with _engine_lock:
        result, count = engine.swap_frame(
            img,
            det_size=(640, 640),
            swap_all_faces=swap_all,
            sharpen_amount=sharpen,
            color_match=color_match,
            opacity=opacity,
        )

    if count == 0:
        raise HTTPException(status_code=400, detail="Không tìm thấy khuôn mặt nào trong ảnh đích.")

    ok, buf = cv2.imencode(".png", result)
    if not ok:
        raise HTTPException(status_code=500, detail="Lỗi nén ảnh kết quả.")
    return Response(content=buf.tobytes(), media_type="image/png")


@app.post("/api/swap-video")
async def api_swap_video(
    file: UploadFile = File(...),
    det_size: int = Form(480),
    swap_all: bool = Form(False),
    sharpen: float = Form(0.25),
    color_match: float = Form(0.55),
    opacity: float = Form(1.0),
) -> JSONResponse:
    engine = get_engine()
    if engine.source_latent is None:
        raise HTTPException(status_code=400, detail="Vui lòng chọn ảnh khuôn mặt nguồn trước.")

    job_id = uuid.uuid4().hex[:12]
    ext = Path(file.filename or "video.mp4").suffix or ".mp4"
    in_path = TMP_DIR / f"{job_id}_in{ext}"
    out_path = TMP_DIR / f"{job_id}_out.mp4"

    with open(in_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)

    _video_jobs[job_id] = {
        "status": "processing",
        "current": 0,
        "total": 0,
        "message": "Đang bắt đầu xử lý video...",
        "out_path": str(out_path),
        "cancel": False,
    }

    parsed_det = _parse_det_size(det_size)

    def worker() -> None:
        job = _video_jobs[job_id]
        try:
            def on_prog(cur: int, tot: int) -> None:
                job["current"] = cur
                job["total"] = tot
                job["message"] = f"Đang xử lý: {cur}/{tot} frames"

            ok, msg = process_video_file(
                engine,
                in_path,
                out_path,
                det_size=parsed_det,
                swap_all_faces=swap_all,
                sharpen_amount=sharpen,
                color_match=color_match,
                opacity=opacity,
                progress_cb=on_prog,
                cancel_check=lambda: bool(job["cancel"]),
            )
            job["status"] = "done" if ok else "error"
            job["message"] = msg
        except Exception as exc:
            job["status"] = "error"
            job["message"] = f"Lỗi xử lý video: {exc}"
        finally:
            in_path.unlink(missing_ok=True)

    threading.Thread(target=worker, daemon=True).start()
    return JSONResponse({"job_id": job_id})


@app.get("/api/video-status/{job_id}")
def api_video_status(job_id: str) -> JSONResponse:
    job = _video_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ video.")
    return JSONResponse(
        {
            "status": job["status"],
            "current": job["current"],
            "total": job["total"],
            "message": job["message"],
        }
    )


@app.post("/api/video-cancel/{job_id}")
def api_video_cancel(job_id: str) -> JSONResponse:
    job = _video_jobs.get(job_id)
    if job:
        job["cancel"] = True
    return JSONResponse({"ok": True})


@app.get("/api/video-download/{job_id}")
def api_video_download(job_id: str) -> FileResponse:
    job = _video_jobs.get(job_id)
    if not job or job["status"] != "done":
        raise HTTPException(status_code=404, detail="Video chưa sẵn sàng.")
    out_path = Path(job["out_path"])
    if not out_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy file kết quả.")
    return FileResponse(out_path, media_type="video/mp4", filename="face_swapped.mp4")


@app.websocket("/ws/webcam")
async def ws_webcam(websocket: WebSocket) -> None:
    await websocket.accept()
    cfg = {
        "det_size": (320, 320),
        "swap_all": False,
        "sharpen": 0.25,
        "color_match": 0.55,
        "opacity": 1.0,
        "mirror": True,
    }
    engine = get_engine()
    fps_smooth = 0.0

    def process_bytes(raw: bytes) -> Tuple[Optional[bytes], Dict[str, Any]]:
        t0 = time.perf_counter()
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return None, {}
        if cfg["mirror"]:
            frame = cv2.flip(frame, 1)

        with _engine_lock:
            swapped, faces_count = engine.swap_frame(
                frame,
                det_size=cfg["det_size"],
                swap_all_faces=cfg["swap_all"],
                sharpen_amount=cfg["sharpen"],
                color_match=cfg["color_match"],
                opacity=cfg["opacity"],
            )

        ok, buf = cv2.imencode(".jpg", swapped, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None, {}
        dt = time.perf_counter() - t0
        return buf.tobytes(), {"dt": dt, "faces": faces_count}

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if "text" in msg and msg["text"]:
                try:
                    data = json.loads(msg["text"])
                    if data.get("type") == "config":
                        cfg["det_size"] = _parse_det_size(data.get("det_size"))
                        cfg["swap_all"] = bool(data.get("swap_all", False))
                        cfg["sharpen"] = float(data.get("sharpen", 0.25))
                        cfg["color_match"] = float(data.get("color_match", 0.55))
                        cfg["opacity"] = float(data.get("opacity", 1.0))
                        cfg["mirror"] = bool(data.get("mirror", True))
                except Exception:
                    pass
                continue

            raw = msg.get("bytes")
            if not raw:
                continue

            out_bytes, meta = await asyncio.to_thread(process_bytes, raw)
            if out_bytes is None:
                continue

            dt = meta["dt"]
            inst_fps = 1.0 / max(dt, 1e-5)
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "stats",
                        "fps": round(fps_smooth, 1),
                        "latency": round(dt * 1000),
                        "faces": meta["faces"],
                    }
                )
            )
            await websocket.send_bytes(out_bytes)
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/rtsp")
async def ws_rtsp(websocket: WebSocket) -> None:
    await websocket.accept()
    cfg = {
        "det_size": (320, 320),
        "swap_all": False,
        "sharpen": 0.25,
        "color_match": 0.55,
        "opacity": 1.0,
        "mirror": False,
    }
    engine = get_engine()
    stop_flag = threading.Event()
    frame_lock = threading.Lock()
    latest_raw: Dict[str, Optional[np.ndarray]] = {"frame": None}
    new_frame_ev = threading.Event()
    cap_holder: Dict[str, Optional[cv2.VideoCapture]] = {"cap": None}

    async def listen_controls() -> None:
        try:
            while not stop_flag.is_set():
                text = await websocket.receive_text()
                data = json.loads(text)
                if data.get("type") == "config":
                    cfg["det_size"] = _parse_det_size(data.get("det_size"))
                    cfg["swap_all"] = bool(data.get("swap_all", False))
                    cfg["sharpen"] = float(data.get("sharpen", 0.25))
                    cfg["color_match"] = float(data.get("color_match", 0.55))
                    cfg["opacity"] = float(data.get("opacity", 1.0))
                    cfg["mirror"] = bool(data.get("mirror", False))
                elif data.get("type") == "stop":
                    stop_flag.set()
                    break
        except Exception:
            stop_flag.set()

    try:
        init_msg = json.loads(await websocket.receive_text())
        rtsp_url = str(init_msg.get("url", "")).strip()
        if not rtsp_url:
            await websocket.send_text(json.dumps({"type": "error", "message": "Thiếu RTSP URL."}))
            return

        if "config" in init_msg:
            c = init_msg["config"]
            cfg["det_size"] = _parse_det_size(c.get("det_size"))
            cfg["swap_all"] = bool(c.get("swap_all", False))
            cfg["sharpen"] = float(c.get("sharpen", 0.25))
            cfg["color_match"] = float(c.get("color_match", 0.55))
            cfg["opacity"] = float(c.get("opacity", 1.0))
            cfg["mirror"] = bool(c.get("mirror", False))

        def open_rtsp() -> Optional[cv2.VideoCapture]:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
            cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap = cv2.VideoCapture(rtsp_url)
            if not cap.isOpened():
                return None
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap

        cap = await asyncio.to_thread(open_rtsp)
        if cap is None:
            await websocket.send_text(json.dumps({"type": "error", "message": f"Không thể kết nối RTSP: {rtsp_url}"}))
            return

        cap_holder["cap"] = cap
        await websocket.send_text(json.dumps({"type": "connected", "message": f"Đã kết nối RTSP: {rtsp_url}"}))

        def reader() -> None:
            fail_count = 0
            while not stop_flag.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    fail_count += 1
                    if fail_count >= 60:
                        stop_flag.set()
                        new_frame_ev.set()
                        break
                    time.sleep(0.02)
                    continue
                fail_count = 0
                with frame_lock:
                    latest_raw["frame"] = frame
                new_frame_ev.set()

        threading.Thread(target=reader, daemon=True).start()
        ctrl_task = asyncio.create_task(listen_controls())

        fps_smooth = 0.0
        while not stop_flag.is_set():
            got = await asyncio.to_thread(new_frame_ev.wait, 0.1)
            if not got:
                continue
            new_frame_ev.clear()
            with frame_lock:
                frame = latest_raw["frame"]
                latest_raw["frame"] = None
            if frame is None:
                continue

            def run_swap(f: np.ndarray) -> Tuple[Optional[bytes], float, int]:
                t0 = time.perf_counter()
                if cfg["mirror"]:
                    f = cv2.flip(f, 1)
                with _engine_lock:
                    swapped, faces_count = engine.swap_frame(
                        f,
                        det_size=cfg["det_size"],
                        swap_all_faces=cfg["swap_all"],
                        sharpen_amount=cfg["sharpen"],
                        color_match=cfg["color_match"],
                        opacity=cfg["opacity"],
                    )
                ok, buf = cv2.imencode(".jpg", swapped, [cv2.IMWRITE_JPEG_QUALITY, 85])
                return (buf.tobytes() if ok else None), (time.perf_counter() - t0), faces_count

            out_bytes, dt, faces_count = await asyncio.to_thread(run_swap, frame)
            if out_bytes is None:
                continue

            inst_fps = 1.0 / max(dt, 1e-5)
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "stats",
                        "fps": round(fps_smooth, 1),
                        "latency": round(dt * 1000),
                        "faces": faces_count,
                    }
                )
            )
            await websocket.send_bytes(out_bytes)

        ctrl_task.cancel()
    except WebSocketDisconnect:
        pass
    finally:
        stop_flag.set()
        new_frame_ev.set()
        if cap_holder["cap"] is not None:
            cap_holder["cap"].release()
