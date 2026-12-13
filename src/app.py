"""Desktop GUI for Live Face Swap optimized for RTX 3050 (4GB VRAM)."""

from __future__ import annotations

import os
import sys

# Fix OpenCV MSMF hardware transform error (-1072875772) on Windows laptops
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import threading
import time
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Optional, Tuple

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

# Ensure src/ is on sys.path
SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
MODELS_DIR = ROOT_DIR / "models"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from camera_utils import list_cameras
from face_engine import FaceSwapEngine
from media_processor import imread_unicode, process_image_file, process_video_file

try:
    import pyvirtualcam
    HAS_VIRTUAL_CAM = True
except ImportError:
    HAS_VIRTUAL_CAM = False


PERF_PRESETS = {
    "Siêu mượt (320px)": (320, 320),
    "Cân bằng (480px)": (480, 480),
    "Chi tiết (640px)": (640, 640),
}


class LiveFaceSwapApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("Live Face Swap — RTX 3050 Optimized")
        self.geometry("1180x740")
        self.minsize(980, 640)

        self.engine: Optional[FaceSwapEngine] = None
        self.is_running = False
        self.cap: Optional[cv2.VideoCapture] = None
        self.vcam = None
        self.reader_thread: Optional[threading.Thread] = None
        self.worker_thread: Optional[threading.Thread] = None

        self._raw_frame_lock = threading.Lock()
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._new_raw_frame_event = threading.Event()

        self._latest_display_frame: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()
        self._stats_text = "FPS: 0.0 | Latency: 0 ms | Mặt: 0"
        self._video_cancel = False
        self._is_processing_file = False
        self._is_connecting = False

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Load models in background so UI opens immediately
        self._set_status("Đang nạp model AI lên GPU...")
        threading.Thread(target=self._init_engine, daemon=True).start()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Left sidebar
        sidebar = ctk.CTkScrollableFrame(self, width=320, corner_radius=10)
        sidebar.grid(row=0, column=0, padx=(12, 6), pady=12, sticky="ns")

        ctk.CTkLabel(
            sidebar,
            text="Live Face Swap",
            font=ctk.CTkFont(size=20, weight="bold"),
        ).pack(anchor="w", padx=12, pady=(10, 2))

        self.device_badge = ctk.CTkLabel(
            sidebar,
            text="Đang khởi tạo...",
            text_color="#60a5fa",
            font=ctk.CTkFont(size=12),
        )
        self.device_badge.pack(anchor="w", padx=12, pady=(0, 10))

        # --- Source Face Section ---
        src_frame = ctk.CTkFrame(sidebar)
        src_frame.pack(fill="x", padx=8, pady=6)
        ctk.CTkLabel(src_frame, text="1. Khuôn mặt nguồn", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=10, pady=(8, 4)
        )

        self.source_thumb_label = ctk.CTkLabel(
            src_frame,
            text="Chưa chọn ảnh",
            width=112,
            height=112,
            fg_color="#1e293b",
            corner_radius=8,
        )
        self.source_thumb_label.pack(pady=6)

        self.btn_select_source = ctk.CTkButton(
            src_frame,
            text="Chọn ảnh khuôn mặt...",
            command=self._on_select_source,
            state="disabled",
        )
        self.btn_select_source.pack(fill="x", padx=10, pady=(4, 10))

        # --- Video Source (Webcam / RTSP) & Virtual Cam Section ---
        cam_frame = ctk.CTkFrame(sidebar)
        cam_frame.pack(fill="x", padx=8, pady=6)
        ctk.CTkLabel(cam_frame, text="2. Nguồn Video (Camera / RTSP)", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=10, pady=(8, 4)
        )

        self.source_mode_var = ctk.StringVar(value="Webcam")
        self.source_mode_seg = ctk.CTkSegmentedButton(
            cam_frame,
            values=["Webcam", "RTSP"],
            variable=self.source_mode_var,
            command=self._on_source_mode_change,
        )
        self.source_mode_seg.pack(fill="x", padx=10, pady=(2, 6))

        # Webcam sub-panel
        self.webcam_panel = ctk.CTkFrame(cam_frame, fg_color="transparent")
        self.webcam_panel.pack(fill="x", padx=10, pady=0)

        self.cameras = list_cameras()
        self._cam_name_to_idx = {name: idx for idx, name in self.cameras}
        cam_names = [name for _, name in self.cameras]

        cam_label_row = ctk.CTkFrame(self.webcam_panel, fg_color="transparent")
        cam_label_row.pack(fill="x", pady=(2, 0))
        ctk.CTkLabel(cam_label_row, text="Chọn Camera:").pack(side="left")
        ctk.CTkButton(
            cam_label_row,
            text="Làm mới",
            width=70,
            height=24,
            font=ctk.CTkFont(size=11),
            command=self._refresh_cameras,
        ).pack(side="right")

        self.cam_name_var = ctk.StringVar(value=cam_names[0])
        self.cam_menu = ctk.CTkOptionMenu(
            self.webcam_panel,
            values=cam_names,
            variable=self.cam_name_var,
        )
        self.cam_menu.pack(fill="x", pady=(4, 6))

        # RTSP sub-panel (hidden initially)
        self.rtsp_panel = ctk.CTkFrame(cam_frame, fg_color="transparent")
        ctk.CTkLabel(self.rtsp_panel, text="RTSP Stream URL:").pack(anchor="w", pady=(2, 2))
        self.rtsp_url_var = ctk.StringVar(value="")
        self.rtsp_entry = ctk.CTkEntry(
            self.rtsp_panel,
            textvariable=self.rtsp_url_var,
            placeholder_text="rtsp://user:pass@192.168.1.100:554/stream1",
        )
        self.rtsp_entry.pack(fill="x", pady=(0, 6))

        self.mirror_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(cam_frame, text="Lật gương (Mirror)", variable=self.mirror_var).pack(
            anchor="w", padx=10, pady=4
        )

        self.vcam_var = ctk.BooleanVar(value=False)
        self.vcam_switch = ctk.CTkSwitch(
            cam_frame,
            text="Xuất Virtual Camera (OBS/Zoom)",
            variable=self.vcam_var,
        )
        self.vcam_switch.pack(anchor="w", padx=10, pady=4)
        if not HAS_VIRTUAL_CAM:
            self.vcam_switch.configure(state="disabled")

        self.btn_toggle_live = ctk.CTkButton(
            cam_frame,
            text="Bắt đầu Live",
            fg_color="#16a34a",
            hover_color="#15803d",
            command=self._on_toggle_live,
            state="disabled",
        )
        self.btn_toggle_live.pack(fill="x", padx=10, pady=(6, 10))

        # --- Performance & Quality Section ---
        perf_frame = ctk.CTkFrame(sidebar)
        perf_frame.pack(fill="x", padx=8, pady=6)
        ctk.CTkLabel(perf_frame, text="3. Tối ưu RTX 3050 (4GB)", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=10, pady=(8, 4)
        )

        self.preset_var = ctk.StringVar(value="Siêu mượt (320px)")
        ctk.CTkOptionMenu(
            perf_frame,
            values=list(PERF_PRESETS.keys()),
            variable=self.preset_var,
        ).pack(fill="x", padx=10, pady=4)

        self.swap_all_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(perf_frame, text="Đổi tất cả khuôn mặt", variable=self.swap_all_var).pack(
            anchor="w", padx=10, pady=4
        )

        # Sharpen slider
        self.sharpen_label = ctk.CTkLabel(perf_frame, text="Làm nét mặt (Sharpen): 25%")
        self.sharpen_label.pack(anchor="w", padx=10, pady=(4, 0))
        self.sharpen_slider = ctk.CTkSlider(
            perf_frame,
            from_=0.0,
            to=0.8,
            number_of_steps=16,
            command=lambda v: self.sharpen_label.configure(text=f"Làm nét mặt (Sharpen): {int(v*100)}%"),
        )
        self.sharpen_slider.set(0.25)
        self.sharpen_slider.pack(fill="x", padx=10, pady=(0, 6))

        # Color match slider
        self.color_label = ctk.CTkLabel(perf_frame, text="Khớp màu da: 55%")
        self.color_label.pack(anchor="w", padx=10, pady=(2, 0))
        self.color_slider = ctk.CTkSlider(
            perf_frame,
            from_=0.0,
            to=1.0,
            number_of_steps=20,
            command=lambda v: self.color_label.configure(text=f"Khớp màu da: {int(v*100)}%"),
        )
        self.color_slider.set(0.55)
        self.color_slider.pack(fill="x", padx=10, pady=(0, 6))

        # Opacity slider
        self.opacity_label = ctk.CTkLabel(perf_frame, text="Độ hòa trộn: 100%")
        self.opacity_label.pack(anchor="w", padx=10, pady=(2, 0))
        self.opacity_slider = ctk.CTkSlider(
            perf_frame,
            from_=0.2,
            to=1.0,
            number_of_steps=16,
            command=lambda v: self.opacity_label.configure(text=f"Độ hòa trộn: {int(v*100)}%"),
        )
        self.opacity_slider.set(1.0)
        self.opacity_slider.pack(fill="x", padx=10, pady=(0, 10))

        # --- File Processing Section ---
        file_frame = ctk.CTkFrame(sidebar)
        file_frame.pack(fill="x", padx=8, pady=6)
        ctk.CTkLabel(file_frame, text="4. Đổi mặt Ảnh / Video", font=ctk.CTkFont(weight="bold")).pack(
            anchor="w", padx=10, pady=(8, 4)
        )

        self.btn_swap_image = ctk.CTkButton(
            file_frame,
            text="Đổi mặt cho Ảnh...",
            command=self._on_swap_image,
            state="disabled",
        )
        self.btn_swap_image.pack(fill="x", padx=10, pady=4)

        self.btn_swap_video = ctk.CTkButton(
            file_frame,
            text="Đổi mặt cho Video...",
            command=self._on_swap_video,
            state="disabled",
        )
        self.btn_swap_video.pack(fill="x", padx=10, pady=4)

        self.progress_bar = ctk.CTkProgressBar(file_frame)
        self.progress_bar.set(0)
        self.progress_bar.pack(fill="x", padx=10, pady=(6, 4))

        self.btn_cancel_video = ctk.CTkButton(
            file_frame,
            text="Hủy xử lý Video",
            fg_color="#dc2626",
            hover_color="#b91c1c",
            command=self._on_cancel_video,
            state="disabled",
        )
        self.btn_cancel_video.pack(fill="x", padx=10, pady=(2, 10))

        # --- Right Preview Area ---
        right_panel = ctk.CTkFrame(self, corner_radius=10)
        right_panel.grid(row=0, column=1, padx=(6, 12), pady=12, sticky="nsew")
        right_panel.grid_rowconfigure(0, weight=1)
        right_panel.grid_rowconfigure(1, weight=0)
        right_panel.grid_columnconfigure(0, weight=1)

        self.preview_label = ctk.CTkLabel(
            right_panel,
            text="Chọn ảnh khuôn mặt nguồn rồi nhấn 'Bắt đầu Live Webcam'\nhoặc chọn đổi mặt Ảnh / Video.",
            font=ctk.CTkFont(size=15),
            fg_color="#0f172a",
            corner_radius=8,
        )
        self.preview_label.grid(row=0, column=0, padx=12, pady=(12, 6), sticky="nsew")

        status_bar = ctk.CTkFrame(right_panel, height=36)
        status_bar.grid(row=1, column=0, padx=12, pady=(0, 12), sticky="ew")
        self.status_label = ctk.CTkLabel(status_bar, text="Sẵn sàng", anchor="w")
        self.status_label.pack(side="left", padx=10, pady=6)

        self.stats_label = ctk.CTkLabel(status_bar, text=self._stats_text, anchor="e", text_color="#38bdf8")
        self.stats_label.pack(side="right", padx=10, pady=6)

    def _init_engine(self) -> None:
        try:
            engine = FaceSwapEngine(MODELS_DIR, use_gpu=True)
            self.engine = engine
            self.after(0, self._on_engine_ready)
        except Exception as exc:
            self.after(0, lambda: messagebox.showerror("Lỗi khởi tạo", f"Không thể tải model:\n{exc}"))

    def _on_engine_ready(self) -> None:
        assert self.engine is not None
        self.device_badge.configure(text=f"Thiết bị: {self.engine.active_device}")
        self.btn_select_source.configure(state="normal")
        self.btn_toggle_live.configure(state="normal")
        self.btn_swap_image.configure(state="normal")
        self.btn_swap_video.configure(state="normal")
        self._set_status("Đã nạp model thành công. Hãy chọn ảnh khuôn mặt nguồn.")

    def _set_status(self, text: str) -> None:
        self.status_label.configure(text=text)

    def _on_select_source(self) -> None:
        if not self.engine:
            return
        path = filedialog.askopenfilename(
            title="Chọn ảnh khuôn mặt nguồn",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp *.bmp")],
        )
        if not path:
            return
        img = imread_unicode(path)
        if img is None:
            messagebox.showerror("Lỗi", "Không thể đọc file ảnh đã chọn.")
            return

        ok, msg = self.engine.set_source_image(img)
        self._set_status(msg)
        if not ok:
            messagebox.showwarning("Không nhận diện được", msg)
            return

        if self.engine.source_preview is not None:
            rgb = cv2.cvtColor(self.engine.source_preview, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(112, 112))
            self.source_thumb_label.configure(image=ctk_img, text="")
            self.source_thumb_label._ctk_img = ctk_img  # keep reference

    def _on_source_mode_change(self, mode: str) -> None:
        if mode == "RTSP":
            self.webcam_panel.pack_forget()
            self.rtsp_panel.pack(fill="x", padx=10, pady=0, after=self.source_mode_seg)
            self.mirror_var.set(False)
        else:
            self.rtsp_panel.pack_forget()
            self.webcam_panel.pack(fill="x", padx=10, pady=0, after=self.source_mode_seg)
            self.mirror_var.set(True)

    def _refresh_cameras(self) -> None:
        self.cameras = list_cameras()
        self._cam_name_to_idx = {name: idx for idx, name in self.cameras}
        cam_names = [name for _, name in self.cameras]
        self.cam_menu.configure(values=cam_names)
        if self.cam_name_var.get() not in self._cam_name_to_idx:
            self.cam_name_var.set(cam_names[0])
        self._set_status(f"Đã cập nhật {len(cam_names)} camera.")

    def _on_toggle_live(self) -> None:
        if self._is_connecting:
            return
        if self.is_running:
            self._stop_live()
        else:
            self._start_live()

    def _start_live(self) -> None:
        if self._is_processing_file:
            messagebox.showinfo("Đang bận", "Đang xử lý file, vui lòng đợi xong.")
            return
        if self.engine and self.engine.source_latent is None:
            self._set_status("Chưa chọn ảnh nguồn — đang chạy chế độ xem trước.")

        mode = self.source_mode_var.get()
        if mode == "RTSP":
            rtsp_url = self.rtsp_url_var.get().strip()
            if not rtsp_url:
                messagebox.showwarning("Thiếu RTSP URL", "Vui lòng nhập địa chỉ RTSP stream (ví dụ: rtsp://...).")
                return
            self._is_connecting = True
            self.btn_toggle_live.configure(state="disabled", text="Đang kết nối RTSP...")
            self._set_status(f"Đang kết nối RTSP: {rtsp_url}")
            threading.Thread(target=self._connect_rtsp_worker, args=(rtsp_url,), daemon=True).start()
            return

        cam_name = self.cam_name_var.get()
        cam_idx = self._cam_name_to_idx.get(cam_name, 0)
        self._is_connecting = True
        self.btn_toggle_live.configure(state="disabled", text="Đang mở camera...")
        self._set_status(f"Đang mở camera: {cam_name}...")
        threading.Thread(
            target=self._connect_webcam_worker,
            args=(cam_idx, cam_name),
            daemon=True,
        ).start()

    def _connect_webcam_worker(self, cam_idx: int, cam_name: str) -> None:
        cap = self._open_webcam_with_fallback(cam_idx)
        if cap is None:
            self.after(0, lambda: self._on_webcam_connect_failed(cam_name))
            return
        self.after(0, lambda: self._on_webcam_connect_success(cap, cam_name))

    @staticmethod
    def _open_webcam_with_fallback(cam_idx: int) -> Optional[cv2.VideoCapture]:
        # Try DirectShow first, then Media Foundation (default resolution first for compatibility)
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
            cap = cv2.VideoCapture(cam_idx, backend)
            if not cap.isOpened():
                cap.release()
                continue

            # Try setting 720p MJPG first on DSHOW; keep default if read fails
            if backend == cv2.CAP_DSHOW:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Verify we can actually read a frame
            ok = False
            for _ in range(5):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    ok = True
                    break
                time.sleep(0.05)

            if ok:
                return cap

            # Retry same backend with default resolution (no width/height override)
            cap.release()
            cap = cv2.VideoCapture(cam_idx, backend)
            if cap.isOpened():
                for _ in range(5):
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        return cap
                    time.sleep(0.05)
                cap.release()
        return None

    def _on_webcam_connect_failed(self, cam_name: str) -> None:
        self._is_connecting = False
        self.btn_toggle_live.configure(state="normal", text="Bắt đầu Live")
        self._set_status(f"Không thể đọc hình ảnh từ camera: {cam_name}")
        messagebox.showerror(
            "Lỗi Camera",
            f"Không thể lấy hình ảnh từ '{cam_name}'.\n\n"
            "Vui lòng kiểm tra:\n"
            "1. Camera có đang bị ứng dụng khác (Zoom, OBS, Camera...) chiếm dụng không.\n"
            "2. Nếu là camera điện thoại (Virtual Camera), hãy đảm bảo đã kết nối.\n"
            "3. Thử chọn một camera khác trong danh sách.",
        )

    def _on_webcam_connect_success(self, cap: cv2.VideoCapture, cam_name: str) -> None:
        self._is_connecting = False
        self.btn_toggle_live.configure(state="normal")
        self._launch_live_session(cap, f"Webcam ({cam_name})")

    def _connect_rtsp_worker(self, rtsp_url: str) -> None:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap = cv2.VideoCapture(rtsp_url)
        if not cap.isOpened():
            self.after(0, lambda: self._on_rtsp_connect_failed(rtsp_url))
            return
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.after(0, lambda: self._on_rtsp_connect_success(cap, rtsp_url))

    def _on_rtsp_connect_failed(self, rtsp_url: str) -> None:
        self._is_connecting = False
        self.btn_toggle_live.configure(state="normal", text="Bắt đầu Live")
        self._set_status("Kết nối RTSP thất bại.")
        messagebox.showerror("Lỗi RTSP", f"Không thể kết nối tới luồng RTSP:\n{rtsp_url}")

    def _on_rtsp_connect_success(self, cap: cv2.VideoCapture, rtsp_url: str) -> None:
        self._is_connecting = False
        self.btn_toggle_live.configure(state="normal")
        self._launch_live_session(cap, f"RTSP ({rtsp_url})")

    def _launch_live_session(self, cap: cv2.VideoCapture, source_label: str) -> None:
        self.cap = cap
        if self.vcam_var.get() and HAS_VIRTUAL_CAM:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
            try:
                self.vcam = pyvirtualcam.Camera(width=w, height=h, fps=30, fmt=pyvirtualcam.PixelFormat.BGR)
                self._set_status(f"Đang chạy {source_label} + Virtual Cam ({self.vcam.device})")
            except Exception as exc:
                self.vcam = None
                self.vcam_var.set(False)
                messagebox.showwarning(
                    "Virtual Camera chưa sẵn sàng",
                    f"Không thể mở Virtual Camera (hãy cài đặt & bật OBS Studio Virtual Camera trước):\n{exc}",
                )
        else:
            self._set_status(f"Đang chạy Live: {source_label}")

        with self._raw_frame_lock:
            self._latest_raw_frame = None
        self._new_raw_frame_event.clear()

        self.is_running = True
        self.btn_toggle_live.configure(text="Dừng Live", fg_color="#dc2626", hover_color="#b91c1c")
        self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.worker_thread = threading.Thread(target=self._live_loop, daemon=True)
        self.reader_thread.start()
        self.worker_thread.start()
        self._schedule_ui_refresh()

    def _stop_live(self) -> None:
        self.is_running = False
        self._new_raw_frame_event.set()
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=1.0)
        if self.reader_thread and self.reader_thread.is_alive():
            self.reader_thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()
            self.cap = None
        if self.vcam:
            self.vcam.close()
            self.vcam = None
        self.btn_toggle_live.configure(text="Bắt đầu Live", fg_color="#16a34a", hover_color="#15803d")
        self._set_status("Đã dừng Live.")

    def _reader_loop(self) -> None:
        """Continuously drain capture buffer so RTSP/webcam always yields the newest frame."""
        assert self.cap is not None
        fail_count = 0
        while self.is_running:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                fail_count += 1
                if fail_count >= 60:
                    self.after(0, self._on_stream_lost)
                    break
                time.sleep(0.02)
                continue
            fail_count = 0
            with self._raw_frame_lock:
                self._latest_raw_frame = frame
            self._new_raw_frame_event.set()

    def _on_stream_lost(self) -> None:
        if self.is_running:
            self._stop_live()
            self._set_status("Mất tín hiệu từ camera / RTSP stream.")
            messagebox.showwarning("Mất tín hiệu", "Không còn nhận được hình ảnh từ camera hoặc RTSP.")

    def _live_loop(self) -> None:
        assert self.engine is not None
        fps_smooth = 0.0
        while self.is_running:
            if not self._new_raw_frame_event.wait(timeout=0.1):
                continue
            self._new_raw_frame_event.clear()

            with self._raw_frame_lock:
                frame = self._latest_raw_frame
                self._latest_raw_frame = None
            if frame is None:
                continue

            t0 = time.perf_counter()
            if self.mirror_var.get():
                frame = cv2.flip(frame, 1)

            det_size = PERF_PRESETS.get(self.preset_var.get(), (320, 320))
            swapped, faces_count = self.engine.swap_frame(
                frame,
                det_size=det_size,
                swap_all_faces=self.swap_all_var.get(),
                sharpen_amount=float(self.sharpen_slider.get()),
                color_match=float(self.color_slider.get()),
                opacity=float(self.opacity_slider.get()),
            )

            if self.vcam is not None:
                try:
                    if swapped.shape[1] != self.vcam.width or swapped.shape[0] != self.vcam.height:
                        vframe = cv2.resize(swapped, (self.vcam.width, self.vcam.height))
                    else:
                        vframe = swapped
                    self.vcam.send(vframe)
                except Exception:
                    pass

            dt = time.perf_counter() - t0
            inst_fps = 1.0 / max(dt, 1e-5)
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)

            with self._frame_lock:
                self._latest_display_frame = swapped
                self._stats_text = f"FPS: {fps_smooth:.1f} | Latency: {dt*1000:.0f} ms | Mặt: {faces_count}"

    def _schedule_ui_refresh(self) -> None:
        if not self.is_running:
            return
        frame = None
        with self._frame_lock:
            if self._latest_display_frame is not None:
                frame = self._latest_display_frame
                self._latest_display_frame = None
            stats = self._stats_text

        if frame is not None:
            self._render_preview(frame)
            self.stats_label.configure(text=stats)

        self.after(15, self._schedule_ui_refresh)

    def _render_preview(self, frame_bgr: np.ndarray) -> None:
        pw = max(320, self.preview_label.winfo_width() - 16)
        ph = max(240, self.preview_label.winfo_height() - 16)
        h, w = frame_bgr.shape[:2]
        scale = min(pw / w, ph / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(nw, nh))
        self.preview_label.configure(image=ctk_img, text="")
        self.preview_label._ctk_img = ctk_img

    def _on_swap_image(self) -> None:
        if not self.engine or self.engine.source_latent is None:
            messagebox.showwarning("Thiếu ảnh nguồn", "Vui lòng chọn ảnh khuôn mặt nguồn trước.")
            return
        if self.is_running:
            self._stop_live()

        in_path = filedialog.askopenfilename(
            title="Chọn ảnh đích cần đổi mặt",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp *.bmp")],
        )
        if not in_path:
            return

        default_out = str(Path(in_path).with_stem(Path(in_path).stem + "_swapped"))
        out_path = filedialog.asksaveasfilename(
            title="Lưu ảnh kết quả",
            initialfile=Path(default_out).name,
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")],
        )
        if not out_path:
            return

        self._set_status("Đang xử lý ảnh...")
        ok, msg, result = process_image_file(
            self.engine,
            Path(in_path),
            Path(out_path),
            swap_all_faces=self.swap_all_var.get(),
            sharpen_amount=float(self.sharpen_slider.get()),
            color_match=float(self.color_slider.get()),
            opacity=float(self.opacity_slider.get()),
        )
        self._set_status(msg)
        if result is not None:
            self._render_preview(result)
        if not ok:
            messagebox.showwarning("Kết quả", msg)

    def _on_swap_video(self) -> None:
        if not self.engine or self.engine.source_latent is None:
            messagebox.showwarning("Thiếu ảnh nguồn", "Vui lòng chọn ảnh khuôn mặt nguồn trước.")
            return
        if self._is_processing_file:
            return
        if self.is_running:
            self._stop_live()

        in_path = filedialog.askopenfilename(
            title="Chọn video cần đổi mặt",
            filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv")],
        )
        if not in_path:
            return

        out_path = filedialog.asksaveasfilename(
            title="Lưu video kết quả",
            initialfile=Path(in_path).stem + "_swapped.mp4",
            defaultextension=".mp4",
            filetypes=[("MP4 Video", "*.mp4")],
        )
        if not out_path:
            return

        self._is_processing_file = True
        self._video_cancel = False
        self.progress_bar.set(0)
        self.btn_cancel_video.configure(state="normal")
        self.btn_swap_video.configure(state="disabled")
        self._set_status("Đang xử lý video...")

        det_size = PERF_PRESETS.get(self.preset_var.get(), (480, 480))
        sharpen = float(self.sharpen_slider.get())
        color = float(self.color_slider.get())
        opacity = float(self.opacity_slider.get())
        swap_all = self.swap_all_var.get()

        def worker() -> None:
            assert self.engine is not None
            ok, msg = process_video_file(
                self.engine,
                Path(in_path),
                Path(out_path),
                det_size=det_size,
                swap_all_faces=swap_all,
                sharpen_amount=sharpen,
                color_match=color,
                opacity=opacity,
                progress_cb=lambda cur, tot: self.after(
                    0,
                    lambda: (
                        self.progress_bar.set(cur / tot if tot > 0 else 0),
                        self._set_status(f"Đang xử lý video: {cur}/{tot} frames"),
                    ),
                ),
                cancel_check=lambda: self._video_cancel,
            )
            self.after(0, lambda: self._on_video_done(ok, msg))

        threading.Thread(target=worker, daemon=True).start()

    def _on_cancel_video(self) -> None:
        self._video_cancel = True

    def _on_video_done(self, ok: bool, msg: str) -> None:
        self._is_processing_file = False
        self.btn_cancel_video.configure(state="disabled")
        self.btn_swap_video.configure(state="normal")
        self.progress_bar.set(1.0 if ok else 0.0)
        self._set_status(msg)
        if ok:
            messagebox.showinfo("Hoàn tất", msg)
        else:
            messagebox.showwarning("Thông báo", msg)

    def _on_close(self) -> None:
        self._video_cancel = True
        self._stop_live()
        self.destroy()


if __name__ == "__main__":
    app = LiveFaceSwapApp()
    app.mainloop()
