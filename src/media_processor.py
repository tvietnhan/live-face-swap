"""Image and video file processing helpers with Unicode path support on Windows."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from face_engine import FaceSwapEngine


def imread_unicode(path: str | Path) -> Optional[np.ndarray]:
    """Read an image file safely even if the path contains Unicode characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: str | Path, img: np.ndarray) -> bool:
    """Write an image file safely even if the path contains Unicode characters."""
    ext = Path(path).suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def process_image_file(
    engine: FaceSwapEngine,
    input_path: Path,
    output_path: Path,
    swap_all_faces: bool = False,
    sharpen_amount: float = 0.25,
    color_match: float = 0.55,
    opacity: float = 1.0,
) -> Tuple[bool, str, Optional[np.ndarray]]:
    img = imread_unicode(input_path)
    if img is None:
        return False, "Không thể đọc file ảnh đích.", None

    result, count = engine.swap_frame(
        img,
        det_size=(640, 640),
        swap_all_faces=swap_all_faces,
        sharpen_amount=sharpen_amount,
        color_match=color_match,
        opacity=opacity,
    )
    if count == 0:
        return False, "Không tìm thấy khuôn mặt nào trong ảnh đích.", img

    if not imwrite_unicode(output_path, result):
        return False, "Không thể lưu file ảnh kết quả.", result

    return True, f"Đã đổi {count} khuôn mặt và lưu tại {output_path.name}", result


def process_video_file(
    engine: FaceSwapEngine,
    input_path: Path,
    output_path: Path,
    det_size: Tuple[int, int] = (480, 480),
    swap_all_faces: bool = False,
    sharpen_amount: float = 0.25,
    color_match: float = 0.55,
    opacity: float = 1.0,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[bool, str]:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        return False, "Không thể mở file video."

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        return False, "Không thể tạo file video đầu ra."

    frame_idx = 0
    cancelled = False
    try:
        while True:
            if cancel_check and cancel_check():
                cancelled = True
                break
            ret, frame = cap.read()
            if not ret:
                break

            swapped, _ = engine.swap_frame(
                frame,
                det_size=det_size,
                swap_all_faces=swap_all_faces,
                sharpen_amount=sharpen_amount,
                color_match=color_match,
                opacity=opacity,
            )
            writer.write(swapped)
            frame_idx += 1
            if progress_cb and (frame_idx % 3 == 0 or frame_idx == total_frames):
                progress_cb(frame_idx, total_frames)
    finally:
        cap.release()
        writer.release()

    if cancelled:
        return False, "Đã hủy xử lý video."
    return True, f"Hoàn tất! Đã xử lý {frame_idx} frames -> {output_path.name}"
