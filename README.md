# Live Face Swap (RTX 3050 4GB Optimized)

Phần mềm đổi mặt real-time (tương tự Deep-Live-Cam) được tối ưu riêng cho GPU **NVIDIA GeForce RTX 3050 4GB VRAM** trên Windows.

## Điểm tối ưu cho cấu hình 4GB VRAM
- Sử dụng `inswapper_128_fp16.onnx` (FP16) qua **ONNX Runtime GPU (`CUDAExecutionProvider`)**, giảm ~50% VRAM so với FP32 và tăng tốc độ inference.
- Pipeline trực tiếp (`det_10g.onnx` + `w600k_r50.onnx` + `inswapper_128_fp16.onnx`) không phụ thuộc gói `insightface` nặng nề, tương thích Python 3.14.
- Tùy chọn 3 mức độ phân giải detect (`320px` siêu mượt, `480px` cân bằng, `640px` chi tiết) + làm nét nhanh (Unsharp Mask) và khớp màu da bằng OpenCV để giữ FPS cao.

## Cách chạy

### 1. Bản Web UI (Khuyên dùng — hỗ trợ Webcam trình duyệt & RTSP)
- **Trên máy tính (HTTP)**: Double-click vào `run_web.bat`, mở `http://127.0.0.1:8000`.
- **Mở camera trên điện thoại (HTTPS qua Wi-Fi LAN)**: Double-click vào `run_web_https.bat`, mở link `https://<IP-may-tinh>:8000` được in trên màn hình console (chấp nhận cảnh báo chứng chỉ tự ký 1 lần để trình duyệt cấp quyền Camera).

### 2. Bản Desktop App (CustomTkinter)
Double-click vào `run.bat` hoặc chạy lệnh:
```powershell
.\live-face-swap\.venv\Scripts\python.exe .\live-face-swap\src\app.py
```

## Sử dụng Virtual Camera (Zoom / Google Meet / Discord / OBS)
1. Cài đặt **OBS Studio** (có sẵn OBS Virtual Camera).
2. Bật tùy chọn **Xuất Virtual Camera (OBS/Zoom)** trong phần mềm trước khi nhấn **Bắt đầu Live Webcam**.
3. Trong Zoom / Meet / Discord, chọn camera đầu vào là **OBS Virtual Camera**.
