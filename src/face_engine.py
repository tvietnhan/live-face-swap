"""Real-time GPU-accelerated Face Swap Engine optimized for RTX 3050 (4GB VRAM)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

# Standard ArcFace 5-point reference landmarks for 112x112
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class DetectedFace:
    bbox: np.ndarray  # [x1, y1, x2, y2]
    score: float
    kps: np.ndarray   # (5, 2)


def _estimate_norm(kps: np.ndarray, image_size: int = 112) -> np.ndarray:
    """Estimate affine transform matrix from 5 facial landmarks to ArcFace template."""
    if image_size % 112 == 0:
        ratio = float(image_size) / 112.0
        diff_x = 0.0
    else:
        ratio = float(image_size) / 128.0
        diff_x = 8.0 * ratio
    dst = ARCFACE_DST * ratio
    dst[:, 0] += diff_x
    M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), dst, method=cv2.LMEDS)
    if M is None:
        M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), dst)
    return M


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, 0] + distance[:, i]
        py = points[:, 1] + distance[:, i + 1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)


def _nms(dets: np.ndarray, thresh: float) -> List[int]:
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


class SCRFDDetector:
    """Lightweight SCRFD ONNX face detector (det_10g.onnx)."""

    def __init__(self, model_path: Path, providers: List[str]) -> None:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self._feat_strides = [8, 16, 32]
        self._num_anchors = 2
        self._center_cache: dict[Tuple[int, int, int], np.ndarray] = {}

    def _get_anchor_centers(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        if key not in self._center_cache:
            anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
            anchor_centers = (anchor_centers * stride).reshape((-1, 2))
            anchor_centers = np.stack([anchor_centers] * self._num_anchors, axis=1).reshape((-1, 2))
            self._center_cache[key] = anchor_centers
        return self._center_cache[key]

    def detect(
        self,
        img: np.ndarray,
        input_size: Tuple[int, int] = (320, 320),
        thresh: float = 0.5,
        nms_thresh: float = 0.4,
    ) -> List[DetectedFace]:
        im_ratio = float(img.shape[0]) / img.shape[1]
        model_ratio = float(input_size[1]) / input_size[0]
        if im_ratio > model_ratio:
            new_height = input_size[1]
            new_width = max(1, int(new_height / im_ratio))
        else:
            new_width = input_size[0]
            new_height = max(1, int(new_width * im_ratio))

        det_scale = float(new_height) / img.shape[0]
        resized = cv2.resize(img, (new_width, new_height))
        det_img = np.zeros((input_size[1], input_size[0], 3), dtype=np.uint8)
        det_img[:new_height, :new_width, :] = resized

        blob = cv2.dnn.blobFromImage(
            det_img,
            1.0 / 128.0,
            input_size,
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        net_outs = self.session.run(None, {self.input_name: blob})

        scores_list, bboxes_list, kpss_list = [], [], []
        fmc = 3
        for idx, stride in enumerate(self._feat_strides):
            scores = net_outs[idx]
            bbox_preds = net_outs[idx + fmc] * stride
            kps_preds = net_outs[idx + fmc * 2] * stride
            height = input_size[1] // stride
            width = input_size[0] // stride
            anchor_centers = self._get_anchor_centers(height, width, stride)

            pos_inds = np.where(scores >= thresh)[0]
            if pos_inds.size == 0:
                continue
            bboxes = _distance2bbox(anchor_centers, bbox_preds)[pos_inds]
            kpss = _distance2kps(anchor_centers, kps_preds)[pos_inds]
            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes)
            kpss_list.append(kpss.reshape((-1, 5, 2)))

        if not scores_list:
            return []

        scores = np.vstack(scores_list).ravel()
        bboxes = np.vstack(bboxes_list) / det_scale
        kpss = np.vstack(kpss_list) / det_scale

        pre_det = np.hstack((bboxes, scores[:, None])).astype(np.float32, copy=False)
        keep = _nms(pre_det, nms_thresh)
        faces = [
            DetectedFace(bbox=bboxes[i], score=float(scores[i]), kps=kpss[i])
            for i in keep
        ]
        # Sort by face area descending so index 0 is the primary/largest face
        faces.sort(
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            reverse=True,
        )
        return faces


class FaceSwapEngine:
    """High-FPS ONNX Runtime GPU Face Swapper using inswapper_128_fp16."""

    def __init__(self, models_dir: Path, use_gpu: bool = True) -> None:
        self.models_dir = Path(models_dir)
        ort.set_default_logger_severity(3)
        ort.preload_dlls()

        available = ort.get_available_providers()
        if use_gpu and "CUDAExecutionProvider" in available:
            self.providers = [
                (
                    "CUDAExecutionProvider",
                    {
                        "arena_extend_strategy": "kSameAsRequested",
                        "cudnn_conv_algo_search": "HEURISTIC",
                    },
                ),
                "CPUExecutionProvider",
            ]
            self.active_device = "GPU (CUDA FP16)"
        else:
            self.providers = ["CPUExecutionProvider"]
            self.active_device = "CPU"

        self.detector = SCRFDDetector(self.models_dir / "det_10g.onnx", self.providers)

        rec_opts = ort.SessionOptions()
        rec_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.recognizer = ort.InferenceSession(
            str(self.models_dir / "w600k_r50.onnx"),
            sess_options=rec_opts,
            providers=self.providers,
        )
        self.rec_input = self.recognizer.get_inputs()[0].name

        swap_opts = ort.SessionOptions()
        swap_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.swapper = ort.InferenceSession(
            str(self.models_dir / "inswapper_128_fp16.onnx"),
            sess_options=swap_opts,
            providers=self.providers,
        )
        self.swap_inputs = [i.name for i in self.swapper.get_inputs()]
        self.swap_output = self.swapper.get_outputs()[0].name

        self.emap = self._load_or_extract_emap()
        self.source_latent: Optional[np.ndarray] = None
        self.source_preview: Optional[np.ndarray] = None

        # Precomputed smooth blending mask (128x128)
        self._base_mask = self._create_feather_mask(128, border=12, blur=15)

    def _load_or_extract_emap(self) -> np.ndarray:
        emap_cache = self.models_dir / "emap.npy"
        if emap_cache.exists():
            return np.load(emap_cache)

        import onnx
        from onnx import numpy_helper

        model = onnx.load(str(self.models_dir / "inswapper_128_fp16.onnx"), load_external_data=False)
        emap = numpy_helper.to_array(model.graph.initializer[-1]).astype(np.float32)
        np.save(emap_cache, emap)
        return emap

    @staticmethod
    def _create_feather_mask(size: int, border: int = 12, blur: int = 15) -> np.ndarray:
        mask = np.zeros((size, size), dtype=np.float32)
        mask[border : size - border, border : size - border] = 1.0
        k = blur if blur % 2 == 1 else blur + 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)
        return mask[:, :, None]

    def set_source_image(self, image_bgr: np.ndarray) -> Tuple[bool, str]:
        """Extract latent embedding from the largest face in source image."""
        faces = self.detector.detect(image_bgr, input_size=(640, 640), thresh=0.45)
        if not faces:
            return False, "Không tìm thấy khuôn mặt trong ảnh nguồn!"

        face = faces[0]
        M_112 = _estimate_norm(face.kps, image_size=112)
        aligned_112 = cv2.warpAffine(image_bgr, M_112, (112, 112), borderValue=0.0)
        self.source_preview = aligned_112.copy()

        blob = cv2.dnn.blobFromImage(
            aligned_112,
            1.0 / 127.5,
            (112, 112),
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        emb = self.recognizer.run(None, {self.rec_input: blob})[0]
        emb = emb.reshape(1, -1).astype(np.float32)
        emb /= np.linalg.norm(emb) + 1e-8

        latent = np.dot(emb, self.emap)
        latent /= np.linalg.norm(latent) + 1e-8
        self.source_latent = latent.astype(np.float32)
        return True, f"Đã nhận diện khuôn mặt nguồn (độ tin cậy {face.score:.2f})"

    @staticmethod
    def _match_color(src_bgr: np.ndarray, dst_bgr: np.ndarray, strength: float = 0.6) -> np.ndarray:
        """Fast mean/std color transfer inside central face region to match lighting."""
        if strength <= 0.0:
            return src_bgr
        h, w = src_bgr.shape[:2]
        y0, y1 = int(h * 0.2), int(h * 0.8)
        x0, x1 = int(w * 0.2), int(w * 0.8)

        src_f = src_bgr.astype(np.float32)
        dst_f = dst_bgr.astype(np.float32)

        src_mean = src_f[y0:y1, x0:x1].mean(axis=(0, 1))
        src_std = src_f[y0:y1, x0:x1].std(axis=(0, 1)) + 1e-6
        dst_mean = dst_f[y0:y1, x0:x1].mean(axis=(0, 1))
        dst_std = dst_f[y0:y1, x0:x1].std(axis=(0, 1)) + 1e-6

        matched = (src_f - src_mean) * (dst_std / src_std) + dst_mean
        blended = src_f * (1.0 - strength) + matched * strength
        return np.clip(blended, 0, 255).astype(np.uint8)

    @staticmethod
    def _sharpen(img: np.ndarray, amount: float) -> np.ndarray:
        if amount <= 0.0:
            return img
        blur = cv2.GaussianBlur(img, (0, 0), 1.2)
        return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)

    def swap_frame(
        self,
        frame_bgr: np.ndarray,
        det_size: Tuple[int, int] = (320, 320),
        swap_all_faces: bool = False,
        sharpen_amount: float = 0.25,
        color_match: float = 0.55,
        opacity: float = 1.0,
    ) -> Tuple[np.ndarray, int]:
        """Swap face(s) in a BGR frame. Returns (result_frame, num_faces_swapped)."""
        if self.source_latent is None:
            return frame_bgr, 0

        faces = self.detector.detect(frame_bgr, input_size=det_size, thresh=0.5)
        if not faces:
            return frame_bgr, 0

        targets = faces if swap_all_faces else [faces[0]]
        result = frame_bgr.copy()
        h, w = result.shape[:2]

        for face in targets:
            M = _estimate_norm(face.kps, image_size=128)
            aligned = cv2.warpAffine(frame_bgr, M, (128, 128), borderValue=0.0)

            blob = cv2.dnn.blobFromImage(
                aligned,
                1.0 / 255.0,
                (128, 128),
                (0.0, 0.0, 0.0),
                swapRB=True,
            )
            pred = self.swapper.run(
                [self.swap_output],
                {
                    self.swap_inputs[0]: blob,
                    self.swap_inputs[1]: self.source_latent,
                },
            )[0]

            fake = pred[0].transpose((1, 2, 0))
            fake = np.clip(fake * 255.0, 0, 255).astype(np.uint8)
            fake_bgr = fake[:, :, ::-1]

            if color_match > 0.0:
                fake_bgr = self._match_color(fake_bgr, aligned, strength=color_match)
            if sharpen_amount > 0.0:
                fake_bgr = self._sharpen(fake_bgr, sharpen_amount)

            # Warp fake face & mask back into original frame coordinates
            inv_M = cv2.invertAffineTransform(M)
            warped_face = cv2.warpAffine(
                fake_bgr,
                inv_M,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_TRANSPARENT,
            )
            warped_mask = cv2.warpAffine(
                self._base_mask,
                inv_M,
                (w, h),
                flags=cv2.INTER_LINEAR,
            )
            if opacity < 1.0:
                warped_mask = warped_mask * opacity

            mask_3ch = warped_mask[:, :, None]
            result_f = result.astype(np.float32)
            face_f = warped_face.astype(np.float32)
            result = np.clip(face_f * mask_3ch + result_f * (1.0 - mask_3ch), 0, 255).astype(np.uint8)

        return result, len(targets)
