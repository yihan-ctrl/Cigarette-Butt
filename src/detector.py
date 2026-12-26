"""YOLO26s CPU 检测器：权重懒加载、推理、画框与结果序列化。"""
from __future__ import annotations

import base64
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from . import config

logger = logging.getLogger(__name__)


def decode_b64_image(payload: str) -> bytes:
    """解码 base64 图片，兼容 data URL 前缀。"""
    if not isinstance(payload, str) or not payload:
        raise ValueError("缺少 image base64 数据")
    raw = payload.split(",", 1)[1] if "," in payload and payload.lstrip().startswith("data:") else payload
    try:
        return base64.b64decode(raw, validate=False)
    except Exception as exc:
        raise ValueError("image base64 解码失败") from exc


def encode_jpeg(frame: np.ndarray, quality: int = 92) -> bytes:
    """将 BGR 图像编码为 JPEG 字节；失败时抛出异常。"""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG 编码失败")
    return buf.tobytes()


class Detector:
    """线程安全的 CPU 推理器，首次使用时加载权重。"""

    def __init__(self, weights: Path | str = config.WEIGHTS_PATH, device: str = config.DEVICE) -> None:
        self.weights = Path(weights)
        self.device = device
        self._model: Any | None = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def names(self) -> dict[int, str]:
        return dict(self._model.names) if self._model is not None else dict(config.CLASS_NAMES)

    @property
    def model_bytes(self) -> int:
        return self.weights.stat().st_size if self.weights.is_file() else 0

    def load(self) -> Any:
        """加载模型权重（双重检查锁，避免并发重复加载）。"""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    if not self.weights.is_file():
                        raise FileNotFoundError(f"找不到权重文件: {self.weights}")
                    logger.info("loading model %s", self.weights)
                    self._model = YOLO(str(self.weights))
                    logger.info("model ready: %s", self._model.names)
        return self._model

    def draw_boxes(
        self,
        frame: np.ndarray,
        conf: float = config.DEFAULT_CONF,
        imgsz: int = config.DEFAULT_IMGSZ,
    ) -> tuple[np.ndarray, list[dict[str, Any]], float]:
        """执行 CPU 推理并在原图上绘制检测框。

        Returns:
            (绘制后图像, 检测列表, 推理耗时 ms)
        """
        t0 = time.perf_counter()
        result = self.load().predict(
            frame, imgsz=imgsz, conf=conf, device=self.device, verbose=False
        )[0]
        dt_ms = (time.perf_counter() - t0) * 1000
        out = frame.copy()
        dets: list[dict[str, Any]] = []
        for box in result.boxes:
            cls = int(box.cls[0])
            score = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label, color = config.LABELS.get(cls, (f"class_{cls}", (0, 255, 0)))
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            text = f"{label} {score:.2f}"
            ty = max(y1 - 8, 18)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 6, ty + 3), color, -1)
            cv2.putText(out, text, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 2)
            dets.append({
                "cls": cls,
                "class_name": config.CLASS_NAMES.get(cls, f"class_{cls}"),
                "label": label,
                "conf": round(score, 3),
                "box": [x1, y1, x2, y2],
            })
        return out, dets, round(dt_ms, 1)

    def infer_image(
        self,
        raw: bytes,
        imgsz: int = config.DEFAULT_IMGSZ,
        conf: float = config.DEFAULT_CONF,
        return_image: bool = False,
    ) -> dict[str, Any]:
        """检测单张图片字节流，落盘带框结果并返回结构化数据。"""
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("图片解码失败，请上传 jpg/png/bmp/webp")
        drawn, dets, dt = self.draw_boxes(frame, conf, imgsz)
        out_name = f"result_{uuid.uuid4().hex[:10]}.jpg"
        jpeg = encode_jpeg(drawn)
        (config.RESULT_DIR / out_name).write_bytes(jpeg)
        counts: dict[str, int] = {}
        for det in dets:
            name = det["class_name"]
            counts[name] = counts.get(name, 0) + 1
        data: dict[str, Any] = {
            "type": "image",
            "width": frame.shape[1],
            "height": frame.shape[0],
            "count": len(dets),
            "detections": [
                {
                    "cls": d["cls"], "class_name": d["class_name"],
                    "label": d["label"], "conf": d["conf"], "bbox": d["box"],
                }
                for d in dets
            ],
            "counts": counts,
            "inference_ms": dt,
            "imgsz": imgsz,
            "conf": conf,
            "result_path": "/result/" + out_name,
        }
        if return_image:
            data["result_base64"] = base64.b64encode(jpeg).decode("ascii")
        return data

    def infer_video(
        self,
        raw: bytes,
        ext: str,
        imgsz: int = config.DEFAULT_IMGSZ,
        conf: float = config.DEFAULT_CONF,
    ) -> dict[str, Any]:
        """逐帧检测视频字节流，输出带框 MP4（上限 MAX_VIDEO_FRAMES 帧）。"""
        tmp = config.RESULT_DIR / f"_{uuid.uuid4().hex[:10]}{ext}"
        tmp.write_bytes(raw)
        cap = cv2.VideoCapture(str(tmp))
        if not cap.isOpened():
            tmp.unlink(missing_ok=True)
            raise ValueError("视频解码失败")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_name = f"result_{uuid.uuid4().hex[:10]}.mp4"
        out_path = config.RESULT_DIR / out_name
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        frame_count = 0
        total_dets = 0
        total_ms = 0.0
        counts: dict[str, int] = {}
        t_start = time.perf_counter()
        try:
            while frame_count < config.MAX_VIDEO_FRAMES:
                ok, frame = cap.read()
                if not ok:
                    break
                drawn, dets, dt = self.draw_boxes(frame, conf, imgsz)
                writer.write(drawn)
                frame_count += 1
                total_dets += len(dets)
                total_ms += dt
                for det in dets:
                    name = det["class_name"]
                    counts[name] = counts.get(name, 0) + 1
        finally:
            cap.release()
            writer.release()
            tmp.unlink(missing_ok=True)
        elapsed = time.perf_counter() - t_start
        return {
            "type": "video",
            "width": width,
            "height": height,
            "frames": frame_count,
            "count": total_dets,
            "detections": [],
            "counts": counts,
            "avg_inference_ms": round(total_ms / max(frame_count, 1), 1),
            "fps": round(frame_count / max(elapsed, 0.001), 2),
            "imgsz": imgsz,
            "conf": conf,
            "result_path": "/result/" + out_name,
        }
