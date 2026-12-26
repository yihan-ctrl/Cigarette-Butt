"""集中配置：路径、推理参数与服务参数。

所有可被部署环境覆盖的参数均通过环境变量提供，默认值适用于本机 CPU 推理：
  CIG_WEIGHTS     模型权重路径（默认 <项目根>/best.pt）
  CIG_API_HOST    监听地址（默认 0.0.0.0）
  CIG_API_PORT    监听端口（默认 8765）
  CIG_API_KEY     可选 API 鉴权密钥（留空表示不启用）
  CIG_HTTPS       是否启用 HTTPS（默认 1；0/false/off 关闭）
  CIG_CERT        TLS 证书路径（默认 <项目根>/certs/server.crt）
  CIG_KEY         TLS 私钥路径（默认 <项目根>/certs/server.key）
  CIG_RESULT_DIR  Web/API 结果输出目录（默认 <项目根>/web_results）
  CIG_PREDICT_DIR 批量预测输出目录（默认 <项目根>/predictions）
  CIG_LOG_LEVEL   日志级别（默认 INFO）
"""
from __future__ import annotations

import os
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SERVICE_NAME = "cigarette-butt-detection"
API_VERSION = "1.1"

WEIGHTS_PATH = Path(os.environ.get("CIG_WEIGHTS", BASE_DIR / "best.pt")).expanduser()
HTML_PATH = BASE_DIR / "index.html"
CERT_PATH = Path(os.environ.get("CIG_CERT", BASE_DIR / "certs" / "server.crt")).expanduser()
KEY_PATH = Path(os.environ.get("CIG_KEY", BASE_DIR / "certs" / "server.key")).expanduser()
RESULT_DIR = Path(os.environ.get("CIG_RESULT_DIR", BASE_DIR / "web_results")).expanduser()
PREDICT_DIR = Path(os.environ.get("CIG_PREDICT_DIR", BASE_DIR / "predictions")).expanduser()

HOST = os.environ.get("CIG_API_HOST", "0.0.0.0").strip()
PORT = int(os.environ.get("CIG_API_PORT", "8765"))
API_KEY = os.environ.get("CIG_API_KEY", "").strip()
HTTPS_ENABLED = os.environ.get("CIG_HTTPS", "1").strip().lower() not in ("0", "false", "off")
LOG_LEVEL = os.environ.get("CIG_LOG_LEVEL", "INFO").upper()

DEVICE = "cpu"
DEFAULT_IMGSZ = 640
DEFAULT_CONF = 0.25
MIN_CONF, MAX_CONF = 0.05, 0.95
ALLOWED_IMGSZ = (320, 480, 640, 960, 1280)

MAX_BATCH = 20
MAX_VIDEO_FRAMES = 900
HTTP_TIMEOUT = 300

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
VIDEO_EXTS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})

# 类别编号 -> (中文标签, BGR 框颜色)
LABELS: dict[int, tuple[str, tuple[int, int, int]]] = {
    0: ("烟头 cig_butt", (0, 0, 235)),
    1: ("香烟 cigarette", (0, 140, 255)),
}
CLASS_NAMES: dict[int, str] = {0: "cig_butt", 1: "cigarette"}
LABEL_BY_NAME: dict[str, str] = {
    label.split(" ", 1)[1]: label for label, _ in LABELS.values()
}

START_TIME = time.time()


def ensure_dirs() -> None:
    """确保运行时输出目录存在。"""
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICT_DIR.mkdir(parents=True, exist_ok=True)
