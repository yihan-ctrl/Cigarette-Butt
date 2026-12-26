"""CPU 检测 Web / API 服务（标准库 http.server + ssl，无第三方 Web 框架）。

接口:
  GET  /api/health          健康检查
  POST /api/v1/detect       标准检测入口（multipart 文件 或 JSON base64）
  POST /api/v1/detect_batch 批量图片检测（JSON base64 列表）
  GET  /result/<name>       下载带框结果图/视频
  GET  /api/stream          MJPEG 实时流（RTSP/HTTP/摄像头编号）
  POST /api/detect          兼容旧版前端接口的检测入口
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import socket
import ssl
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2

from . import __version__, config
from .detector import Detector, decode_b64_image

logger = logging.getLogger(__name__)

CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, X-API-Key, Authorization",
}


class DetectionServer(ThreadingHTTPServer):
    """携带检测器与 TLS 状态的 HTTP 服务。"""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler],
                 detector: Detector, api_key: str = "") -> None:
        super().__init__(address, handler)
        self.detector = detector
        self.api_key = api_key
        self.use_https = False


def safe_float(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        return max(lo, min(hi, float(val)))
    except (TypeError, ValueError):
        return default


def safe_int(val: Any, default: int, allowed: tuple[int, ...]) -> int:
    try:
        value = int(val)
        return value if value in allowed else default
    except (TypeError, ValueError):
        return default


def as_bool(val: Any) -> bool:
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def parse_multipart(body: bytes, content_type: str) -> dict[str, Any]:
    """解析 multipart/form-data，返回文本字段与文件字段字典。"""
    match = re.search(r'boundary=(?:"([^"]+)"|([^;]+))', content_type or "")
    if not match:
        return {}
    boundary = (match.group(1) or match.group(2)).strip().encode()
    fields: dict[str, Any] = {}
    for chunk in body.split(b"--" + boundary):
        if b"\r\n\r\n" not in chunk:
            continue
        head, data = chunk.split(b"\r\n\r\n", 1)
        data = data.rstrip(b"\r\n")
        name_match = re.search(rb'name="([^"]+)"', head)
        if not name_match:
            continue
        name = name_match.group(1).decode("utf-8", "ignore")
        file_match = re.search(rb'filename="([^"]*)"', head)
        if file_match:
            fields[name] = {
                "filename": file_match.group(1).decode("utf-8", "ignore"),
                "data": data,
            }
        else:
            fields[name] = data.decode("utf-8", "ignore")
    return fields


def local_ips() -> list[str]:
    """枚举本机非回环 IPv4 地址，用于打印访问地址。"""
    ips: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127."):
                ips.add(ip)
    except OSError:
        pass
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ips.add(sock.getsockname()[0])
        sock.close()
    except OSError:
        pass
    return sorted(ips)


def enable_tls(httpd: DetectionServer, cert: Path, key: Path) -> bool:
    """为服务套接字启用 TLS；证书或私钥缺失时返回 False。"""
    if not cert.is_file() or not key.is_file():
        return False
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certfile=str(cert), keyfile=str(key))
    httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
    httpd.use_https = True
    return True


class Handler(BaseHTTPRequestHandler):
    """HTTP 请求处理器（类型由 DetectionServer 注入）。"""

    server: DetectionServer

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.info("%s", fmt % args)

    @property
    def detector(self) -> Detector:
        return self.server.detector

    def base_url(self) -> str:
        host = self.headers.get("Host", f"127.0.0.1:{self.server.server_port}")
        scheme = "https" if self.server.use_https else "http"
        return f"{scheme}://{host}"

    def send_json(self, obj: dict[str, Any], code: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        for key, value in CORS_HEADERS.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def api_ok(self, data: Any, code: int = 200) -> None:
        self.send_json({"code": 0, "message": "ok", "data": data}, code)

    def api_err(self, message: str, code: int = 400) -> None:
        self.send_json({"code": code, "message": str(message), "data": None}, code)

    def send_file(self, path: Path, content_type: str) -> None:
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        for key, value in CORS_HEADERS.items():
            self.send_header(key, value)
        self.end_headers()

    def _auth_ok(self) -> bool:
        api_key = self.server.api_key
        if not api_key:
            return True
        got = self.headers.get("X-API-Key") or self.headers.get(
            "Authorization", ""
        ).removeprefix("Bearer ").strip()
        return got == api_key

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            return self.send_file(config.HTML_PATH, "text/html; charset=utf-8")
        if path == "/api/health":
            return self.api_ok({
                "service": config.SERVICE_NAME,
                "api_version": config.API_VERSION,
                "model": config.WEIGHTS_PATH.name,
                "model_loaded": self.detector.loaded,
                "model_bytes": self.detector.model_bytes,
                "device": config.DEVICE,
                "auth_required": bool(self.server.api_key),
                "classes": config.CLASS_NAMES,
                "uptime_s": round(time.time() - config.START_TIME, 1),
            })
        if path.startswith("/result/"):
            name = os.path.basename(path[len("/result/"):])
            result = config.RESULT_DIR / name
            if not result.is_file():
                return self.api_err("not found", 404)
            content_type = "video/mp4" if result.suffix.lower() == ".mp4" else "image/jpeg"
            return self.send_file(result, content_type)
        if path == "/api/stream":
            return self.handle_stream(parse_qs(parsed.query))
        return self.api_err("not found", 404)

    def handle_stream(self, qs: dict[str, list[str]]) -> None:
        """MJPEG 实时流：逐帧推理并推送 JPEG 帧。"""
        src = (qs.get("src") or [""])[0].strip()
        conf = safe_float((qs.get("conf") or [None])[0], config.DEFAULT_CONF,
                          config.MIN_CONF, config.MAX_CONF)
        imgsz = safe_int((qs.get("imgsz") or [None])[0], config.DEFAULT_IMGSZ,
                         config.ALLOWED_IMGSZ)
        if not src:
            return self.api_err("缺少视频流地址", 400)
        cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
        if not cap.isOpened():
            return self.api_err("无法打开视频流，请检查地址或网络", 400)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                drawn, dets, dt = self.detector.draw_boxes(frame, conf, imgsz)
                text = f"CPU {dt:.0f}ms | {len(dets)} det | conf {conf}"
                cv2.putText(drawn, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (40, 40, 40), 2)
                jpeg = cv2.imencode(".jpg", drawn, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
                )
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            cap.release()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if not self._auth_ok():
            return self.api_err("API Key 无效或缺失", 401)
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            content_type = self.headers.get("Content-Type", "")
            if parsed.path == "/api/v1/detect":
                return self.v1_detect(body, content_type)
            if parsed.path == "/api/v1/detect_batch":
                return self.v1_detect_batch(body, content_type)
            if parsed.path == "/api/detect":
                return self.legacy_detect(body, content_type)
            return self.api_err("not found", 404)
        except ValueError as exc:
            return self.api_err(str(exc), 400)
        except Exception as exc:
            logger.exception("request failed: %s", parsed.path)
            return self.api_err(f"{type(exc).__name__}: {exc}", 500)

    def v1_detect(self, body: bytes, content_type: str) -> None:
        conf = config.DEFAULT_CONF
        imgsz = config.DEFAULT_IMGSZ
        return_image = False
        if "application/json" in content_type:
            payload = json.loads(body.decode("utf-8") or "{}")
            raw = self._decode_b64(payload.get("image"))
            ext = ".jpg"
            conf = safe_float(payload.get("conf"), config.DEFAULT_CONF,
                              config.MIN_CONF, config.MAX_CONF)
            imgsz = safe_int(payload.get("imgsz"), config.DEFAULT_IMGSZ,
                             config.ALLOWED_IMGSZ)
            return_image = as_bool(payload.get("return_image", False))
        else:
            fields = parse_multipart(body, content_type)
            upload = fields.get("file")
            if not isinstance(upload, dict) or not upload["data"]:
                return self.api_err("缺少 file 字段（图片或视频）", 400)
            raw = upload["data"]
            ext = Path(upload["filename"] or "upload").suffix.lower() or ".jpg"
            conf = safe_float(fields.get("conf"), config.DEFAULT_CONF,
                              config.MIN_CONF, config.MAX_CONF)
            imgsz = safe_int(fields.get("imgsz"), config.DEFAULT_IMGSZ,
                             config.ALLOWED_IMGSZ)
            return_image = as_bool(fields.get("return_image", False))

        data = (
            self.detector.infer_video(raw, ext, imgsz, conf)
            if ext in config.VIDEO_EXTS
            else self.detector.infer_image(raw, imgsz, conf, return_image)
        )
        data["result_url"] = self.base_url() + data["result_path"]
        return self.api_ok(data)

    def v1_detect_batch(self, body: bytes, content_type: str) -> None:
        payload = json.loads(body.decode("utf-8") or "{}")
        images = payload.get("images")
        if not isinstance(images, list) or not images:
            return self.api_err("images 必须为非空 base64 图片列表", 400)
        if len(images) > config.MAX_BATCH:
            return self.api_err(f"单次最多 {config.MAX_BATCH} 张图片", 400)
        conf = safe_float(payload.get("conf"), config.DEFAULT_CONF,
                          config.MIN_CONF, config.MAX_CONF)
        imgsz = safe_int(payload.get("imgsz"), config.DEFAULT_IMGSZ,
                         config.ALLOWED_IMGSZ)
        return_image = as_bool(payload.get("return_image", False))
        results = []
        for item in images:
            data = self.detector.infer_image(self._decode_b64(item), imgsz, conf, return_image)
            data["result_url"] = self.base_url() + data["result_path"]
            results.append(data)
        return self.api_ok({
            "batch_size": len(results),
            "total_count": sum(d["count"] for d in results),
            "results": results,
        })

    def legacy_detect(self, body: bytes, content_type: str) -> None:
        """兼容旧版 index.html 前端，返回原有扁平结构。"""
        fields = parse_multipart(body, content_type)
        upload = fields.get("file")
        if not isinstance(upload, dict) or not upload["data"]:
            return self.send_json({"error": "未收到文件"}, 400)
        conf = safe_float(fields.get("conf"), config.DEFAULT_CONF,
                          config.MIN_CONF, config.MAX_CONF)
        imgsz = safe_int(fields.get("imgsz"), config.DEFAULT_IMGSZ,
                         config.ALLOWED_IMGSZ)
        raw = upload["data"]
        ext = Path(upload["filename"] or "upload").suffix.lower() or ".jpg"
        if ext in config.VIDEO_EXTS:
            data = self.detector.infer_video(raw, ext, imgsz, conf)
            return self.send_json({
                "ok": True, "type": "video", "frames": data["frames"],
                "result_url": data["result_path"], "detections": data["count"],
                "avg_ms": data["avg_inference_ms"], "fps": data["fps"],
                "imgsz": imgsz, "conf": conf, "counts": {}, "items": [],
            })
        data = self.detector.infer_image(raw, imgsz, conf)
        return self.send_json({
            "ok": True, "type": "image", "result_url": data["result_path"],
            "detections": data["count"], "avg_ms": data["inference_ms"],
            "imgsz": imgsz, "conf": conf,
            "width": data["width"], "height": data["height"],
            "counts": {config.LABEL_BY_NAME.get(k, k): v for k, v in data["counts"].items()},
            "items": [
                {"cls": x["cls"], "label": x["label"], "conf": x["conf"], "box": x["bbox"]}
                for x in data["detections"]
            ],
        })

    @staticmethod
    def _decode_b64(payload: Any) -> bytes:
        return decode_b64_image(payload)


def configure_logging(level: str = config.LOG_LEVEL) -> None:
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="香烟 / 烟头检测 CPU Web & API 服务")
    parser.add_argument("port", nargs="?", type=int, default=None, help="监听端口（默认 8765）")
    parser.add_argument("--host", default=config.HOST, help="监听地址（默认 0.0.0.0）")
    parser.add_argument("--api-key", default=config.API_KEY, help="API 鉴权密钥")
    parser.add_argument("--cert", type=Path, default=config.CERT_PATH, help="TLS 证书路径")
    parser.add_argument("--key", type=Path, default=config.KEY_PATH, help="TLS 私钥路径")
    parser.add_argument("--no-tls", action="store_true", help="强制使用 HTTP")
    parser.add_argument("--weights", type=Path, default=config.WEIGHTS_PATH, help="模型权重路径")
    return parser


def main(argv: list[str] | None = None) -> None:
    """服务入口：初始化配置、加载模型、启动 HTTP/HTTPS 监听。"""
    configure_logging()
    args = build_parser().parse_args(argv)
    config.ensure_dirs()
    port = args.port if args.port is not None else config.PORT
    detector = Detector(args.weights)
    httpd = DetectionServer((args.host, port), Handler, detector, args.api_key)

    scheme = "http"
    use_tls = config.HTTPS_ENABLED and not args.no_tls
    if use_tls:
        if enable_tls(httpd, args.cert, args.key):
            scheme = "https"
        else:
            logger.warning("未找到证书 %s / %s，以 HTTP 启动", args.cert, args.key)

    logger.info("listening %s://%s:%d  API v%s  auth=%s  version=%s",
                scheme, args.host, port, config.API_VERSION,
                "on" if args.api_key else "off", __version__)
    for ip in local_ips():
        print(f"[server] LAN URL: {scheme}://{ip}:{port}", flush=True)
    print(f"[server] local URL: {scheme}://127.0.0.1:{port}", flush=True)
    detector.load()  # 启动即加载权重，首次请求无等待
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("shutting down")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
