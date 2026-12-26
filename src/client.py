"""香烟 / 烟头检测 API 客户端（仅依赖 Python 标准库）。

可作为模块导入:
  from src.client import detect_file, detect_base64, detect_batch, health

也可通过命令行调用:
  python api_client.py test.jpg --url https://192.168.15.148:8765
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import ssl
import sys
import uuid
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from . import config

BASE_URL = os.environ.get("CIG_API_URL", "https://127.0.0.1:8765").rstrip("/")
API_KEY = os.environ.get("CIG_API_KEY", "").strip()
# 自签名证书场景默认跳过证书链校验；受信任 CA 环境可设为严格校验
VERIFY_TLS = os.environ.get("CIG_VERIFY_TLS", "0").strip().lower() in ("1", "true", "yes")
SSL_CTX = None if VERIFY_TLS else ssl._create_unverified_context()


def _headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = dict(extra or {})
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    return headers


def _open(req: Request, timeout: int = config.HTTP_TIMEOUT):
    kwargs: dict[str, Any] = {"timeout": timeout}
    if SSL_CTX is not None and req.full_url.startswith("https://"):
        kwargs["context"] = SSL_CTX
    return urlopen(req, **kwargs)


def _post_json(path: str, payload: dict[str, Any], timeout: int = config.HTTP_TIMEOUT) -> dict[str, Any]:
    req = Request(
        BASE_URL + path,
        data=json.dumps(payload).encode("utf-8"),
        headers=_headers({"Content-Type": "application/json"}),
        method="POST",
    )
    with _open(req, timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post_multipart(
    path: str, fields: dict[str, Any], file_path: str | Path,
    timeout: int = config.HTTP_TIMEOUT,
) -> dict[str, Any]:
    boundary = "----CigButtAPI" + uuid.uuid4().hex
    body = bytearray()
    for key, value in fields.items():
        body += f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
    fp = Path(file_path)
    ctype = mimetypes.guess_type(fp.name)[0] or "application/octet-stream"
    body += (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="{fp.name}"\r\nContent-Type: {ctype}\r\n\r\n'
    ).encode()
    body += fp.read_bytes() + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = Request(
        BASE_URL + path,
        data=bytes(body),
        headers=_headers({"Content-Type": f"multipart/form-data; boundary={boundary}"}),
        method="POST",
    )
    with _open(req, timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def health() -> dict[str, Any]:
    """查询服务健康状态。"""
    req = Request(BASE_URL + "/api/health", headers=_headers())
    with _open(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def file_to_base64(file_path: str | Path, with_data_url: bool = False) -> str:
    """读取图片并编码为 base64，可选添加 data URL 前缀。"""
    b64 = base64.b64encode(Path(file_path).read_bytes()).decode("ascii")
    return ("data:image/jpeg;base64," + b64) if with_data_url else b64


def detect_file(
    file_path: str | Path,
    imgsz: int = config.DEFAULT_IMGSZ,
    conf: float = config.DEFAULT_CONF,
    return_image: bool = False,
) -> dict[str, Any]:
    """multipart/form-data 检测图片或视频。"""
    return _post_multipart(
        "/api/v1/detect",
        {"imgsz": imgsz, "conf": conf, "return_image": str(return_image).lower()},
        file_path,
    )


def detect_base64(
    image_b64: str,
    imgsz: int = config.DEFAULT_IMGSZ,
    conf: float = config.DEFAULT_CONF,
    return_image: bool = False,
) -> dict[str, Any]:
    """application/json 检测单张 base64 图片。"""
    return _post_json("/api/v1/detect", {
        "image": image_b64, "imgsz": imgsz, "conf": conf,
        "return_image": return_image,
    })


def detect_batch(
    file_paths: list[str | Path],
    imgsz: int = config.DEFAULT_IMGSZ,
    conf: float = config.DEFAULT_CONF,
    return_image: bool = False,
) -> dict[str, Any]:
    """application/json 批量检测 base64 图片（单次最多 20 张）。"""
    return _post_json("/api/v1/detect_batch", {
        "images": [file_to_base64(p) for p in file_paths],
        "imgsz": imgsz, "conf": conf, "return_image": return_image,
    })


def save_result_image(resp: dict[str, Any], out_path: str | Path) -> Path:
    """将响应中的 result_base64 保存为图片文件。"""
    b64 = (resp.get("data") or {}).get("result_base64")
    if not b64:
        raise ValueError("响应中无 result_base64，请设置 return_image=True")
    path = Path(out_path)
    path.write_bytes(base64.b64decode(b64))
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="香烟 / 烟头检测 API 客户端")
    parser.add_argument("paths", nargs="+", help="待检测的图片或视频路径")
    parser.add_argument("--url", default=BASE_URL, help="服务地址（默认取自 CIG_API_URL）")
    parser.add_argument("--api-key", default=API_KEY, help="API 鉴权密钥")
    parser.add_argument("--imgsz", type=int, default=config.DEFAULT_IMGSZ, help="推理分辨率")
    parser.add_argument("--conf", type=float, default=config.DEFAULT_CONF, help="置信度阈值")
    parser.add_argument("--b64", action="store_true", help="使用 JSON base64 方式调用")
    parser.add_argument("--batch", action="store_true", help="批量检测多张图片")
    parser.add_argument("--save-image", action="store_true", help="同时保存带框结果图")
    return parser


def main(argv: list[str] | None = None) -> None:
    global BASE_URL, API_KEY
    args = build_parser().parse_args(argv)
    BASE_URL = args.url.rstrip("/")
    API_KEY = args.api_key

    if args.batch:
        resp = detect_batch(args.paths, imgsz=args.imgsz, conf=args.conf,
                            return_image=args.save_image)
    elif args.b64:
        resp = detect_base64(file_to_base64(args.paths[0]), imgsz=args.imgsz, conf=args.conf,
                             return_image=args.save_image)
    else:
        resp = detect_file(args.paths[0], imgsz=args.imgsz, conf=args.conf,
                           return_image=args.save_image)
    print(json.dumps(resp, ensure_ascii=False, indent=2))

    if args.save_image:
        if args.batch:
            for i, item in enumerate(resp["data"]["results"]):
                if item.get("result_base64"):
                    out = Path(f"api_result_{i}.jpg")
                    out.write_bytes(base64.b64decode(item["result_base64"]))
                    print("已保存:", out)
        elif resp.get("data", {}).get("result_base64"):
            print("已保存:", save_result_image(resp, "api_result.jpg"))


if __name__ == "__main__":
    main()
