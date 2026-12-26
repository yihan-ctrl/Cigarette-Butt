"""生成自签名 TLS 证书（含本机所有 IPv4 的 SAN），用于局域网 HTTPS 与摄像头权限。

用法:
  python scripts/generate_cert.py [--force]
"""
from __future__ import annotations

import argparse
import socket
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CERT_DIR = BASE_DIR / "certs"
CERT_PATH = CERT_DIR / "server.crt"
KEY_PATH = CERT_DIR / "server.key"


def local_ips() -> list[str]:
    ips: set[str] = {"127.0.0.1"}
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成局域网 HTTPS 自签名证书")
    parser.add_argument("--force", action="store_true", help="覆盖已有证书")
    parser.add_argument("--days", type=int, default=3650, help="有效期天数（默认 3650）")
    args = parser.parse_args(argv)

    if (CERT_PATH.exists() or KEY_PATH.exists()) and not args.force:
        print(f"证书已存在: {CERT_PATH}\n如需重建请加 --force")
        return 0

    try:
        subprocess.run(["openssl", "version"], check=True, capture_output=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("未找到 openssl，请先安装 OpenSSL 并加入 PATH", file=sys.stderr)
        return 1

    san = ",".join(["DNS:localhost"] + [f"IP:{ip}" for ip in local_ips()])
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
        "-keyout", str(KEY_PATH), "-out", str(CERT_PATH),
        "-days", str(args.days), "-subj", "/CN=CigButt Local HTTPS",
        "-addext", f"subjectAltName={san}",
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"证书生成成功: {CERT_PATH}\n私钥: {KEY_PATH}\nSAN: {san}")
    print("提示：server.key 已被 .gitignore 排除，切勿提交到仓库。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
