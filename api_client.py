"""兼容入口：API 客户端实现已迁移至 src/client.py。

用法: python api_client.py test.jpg --url https://192.168.15.148:8765
模块级 BASE_URL / API_KEY 的覆盖请使用 CIG_API_URL / CIG_API_KEY 环境变量或 --url。
"""
from src import client as _client
from src.client import (
    BASE_URL,
    API_KEY,
    SSL_CTX,
    health,
    detect_file,
    detect_base64,
    detect_batch,
    file_to_base64,
    save_result_image,
    main,
)

def __getattr__(name):
    return getattr(_client, name)


if __name__ == "__main__":
    main()
