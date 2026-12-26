"""兼容入口：Web / API 服务实现已迁移至 src/api.py。

启动: python web_app.py 8765
"""
from src.api import main

if __name__ == "__main__":
    main()
