"""兼容入口：CPU 批量预测实现已迁移至 src/cli_predict.py。

用法: python predict_cpu.py [source] [imgsz] [conf]
"""
import sys

from src.cli_predict import main

if __name__ == "__main__":
    sys.exit(main())
