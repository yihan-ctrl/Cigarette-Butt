"""CPU 批量预测脚本：烟头 / 香烟检测（YOLO26s）。

用法:
  python predict_cpu.py                          # 扫描项目目录下的图片/视频
  python predict_cpu.py test.jpg 640 0.25        # 兼容旧的位置参数
  python predict_cpu.py D:/images --imgsz 480 --conf 0.3
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

from . import config

logger = logging.getLogger(__name__)


def collect_targets(source: str | Path) -> list[Path]:
    """收集待检测的图片与视频文件，排除输出目录。"""
    src = Path(source)
    if src.is_file():
        return [src]
    if not src.is_dir():
        raise ValueError(f"输入路径不存在: {source}")
    excluded = {config.PREDICT_DIR.resolve(), config.RESULT_DIR.resolve()}
    files: set[Path] = set()
    for ext in sorted(config.IMAGE_EXTS | config.VIDEO_EXTS):
        for path in src.glob(f"*{ext}"):
            if path.resolve().parent not in excluded:
                files.add(path)
    return sorted(files)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CPU 批量预测（YOLO26s）")
    parser.add_argument("source", nargs="?", default=str(config.BASE_DIR),
                        help="图片/视频文件或目录（默认项目根目录）")
    parser.add_argument("imgsz_pos", nargs="?", type=int, default=None,
                        help="兼容旧用法：位置参数 imgsz")
    parser.add_argument("conf_pos", nargs="?", type=float, default=None,
                        help="兼容旧用法：位置参数 conf")
    parser.add_argument("--imgsz", type=int, default=config.DEFAULT_IMGSZ,
                        help=f"推理分辨率（默认 {config.DEFAULT_IMGSZ}）")
    parser.add_argument("--conf", type=float, default=config.DEFAULT_CONF,
                        help=f"置信度阈值（默认 {config.DEFAULT_CONF}）")
    parser.add_argument("--weights", type=Path, default=config.WEIGHTS_PATH,
                        help="模型权重路径")
    parser.add_argument("--out", type=Path, default=config.PREDICT_DIR,
                        help="结果输出目录")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=getattr(logging, config.LOG_LEVEL, logging.INFO),
                        format="[%(levelname)s] %(message)s")
    args = build_parser().parse_args(argv)
    imgsz = args.imgsz_pos if args.imgsz_pos is not None else args.imgsz
    conf = args.conf_pos if args.conf_pos is not None else args.conf
    weights = args.weights
    out_dir = args.out
    if not weights.is_file():
        logger.error("找不到权重文件: %s", weights)
        return 2

    try:
        targets = collect_targets(args.source)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    if not targets:
        logger.error("未在 %s 中找到图片或视频", args.source)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("权重: %s | 设备: CPU | imgsz=%s | conf=%s | 待处理 %d 个文件",
                weights, imgsz, conf, len(targets))
    model = YOLO(str(weights))
    model.to(config.DEVICE)

    counts: Counter[str] = Counter()
    total_frames = 0
    t0 = time.perf_counter()
    for idx, path in enumerate(targets, 1):
        results = model.predict(
            source=str(path), imgsz=imgsz, conf=conf, device=config.DEVICE,
            save=True, project=str(out_dir.parent), name=out_dir.name,
            exist_ok=True, verbose=False,
        )
        n_box = 0
        for res in results:
            total_frames += 1
            for box in res.boxes:
                name = model.names[int(box.cls[0])]
                counts[name] += 1
                n_box += 1
        kind = "视频" if path.suffix.lower() in config.VIDEO_EXTS else "图片"
        print(f"[{idx}/{len(targets)}] {kind} {path.name} -> 检出 {n_box} 个目标", flush=True)

    elapsed = time.perf_counter() - t0
    fps = total_frames / elapsed if elapsed > 0 else 0.0
    print("-" * 60)
    print("类别统计:", dict(counts) if counts else "未检出目标")
    print(f"总耗时: {elapsed:.1f}s | 处理帧数: {total_frames} | 平均 {fps:.1f} FPS")
    print(f"结果目录: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
