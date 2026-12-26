# 香烟 / 烟头检测系统（YOLO26s · CPU 推理 · HTTPS Web/API）

基于 Ultralytics YOLO26s 的香烟（`cigarette`）与烟头（`cig_butt`）两阶段微调检测模型，提供 CPU 批量预测、离线 Web 工作台、浏览器摄像头实时检测、MJPEG 视频流及标准化 HTTP/HTTPS API 服务。Web 与 API 层仅依赖 Python 标准库，无第三方 Web 框架。

## 模型指标

训练分两阶段：阶段一在《ImmersiveLimit Cigarette Butt Dataset》上微调烟头，阶段二混合 ModelScope 社区香烟数据集回放以防遗忘（统一 `nc: 2`）。

| 阶段 | 权重 | 轮次 | 最佳轮 | mAP50 | mAP50-95 | P | R |
|---|---|---:|---:|---:|---:|---:|---:|
| 烟头基线 | `butt_s1` | 50 | 38 | 1.0000 | 0.9710 | 0.9994 | 1.0000 |
| 烟头调参 | `butt_s1_tune` | 80 | 78 | 1.0000 | 0.9803 | 0.9997 | 1.0000 |
| 两阶段基线 | `cig_s2` | 50 | 46 | 0.7783 | 0.6070 | 0.7651 | 0.7689 |
| **两阶段调参（当前使用）** | `cig_s2_tune` | 60 | 55 | **0.8367** | **0.6441** | **0.8543** | **0.7972** |

当前部署权重为 `cig_s2_tune` 的 `best.pt`（20,343,877 字节）。CPU 单张 640×640 推理约 0.5–1.4 秒。

## 目录结构

```text
.
├── index.html               # 单文件离线前端（图片/视频上传、摄像头与网络流实时检测）
├── web_app.py               # 兼容入口 -> src/api.py
├── predict_cpu.py           # 兼容入口 -> src/cli_predict.py
├── api_client.py            # 兼容入口 -> src/client.py
├── requirements.txt         # Python 依赖约束
├── .gitignore               # 排除权重、私钥、证书与运行时产物
├── src/
│   ├── config.py            # 集中配置（路径、推理参数、环境变量）
│   ├── detector.py          # 模型懒加载、CPU 推理、画框与结果序列化
│   ├── api.py               # HTTP/HTTPS 服务、路由、鉴权与 MJPEG 流
│   ├── client.py            # 标准库 API 客户端与 CLI
│   └── cli_predict.py       # 批量 CPU 预测 CLI
├── scripts/
│   ├── generate_cert.py     # 生成含本机 IP SAN 的自签名 TLS 证书
│   ├── start_server.bat     # Windows 一键启动服务
│   ├── run_predict.bat      # Windows 一键批量预测
│   └── allow_firewall.bat   # Windows 管理员放行 TCP 8765
├── certs/                   # 运行时证书目录（仅提交 .gitkeep）
├── archive/                 # 旧权重与导出包备份（不入库）
├── predictions/             # 批量预测结果（不入库）
└── web_results/             # Web/API 带框结果（不入库）
```

## 环境准备

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
# PyTorch 按目标环境单独安装（CPU 或匹配 CUDA 版本）
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

权重文件不纳入版本控制，请从 [GitHub Releases](https://github.com/yihan-ctrl/Cigarette-Butt/releases) 下载 `best.pt` 并放在项目根目录，或通过 `CIG_WEIGHTS` 指定路径。

校验下载文件的完整性（SHA-256）：

```bash
# Windows
certutil -hashfile best.pt SHA256
# Linux / macOS
sha256sum best.pt
```

预期值：`c1f08fe6ef0ac63cc5a3749c0f2c99366875de53102f6ee2916d581622479130`。PyTorch `.pt` 权重基于 pickle 反序列化，请仅加载来自可信来源且校验一致的权重文件。

## 快速开始

### 1. 批量 CPU 预测

```bash
python predict_cpu.py                       # 扫描项目根目录的图片/视频
python predict_cpu.py test.jpg 640 0.25     # 兼容旧的位置参数
python predict_cpu.py D:/images --imgsz 480 --conf 0.3
```

Windows 可直接双击 `scripts\run_predict.bat`，结果输出到 `predictions/`。

### 2. 启动 Web / API 服务

```bash
python web_app.py 8765
# 或双击 scripts\start_server.bat
```

存在 `certs/server.crt` 与 `certs/server.key` 时自动启用 HTTPS；如需重新生成证书：

```bash
python scripts/generate_cert.py
```

服务启动后打印本机与局域网访问地址，例如 `https://192.168.x.x:8765`。前端页面包含：

- 图片 / 视频上传检测（支持拖拽、参数调节、结果下载与明细表）
- **电脑摄像头实时检测**：浏览器 `getUserMedia` 采集 → canvas 抓帧 → JSON base64 检测 API → 实时绘制带框画面
- **网络流检测**：RTSP / HTTP 地址，或填写数字（如 `0`）调用服务端电脑摄像头

> 浏览器摄像头权限要求安全上下文：必须通过 HTTPS 访问，且将 `certs/server.crt` 导入客户端「受信任的根证书颁发机构」。

### 3. 局域网访问与防火墙

Windows 防火墙需放行 TCP 8765：右键 `scripts\allow_firewall.bat` → **以管理员身份运行**。调用方须与服务端在同一可互访网段；若路由器启用了客户机/AP 隔离，需调整网络或改用内网穿透。

### 4. 配置环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `CIG_WEIGHTS` | `./best.pt` | 模型权重路径 |
| `CIG_API_HOST` | `0.0.0.0` | 监听地址 |
| `CIG_API_PORT` | `8765` | 监听端口 |
| `CIG_API_KEY` | 空 | API 鉴权密钥（非空时启用 `X-API-Key` / `Authorization: Bearer`） |
| `CIG_HTTPS` | `1` | 设为 `0` 关闭 TLS |
| `CIG_CERT` / `CIG_KEY` | `./certs/server.crt` / `.key` | TLS 证书与私钥 |
| `CIG_RESULT_DIR` | `./web_results` | Web/API 结果输出目录 |
| `CIG_PREDICT_DIR` | `./predictions` | 批量预测输出目录 |
| `CIG_API_URL` | `https://127.0.0.1:8765` | 客户端默认服务地址 |
| `CIG_VERIFY_TLS` | `0` | 客户端证书链校验开关（自签名场景保持 `0`） |
| `CIG_LOG_LEVEL` | `INFO` | 日志级别 |

## API 参考

统一响应结构：`{"code": 0, "message": "ok", "data": {...}}`（错误时 `code` 非 0）。

| 方法与路径 | 说明 |
|---|---|
| `GET /api/health` | 服务状态、模型加载情况、类别与运行时长 |
| `POST /api/v1/detect` | 单图/视频检测。支持 `multipart/form-data`（`file`, `imgsz`, `conf`, `return_image`）或 `application/json`（`image` base64） |
| `POST /api/v1/detect_batch` | 批量图片检测，`images` 为 base64 列表，单次最多 20 张 |
| `GET /result/<name>` | 下载带框结果图或视频 |
| `GET /api/stream?src=...&imgsz=640&conf=0.25` | MJPEG 实时流，`src` 支持 RTSP / HTTP / 摄像头数字编号 |
| `POST /api/detect` | 兼容旧版前端的扁平结构入口 |

调用示例：

```bash
# 健康检查
curl -k https://192.168.x.x:8765/api/health

# 文件上传检测
curl -k -X POST -F "file=@test.jpg" -F "imgsz=640" -F "conf=0.25" \
  https://192.168.x.x:8765/api/v1/detect

# Python 客户端
set CIG_API_URL=https://192.168.x.x:8765
python api_client.py test.jpg --save-image
python api_client.py a.jpg b.jpg --batch
```

`data` 主要字段：`count`、`detections`（`cls` / `class_name` / `label` / `conf` / `bbox`）、`counts`、`inference_ms`、`result_url`、`result_base64`（`return_image=true` 时返回）。

## 安全与仓库提交提示

- `certs/server.key` 为私钥，已被 `.gitignore` 排除，**严禁提交到 GitHub**。
- `*.pt`、`*.zip` 等大文件不入库；建议通过 GitHub Releases 或网盘分发权重，并在 README 中给出获取方式。
- 对局域网开放时建议设置 `CIG_API_KEY`，避免未授权调用。
- 提交前检查：`git status --short`，确认无 `server.key`、`best.pt`、`web_results/`、`predictions/` 被纳入暂存区。
