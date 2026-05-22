# RK3588 可部署的车牌与疑似违法识别训练教程

## 先说结论

本项目推荐的路线是：

```text
PC 训练/微调
  -> 导出 ONNX
  -> x86 Linux 转 RKNN
  -> RK3588 用 NPU 跑 RKNN
  -> Python 规则引擎做疑似违法判断
  -> 事件归档与人工复核
```

CUDA 只作为 PC 训练加速手段，不是部署依赖。RK3588 上不需要 CUDA，也不应该依赖 PyTorch GPU 推理；板端模型应尽量使用 `.rknn`，由 Rockchip NPU 执行。

另一个关键点：不要一开始训练一个“直接判断违法”的黑盒分类模型。更稳妥的做法是训练可验证的视觉事实，例如车辆、车牌、停止线、红灯、实线，再由轨迹和规则引擎给出“疑似违法候选”。这样才能解释、复核，也方便一条事件同时匹配多个违法代码。

## 系统拆分

推荐拆成四类模型和一个规则层：

| 模块 | 作用 | 推荐模型 | RK3588 部署 |
|---|---|---|---|
| 车辆检测 | 找出 car、bus、truck、motorcycle | YOLO11n/YOLO26n/YOLOv8n | RKNN/NPU |
| 车牌检测 | 在整帧或车辆 ROI 中找车牌框 | YOLO 小模型，1 类 `license_plate` | RKNN/NPU |
| 车牌 OCR | 读取车牌字符 | LPRNet/CRNN 等轻量 OCR | RKNN/NPU 或 CPU 小模型 |
| 道路语义 | 找停止线、信号灯、实线、专用车道标识 | YOLO 检测优先，必要时分割 | RKNN/NPU，分割后处理更复杂 |
| 疑似违法规则 | 跨线、越线、逆行、占道等 | 规则引擎 | Python/CPU |

实际部署链路：

```text
摄像头/GStreamer/OpenCV
  -> 车辆检测
  -> 多目标跟踪 track_id
  -> 每辆车 ROI 车牌检测
  -> 车牌 OCR
  -> 停止线/红灯/实线等道路语义
  -> 轨迹 + 规则引擎
  -> 候选违法代码
  -> 三张图 + 前后视频 + meta.json
```

## 环境分工

### 训练 PC

训练可以在 Windows、Linux 或 WSL2 上做。没有 NVIDIA 显卡也能训练，只是慢；有 CUDA 时训练效率更高。

当前项目已验证两套环境：

```text
.venv     CPU 环境，可跑测试、YOLO 推理、demo 训练。
.venv-cu  CUDA 环境，可识别 RTX 5070 Ti，已完成 YOLO 训练烟测。
```

CPU 环境安装：

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -U pip
.\.venv\Scripts\python -m pip install -e ".[vision,dev]"
```

CUDA 训练环境安装示例：

```powershell
python -m venv .venv-cu
.\.venv-cu\Scripts\python -m pip install -U pip --index-url https://pypi.org/simple
.\.venv-cu\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv-cu\Scripts\python -m pip install -e ".[vision,dev,plate]" --no-deps
```

验证 CUDA：

```powershell
@'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
'@ | .\.venv-cu\Scripts\python -
```

### RKNN 转换机

推荐准备一台 x86 Ubuntu 机器或 WSL2 Ubuntu，用于安装 RKNN Toolkit2 并把 ONNX 转成 RKNN。

注意：Ultralytics 官方 RKNN 导出要求使用 x86 Linux；Rockchip 的典型流程也是先在电脑上用 RKNN Toolkit2 转换，再到开发板用 Python/C/C++ runtime 推理。

### RK3588 开发板

板端只做运行：

```text
Ubuntu / Debian / Armbian / Radxa 系统
Python 3
OpenCV 或 GStreamer
RKNN Toolkit Lite2 或 RKNN Runtime
librknnrt.so 与转换工具版本匹配
```

板端自检：

```bash
ls /dev/rknpu* || true
dmesg | grep -i rknpu | tail
python3 - <<'PY'
from rknnlite.api import RKNNLite
print("RKNNLite OK")
PY
```

## 数据采集

### 采集原则

真实效果主要由数据决定。建议至少覆盖：

```text
白天、夜间、雨天、逆光、隧道口
近车、远车、左侧车、右侧车、遮挡车辆
蓝牌、绿牌、黄牌、临牌、污损和反光车牌
城区道路、快速路、路口、公交/专用车道
实线、虚线、停止线、导向箭头、红绿灯
```

隐私要求：

- 不把真实车牌、原始行车视频上传到第三方平台。
- 用本地 CVAT、Label Studio、labelImg、Roboflow 离线项目等工具标注。
- 用真实数据训练时，仓库里只放脱敏样例，不提交原始视频。

### 抽帧

每秒抽 2 帧：

```bash
ffmpeg -i input.mp4 -vf fps=2 datasets/raw_frames/%06d.jpg
```

或每秒抽 5 帧：

```bash
ffmpeg -i input.mp4 -vf fps=5 datasets/raw_frames/%06d.jpg
```

训练/验证/测试集要按“视频片段”划分，不要把同一个视频的相邻帧随机拆到 train 和 val，否则指标会虚高。

## 数据集格式

### 车牌检测数据集

使用 YOLO 格式：

```text
datasets/plate_det/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
  plate_det.yaml
```

`plate_det.yaml`：

```yaml
path: /abs/path/to/datasets/plate_det
train: images/train
val: images/val
test: images/test
nc: 1
names:
  0: license_plate
```

标签文件示例：

```text
0 0.5123 0.6210 0.0820 0.0260
```

含义是：

```text
class_id center_x center_y width height
```

坐标都是 0 到 1 的归一化值。

### 车牌 OCR 数据集

建议先把车牌检测框裁出来，再训练 OCR：

```text
datasets/plate_ocr/
  images/
    train/
    val/
  train.txt
  val.txt
  charset.txt
```

`train.txt`：

```text
images/train/000001.jpg 粤B12345
images/train/000002.jpg 粤A8D888
images/train/000003.jpg 浙C12345
```

`charset.txt` 至少包含：

```text
京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼
ABCDEFGHIJKLMNOPQRSTUVWXYZ
0123456789
警学港澳使领
```

推荐 OCR 模型：

- 第一版：LPRNet，轻量、适合车牌裁剪图，Rockchip model zoo 有 RKNN 示例。
- 备选：CRNN + CTC，backbone 用 MobileNetV2、ShuffleNetV2 或 RepVGG 小模型。
- PC 快速验证：HyperLPR3，只用于接口烟测，不作为 RK3588 最终路线。

### 道路语义数据集

为了让疑似违法判断可解释，优先标注视觉事实：

```text
solid_line          实线
dashed_line         虚线
stop_line           停止线
traffic_light_red   红灯
traffic_light_green 绿灯
traffic_light_yellow 黄灯
bus_lane_mark       公交/专用车道文字或标识
arrow_mark          地面导向箭头
```

第一版建议用 YOLO 检测框，先把停止线、信号灯、车道标识跑通。实线/虚线如果用框不好表达，可以先在配置文件里做道路标定线，后续再上分割模型。

分割模型在 RKNN 上也可做，但导出、量化、后处理成本更高。为了先跑通产品闭环，建议：

```text
第 1 阶段：车辆/车牌/信号灯/停止线都用检测模型，实线用人工标定。
第 2 阶段：加入轻量车道线/道路分割模型。
第 3 阶段：用真实场景数据微调并做夜间、雨天专项集。
```

## 训练车牌检测模型

先安装 demo 素材，确认项目命令能跑：

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python -m trafficrules.cli samples install-demo
```

也可以启动本地 Web 训练工作台：

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python -m trafficrules.cli train-ui --host 127.0.0.1 --port 8770
```

打开 `http://127.0.0.1:8770/` 后，可以新建数据集、批量上传图片、从本机目录导入抽帧图片、直接从视频抽帧、画车牌框、保存并下一张、生成合成 smoke 数据、导入 CCPD、启动训练和导出 ONNX。

训练工作台支持批量上传图片，也支持使用 OpenAI 兼容 VLM 接口进行当前图片或当前 split 的 AI 预标注。默认配置在 `configs/training_ui.json`，可以指向本地 Qwen VL 服务：

```json
{
  "vlm": {
    "base_url": "http://127.0.0.1:8000/v1",
    "model": "qwen3.5-vl-4b-instruct",
    "api_key_env": "OPENAI_API_KEY"
  }
}
```

AI 预标注必须经过人工复核后再进入正式训练。

如果只是先验证训练链路：

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python -m trafficrules.cli dataset create-synthetic-plate `
  --output datasets/plate_synthetic `
  --train-count 80 `
  --val-count 20

.\.venv\Scripts\python -m trafficrules.cli train yolo `
  --data datasets/plate_synthetic/plate_synthetic.yaml `
  --model yolo11n.pt `
  --epochs 1 `
  --imgsz 320 `
  --batch 1 `
  --device cpu `
  --project runs/train `
  --name plate_synthetic_smoke
```

合成数据只能证明流程，不能代表真实精度。

训练真实车牌检测：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli train yolo `
  --data datasets/plate_det/plate_det.yaml `
  --model yolo11n.pt `
  --epochs 100 `
  --imgsz 640 `
  --batch 16 `
  --device 0 `
  --project runs/train `
  --name plate_yolo11n
```

没有 CUDA 时：

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python -m trafficrules.cli train yolo `
  --data datasets/plate_det/plate_det.yaml `
  --model yolo11n.pt `
  --epochs 80 `
  --imgsz 640 `
  --batch 4 `
  --device cpu `
  --project runs/train `
  --name plate_yolo11n_cpu
```

车牌是小目标，如果 640 漏检多，可以测试：

```text
imgsz=960 或 1280
```

代价是 RK3588 推理速度会下降。实际常见折中是车辆检测用 640，车牌检测只在车辆 ROI 上跑 320/480/640。

## 训练道路语义检测模型

检测版数据集结构：

```text
datasets/road_det/
  images/train/
  images/val/
  labels/train/
  labels/val/
  road_det.yaml
```

`road_det.yaml`：

```yaml
path: /abs/path/to/datasets/road_det
train: images/train
val: images/val
nc: 8
names:
  0: solid_line
  1: dashed_line
  2: stop_line
  3: traffic_light_red
  4: traffic_light_green
  5: traffic_light_yellow
  6: bus_lane_mark
  7: arrow_mark
```

训练：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli train yolo `
  --data datasets/road_det/road_det.yaml `
  --model yolo11n.pt `
  --epochs 120 `
  --imgsz 640 `
  --batch 16 `
  --device 0 `
  --project runs/train `
  --name road_yolo11n
```

建议不要把类别写成 `red_light_crossing`、`crossing_solid_line` 这种违法结果。模型只输出红灯、停止线、实线等事实，违法候选由规则生成。

## 训练车牌 OCR

第一版已经内置轻量卷积 CTC OCR 训练链路。它不依赖 CUDA 才能推理，训练可在 PC GPU/CPU 完成，部署时导出 ONNX 再转 RKNN。

本项目已提供 OCR 数据准备工具：

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python -m trafficrules.cli dataset export-ocr-crops `
  --dataset datasets/plate_det `
  --output datasets/plate_ocr
```

也可以先生成合成 OCR smoke 数据：

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python -m trafficrules.cli dataset create-synthetic-ocr `
  --output datasets/plate_ocr_synthetic `
  --train-count 200 `
  --val-count 50
```

训练轻量 CTC OCR：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli train ocr `
  --dataset datasets/plate_ocr_synthetic `
  --epochs 20 `
  --batch 16 `
  --image-width 144 `
  --image-height 32 `
  --device 0 `
  --project runs\ocr `
  --name plate_ocr_ctc
```

CPU 也能训练，把 `--device 0` 改成 `--device cpu` 即可。

OCR 数据量建议：

```text
接口烟测：几百张，只能证明流程。
可用原型：每类场景至少数千张。
较稳定：按城市、天气、昼夜、距离拆分，累计数万张以上。
```

PC 侧可以用 HyperLPR3 快速确认接口：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli plate hyperlpr3 --image samples/bus.jpg
```

但 HyperLPR3 不是本项目的 RK3588 最终部署方案。最终建议使用自训轻量 OCR，或先使用 Rockchip model zoo 的 LPRNet 示例验证板端 OCR 推理。

## 从 PT 导出 ONNX

车牌检测：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli export yolo `
  --model runs/train/plate_yolo11n/weights/best.pt `
  --format onnx `
  --imgsz 640 `
  --device 0
```

道路语义检测：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli export yolo `
  --model runs/train/road_yolo11n/weights/best.pt `
  --format onnx `
  --imgsz 640 `
  --device 0
```

车牌 OCR：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli export ocr `
  --model runs\ocr\plate_ocr_ctc\best.pt `
  --output runs\ocr\plate_ocr_ctc\best_opset12.onnx `
  --device cpu `
  --opset 12
```

导出的 OCR ONNX 是静态灰度输入，例如 `[1, 1, 32, 144]`，并会生成同名 JSON 保存字符集和预处理配置。

CPU 也能导出：

```powershell
.\.venv\Scripts\python -m trafficrules.cli export yolo `
  --model runs/train/plate_yolo11n_cpu/weights/best.pt `
  --format onnx `
  --imgsz 640 `
  --device cpu
```

导出后先用 ONNX Runtime 在 PC 上测一次，确认输出没坏，再进入 RKNN 转换。

## 转换为 RKNN

### 方案 A：Ultralytics 直接导出 RKNN

适合 YOLO 检测模型。请在 x86 Linux 上运行：

```bash
export PYTHONPATH=src
python -m trafficrules.cli export yolo \
  --model runs/train/plate_yolo11n/weights/best.pt \
  --format rknn \
  --imgsz 640 \
  --device cpu \
  --name rk3588
```

或直接用 Ultralytics：

```bash
yolo export model=runs/train/plate_yolo11n/weights/best.pt format=rknn name=rk3588 imgsz=640
```

注意：官方文档说明 RKNN 导出当前主要支持检测模型；分割、OCR 等模型建议走 ONNX -> RKNN Toolkit2 的手动路线。

### 方案 B：ONNX -> RKNN Toolkit2

本仓库提供转换脚本模板：

```bash
python tools/rknn/convert_onnx_to_rknn.py \
  --onnx runs/train/plate_yolo11n/weights/best.onnx \
  --output models/plate_yolo11n_rk3588.rknn \
  --target rk3588
```

OCR 灰度模型转换示例：

```bash
python tools/rknn/convert_onnx_to_rknn.py \
  --onnx runs/ocr/plate_ocr_ctc/best_opset12.onnx \
  --output models/plate_ocr_ctc_rk3588.rknn \
  --target rk3588 \
  --mean 127.5 \
  --std 127.5
```

INT8 量化需要校准集：

```text
datasets/calibration/000001.jpg
datasets/calibration/000002.jpg
datasets/calibration/000003.jpg
```

生成 `calibration.txt`：

```bash
find datasets/calibration -name "*.jpg" | sort > datasets/calibration.txt
```

量化转换：

```bash
python tools/rknn/convert_onnx_to_rknn.py \
  --onnx runs/train/plate_yolo11n/weights/best.onnx \
  --output models/plate_yolo11n_rk3588_int8.rknn \
  --target rk3588 \
  --quantize \
  --dataset datasets/calibration.txt
```

建议顺序：

```text
先 FP16/非量化模型验证精度
再 INT8 量化验证速度
最后比较误检、漏检、小车牌、夜间场景差异
```

车牌小目标对量化很敏感，校准集必须覆盖真实摄像头、真实距离、真实夜间和逆光画面。

## RK3588 板端烟测

把模型和测试图放到板端：

```bash
scp models/plate_yolo11n_rk3588.rknn rock@rk3588:/opt/trafficrules/models/
scp samples/bus.jpg rock@rk3588:/opt/trafficrules/samples/
```

在板端安装依赖后，先跑通模型加载和单次推理：

```bash
cd /opt/trafficrules
python3 tools/rknn/smoke_test_rknn.py \
  --model models/plate_yolo11n_rk3588.rknn \
  --image samples/bus.jpg \
  --width 640 \
  --height 640
```

OCR 灰度模型烟测：

```bash
python3 tools/rknn/smoke_test_rknn.py \
  --model models/plate_ocr_ctc_rk3588.rknn \
  --image datasets/plate_ocr_synthetic/images/val/val_00000.jpg \
  --width 144 \
  --height 32 \
  --channels 1 \
  --layout nchw \
  --normalize minus_0.5_div_0.5 \
  --ctc-decode \
  --charset runs/ocr/plate_ocr_ctc/charset.txt
```

这个脚本只检查 `.rknn` 能否加载并输出张量；YOLO 检测模型不负责解码和 NMS，OCR 模型可选做 CTC 贪心解码。只要这一步失败，就先不要接入主程序，优先处理 RKNN Runtime、`librknnrt.so`、模型输入尺寸或版本兼容问题。

## 接入本项目

PC 侧验证真实 YOLO 归档：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli demo-yolo image `
  --input samples/bus.jpg `
  --model yolo11n.pt `
  --behavior crossing_solid_line `
  --device 0 `
  --plate-reader hyperlpr3
```

用 ONNX 模型回归验证：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli demo-yolo image `
  --input samples/bus.jpg `
  --model yolo11n.onnx `
  --behavior crossing_solid_line `
  --device 0
```

板端主链路已经接入 RKNN YOLO analyzer，会把 `.rknn` 输出转换成本项目的 `Detection`：

```text
RKNN inference output
  -> YOLO decode
  -> NMS
  -> Detection(label, confidence, bbox_xyxy, track_id, attributes)
  -> AutoEvidenceProcessor
```

接入后仍建议先用 `smoke_test_rknn.py` 验证模型可运行，再用 `auto-run video/camera` 在 RK3588 上验证真实归档闭环。不同 RKNN 导出路径的输出张量可能不同，如检测框异常，需要检查 `models.*.output_format`、`input_size`、`names` 和置信度阈值。

## 疑似违法规则训练与配置

这里的“违规识别训练”不是训练一个直接输出违法代码的模型，而是训练模型看见规则需要的事实。

### 压实线/违反禁止标线

输入事实：

```text
车辆 track_id
车辆底部中心点轨迹
实线位置，来自人工标定、检测或分割
```

规则：

```text
同一 track_id 的轨迹从实线一侧移动到另一侧
  -> crossing_solid_line
  -> 匹配候选违法代码
```

### 红灯越线

输入事实：

```text
红灯状态
停止线位置
车辆底部中心点轨迹
```

规则：

```text
红灯为真，且车辆轨迹越过停止线
  -> red_light_crossing
  -> 匹配一个或多个候选违法代码
```

### 逆行

输入事实：

```text
道路期望通行方向
车辆轨迹方向
持续帧数
```

规则：

```text
车辆运动方向与道路期望方向夹角明显相反，并持续超过阈值
  -> wrong_way
  -> 匹配候选违法代码
```

### 占用专用车道

输入事实：

```text
专用车道区域
车辆类别
车辆轨迹是否持续在该区域内
时间段/地点配置，按部署地规则人工配置
```

规则：

```text
非允许车辆持续处于专用车道区域
  -> dedicated_lane_use
  -> 匹配候选违法代码
```

## 性能建议

RK3588 上要控制推理预算：

```text
车辆检测：每帧或隔帧跑，640 输入。
车牌检测：只对车辆 ROI 跑，不对整帧反复扫。
OCR：只在车牌框稳定后跑，不必每帧跑。
道路语义：停止线/信号灯可低频跑，轨迹规则每帧更新。
视频编码：优先 GStreamer/硬件编码。
事件视频：环形缓存保留原始帧，触发后再导出片段。
```

多车并发不是每辆车都跑一套完整大模型。正确方式是：

```text
单帧一次车辆检测
  -> 得到多个车辆框
  -> 多目标跟踪分配 track_id
  -> 每个 track_id 维护状态
  -> 只对需要的 ROI 跑车牌检测/OCR
  -> 每辆车独立触发候选事件
```

## 验收清单

PC 侧：

- 能用 `pytest` 跑通项目测试。
- 能训练或微调车牌检测 YOLO。
- 能导出 ONNX。
- 能用 `demo-yolo` 生成事件包。
- 能用 ONNX 模型重新接入 `demo-yolo`。

转换侧：

- 能在 x86 Linux 上生成 `.rknn`。
- FP16/非量化模型先通过，再测试 INT8。
- 校准集来自真实摄像头画面。

RK3588 侧：

- `rknnlite.api.RKNNLite` 可导入。
- `.rknn` 能加载。
- 单张图能输出张量。
- 视频流能稳定处理。
- 事件能生成 `meta.json`、三张图、视频片段和 `hash.txt`。
- 复核页面能看到车牌、候选行为、候选违法代码和证据。

## 常见坑

- 把 CUDA 当板端依赖：RK3588 没有 CUDA，部署应走 RKNN/NPU。
- 随机拆相邻帧：同一视频相邻帧同时进 train/val 会造成指标虚高。
- 车牌框太小：整帧 640 下远处车牌可能只有十几个像素，优先车辆 ROI 二阶段检测。
- INT8 校准集太干净：只用白天清晰图会导致夜间、雨天、逆光掉精度。
- RKNN Toolkit2 和板端 Runtime 不匹配：会出现模型加载失败或推理异常。
- 直接输出“违法”：系统只能输出“疑似候选”，最终必须人工复核。
- 第三方违法代码表不等于官方依据：本地违法代码库必须保留来源、更新时间和人工校验状态。

## 参考资料

- Ultralytics Rockchip RKNN 导出文档：`https://docs.ultralytics.com/integrations/rockchip-rknn`
- Rockchip RKNN Toolkit2：`https://github.com/airockchip/rknn-toolkit2`
- Rockchip RKNN Model Zoo：`https://github.com/airockchip/rknn_model_zoo`
- Rockchip LPRNet 示例：`https://github.com/airockchip/rknn_model_zoo/tree/main/examples/LPRNet`
