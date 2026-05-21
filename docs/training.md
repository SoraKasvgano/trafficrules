# 训练与微调说明

## 当前可跑通的训练管线

本项目已提供一个极小 demo 训练流程，用于验证环境和命令是否工作：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli samples install-demo
python -m trafficrules.cli dataset create-demo --image samples/bus.jpg --output datasets/vehicle_demo --model yolo11n.pt

$env:PYTHONPATH='src'
python -m trafficrules.cli train yolo --data datasets/vehicle_demo/vehicle_demo.yaml --model yolo11n.pt --epochs 1 --imgsz 320 --batch 1 --device cpu
```

这个 demo 数据集来自预训练 YOLO 的伪标注，只能证明训练链路跑通，不能代表真实精度。

## 真正需要训练的模型

优先级建议：

1. 车牌检测模型：输入整帧或车辆 ROI，输出车牌框。
2. 车牌 OCR 模型：输入车牌裁剪图，输出车牌号码和置信度。
3. 车道线/停止线/信号灯模型：输出道路语义，供规则引擎判断。
4. 特定违法行为模型：只在规则难以表达时再考虑。

车辆检测不建议一开始重训，COCO 预训练 YOLO 已经能识别 car/bus/truck/motorcycle，先用它打通系统。

PC 侧快速验证车牌 OCR 可以使用 HyperLPR3：

```powershell
.\.venv-cu\Scripts\python -m pip install hyperlpr3
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli plate hyperlpr3 --image samples/bus.jpg
.\.venv-cu\Scripts\python -m trafficrules.cli demo-yolo image --input samples/bus.jpg --model yolo11n.pt --behavior crossing_solid_line --device 0 --plate-reader hyperlpr3
```

注意：HyperLPR3 在非中国车牌图片上可能误识别，只能作为接口烟测和 PC 快速验证。RK3588 最终部署仍建议使用自训轻量车牌检测/OCR 并转 RKNN。

完整的 RK3588 可部署训练流程，包括数据采集、标注、ONNX 导出、RKNN 转换、板端烟测和规则引擎设计，见 `docs/rk3588-training-tutorial.md`。

## 本地训练工作台

除了 CLI，本项目也提供面向新手的本地 Web 训练工作台：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli train-ui --host 127.0.0.1 --port 8770
```

打开 `http://127.0.0.1:8770/` 后，可以完成：

- 新建 YOLO 数据集。
- 批量上传图片。
- 从本机目录批量导入图片，适合几千张以上的抽帧数据。
- 从视频直接抽帧导入数据集。
- 在浏览器中画车牌框并保存 YOLO 标签。
- 保存并切换到下一张，适合人工复核流水线。
- 用 OpenAI 兼容 VLM 接口对当前图片或当前 split 批量预标注。
- 生成合成车牌/道路语义 smoke 数据。
- 导入 CCPD 文件名标注。
- 启动 YOLO 训练。
- 导出 ONNX。

合成数据只用于验证训练链路，不代表真实道路精度。真实模型仍应使用行车记录仪视角数据、CCPD 等公开数据和人工复核后的本地数据训练。

### VLM 自动预标注配置

默认配置文件是 `configs/training_ui.json`：

```json
{
  "vlm": {
    "base_url": "http://127.0.0.1:8000/v1",
    "model": "qwen3.5-vl-4b-instruct",
    "api_key_env": "OPENAI_API_KEY",
    "api_key": "",
    "timeout_seconds": 90,
    "min_confidence": 0.25
  }
}
```

推荐把密钥放在环境变量，不要写进仓库：

```powershell
$env:OPENAI_API_KEY='你的本地或云端兼容接口密钥'
```

兼容接口需要支持：

```text
POST /v1/chat/completions
messages[].content 中的 image_url data URL
```

AI 预标注只负责节省人工画框时间，不能直接当高质量训练集使用。建议流程是：

```text
批量上传图片
  -> AI 批量预标注
  -> 人工逐张复核和修框
  -> 训练
  -> 验证误检/漏检
  -> 回到标注继续补数据
```

## 数据要求

车牌检测数据建议使用 YOLO 格式：

```text
dataset/
  images/
    train/
    val/
  labels/
    train/
    val/
  plate.yaml
```

`plate.yaml`：

```yaml
path: /abs/path/to/dataset
train: images/train
val: images/val
nc: 1
names: ['license_plate']
```

标签文件：

```text
0 center_x center_y width height
```

坐标均为 0-1 归一化。

## Web 工作台类别设置

不同数据集可以使用不同类别。网页里有两个位置：

- 新建数据集时，在“类别列表”里填写初始类别，逗号分隔。
- 选中已有数据集后，在“当前数据集类别”里修改类别并保存。

保存后会更新该数据集的 YOLO yaml，“当前要画的类别”下拉框也会刷新。

常用示例：

```text
车牌检测：license_plate
车辆检测：vehicle, car, bus, truck, motorcycle
道路语义：solid_line, stop_line, traffic_light_red, traffic_light_green, bus_lane_mark
```

注意：如果数据集已经有标注，修改类别顺序会影响原有 `class_id` 的含义。建议只追加新类别；如果需要重排类别，先确认旧标签是否要同步调整。

## OCR 数据准备

生成合成 OCR smoke 数据：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli dataset create-synthetic-ocr --output datasets/plate_ocr_synthetic --train-count 200 --val-count 50
```

从 YOLO 车牌检测数据集裁剪 OCR 训练图：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli dataset export-ocr-crops --dataset datasets/plate_det --output datasets/plate_ocr
```

模板 OCR smoke 识别：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli plate template --image datasets/plate_ocr_synthetic/images/val/val_00000.jpg
```

训练轻量 CTC OCR：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli train ocr `
  --dataset datasets/plate_ocr_synthetic `
  --epochs 20 `
  --batch 16 `
  --image-width 144 `
  --image-height 32 `
  --device cpu `
  --project runs/ocr `
  --name plate_ocr_ctc
```

导出 OCR ONNX：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli export ocr `
  --model runs/ocr/plate_ocr_ctc/best.pt `
  --output runs/ocr/plate_ocr_ctc/best_opset12.onnx `
  --opset 12
```

完整说明见 `docs/ocr-training.md`。

## 参考项目怎么用

`xiaozhou-alt/Car_Plate_Recognition` 对本项目最有价值的是两阶段车牌方案：

- YOLOv8 做车牌位置检测。
- MobileNetV2 + LSTM + 注意力做车牌字符识别。
- CCPD2019 数据结构、`plate_info.csv`、YOLO 标签格式和训练参数可借鉴。

`Qengineering/Traffic-Counter-Rock5C` 对本项目最有价值的是 RK3588 部署工程：

- ByteTrack 多目标跟踪。
- JSON 配置。
- RTSP 输入。
- MQTT/JSON 消息。
- MJPEG 远程预览。
- 调试画面和计数边界线。

本项目目前不直接复制两者代码，只吸收架构和数据格式，避免许可证和代码耦合问题。

## GPU 状态

当前本机有两个可用环境：

```text
.venv     CPU 稳定环境，可运行 YOLO 推理、事件归档、demo 训练。
.venv-cu  CUDA 环境，PyTorch CUDA 12.8 可识别 RTX 5070 Ti，并已完成 YOLO 1 epoch 训练烟测。
```

已验证：

```text
torch 2.11.0+cu128
CUDA:0 NVIDIA GeForce RTX 5070 Ti
ONNX Runtime providers: TensorRTExecutionProvider、CUDAExecutionProvider、CPUExecutionProvider
```

官方 PyTorch 安装方式仍以 `https://pytorch.org/get-started/locally/` 为准。
