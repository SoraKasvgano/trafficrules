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
