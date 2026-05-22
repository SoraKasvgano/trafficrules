# trafficrules

车载前向视觉疑似交通违法证据采集与候选违法代码标注原型。

本项目目标是：摄像头朝向前方，系统识别前车、车牌和疑似违法动作，自动归档三张关键图、前后约 10 秒视频、事件元数据，并根据本地违法代码库给出一个或多个候选违法代码。

重要边界：本项目只做辅助采集和复核，不做执法结论。所有自动识别结果都应视为“疑似候选”，最终需要人工复核。

## 当前进度

已经完成这些软件闭环：

```text
行为标签
  -> 本地违法代码库匹配
  -> 支持多违法代码
  -> 生成事件目录
  -> 写入 meta.json
  -> 写入 hash.txt
```

同时已实现视频环形缓存、视频/摄像头手动触发导出接口、规则引擎、复核 Web 服务、事件导出、存储维护和模型适配器骨架。
多目标处理按 `track_id` 管理，同一画面里的前车、左车、右车可以分别维护轨迹并独立触发疑似事件。

真实 YOLO 演示链路已经接入；车牌 OCR 现在有 HyperLPR3 作为 PC 侧验证后端，也有项目内轻量卷积 CTC OCR，可训练、导出 ONNX，并用 PyTorch/ONNX Runtime 推理。真实自训车牌检测/OCR、车道线、停止线和信号灯模型仍需要基于实际数据训练，再做 RK3588 实机联调。

## 快速运行

在 PowerShell 中运行：

```powershell
$env:PYTHONPATH='src'
python -m unittest discover -s tests
```

如需处理真实视频或摄像头，安装视觉依赖：

```powershell
python -m pip install -e ".[vision]"
```

如需训练和导出自训 OCR，安装 OCR 依赖：

```powershell
python -m pip install -e ".[vision,ocr]"
```

查看某个行为标签对应的候选违法代码：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli catalog --behavior crossing_solid_line
```

生成一个模拟疑似事件：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli simulate-event `
  --plate TEST123 `
  --behavior crossing_solid_line `
  --behavior unsafe_lane_change
```

生成结果会写入：

```text
events/YYYY-MM-DD/EVT_时间_随机码_车牌/
  meta.json
  hash.txt
```

如果已经有图片或视频证据，可以传入：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli simulate-event `
  --plate TEST123 `
  --behavior crossing_solid_line `
  --img-before path/to/before.jpg `
  --img-trigger path/to/trigger.jpg `
  --img-after path/to/after.jpg `
  --raw-video path/to/raw.mp4 `
  --annotated-video path/to/annotated.mp4
```

从视频文件按手动触发时间导出证据包：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli process-video `
  --input path/to/input.mp4 `
  --trigger-second 8 `
  --plate TEST123 `
  --behavior crossing_solid_line
```

从摄像头按手动触发时间导出证据包：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli capture-camera `
  --source 0 `
  --trigger-second 8 `
  --plate TEST123 `
  --behavior crossing_solid_line
```

回放模型分析结果 JSON，自动按多车轨迹和规则触发事件：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli replay-analysis --input samples/analysis_replay_multi_vehicle.json
```

使用真实 YOLO 预训练模型对图片演示自动证据归档：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli samples install-demo

python -m trafficrules.cli demo-yolo image `
  --input samples/bus.jpg `
  --model yolo11n.pt `
  --behavior crossing_solid_line `
  --device cpu
```

说明：`demo-yolo` 里的违法行为由参数注入，只用于打通真实模型推理和归档链路；生产环境应由车道线、停止线、信号灯和轨迹规则自动生成。

可选用 HyperLPR3 做 PC 侧车牌 OCR 快速验证：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli plate hyperlpr3 --image samples/bus.jpg

.\.venv-cu\Scripts\python -m trafficrules.cli demo-yolo image `
  --input samples/bus.jpg `
  --model yolo11n.pt `
  --behavior crossing_solid_line `
  --device 0 `
  --plate-reader hyperlpr3
```

注意：HyperLPR3 可能在非中国车牌图片上误识别，结果仍需人工复核；RK3588 最终建议使用自训车牌检测/OCR 并转 RKNN。

生成极小 demo 数据集并验证 YOLO 训练命令：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli dataset create-demo --image samples/bus.jpg --output datasets/vehicle_demo --model yolo11n.pt

python -m trafficrules.cli train yolo --data datasets/vehicle_demo/vehicle_demo.yaml --model yolo11n.pt --epochs 1 --imgsz 320 --batch 1 --device cpu
```

启动本地训练工作台，可以在浏览器中完成新建数据集、上传图片、画框标注、生成合成 smoke 数据、启动 YOLO/OCR 训练和导出 ONNX：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli train-ui --host 127.0.0.1 --port 8770
```

打开：

```text
http://127.0.0.1:8770/
```

训练工作台支持一次选择多张图片批量上传；大批量数据更推荐使用“从本机目录导入”，避免浏览器一次性读取太多图片。不同数据集可以在“当前数据集类别”里单独设置要画的类别，保存后会同步更新 YOLO yaml 和画框下拉框。上传或导入后可以逐张画框保存 YOLO 标签，也可以用“保存并下一张”快速复核。还支持通过 OpenAI 兼容视觉接口做 AI 预标注，默认配置在 `configs/training_ui.json`：

```json
{
  "vlm": {
    "base_url": "http://127.0.0.1:8000/v1",
    "model": "qwen3.5-vl-4b-instruct",
    "api_key_env": "OPENAI_API_KEY"
  }
}
```

本地或局域网里的 Qwen VL、InternVL、MiniCPM-V 等只要提供 `/v1/chat/completions` 兼容接口，就可以作为预标注后端。AI 预标注结果应人工复核后再用于正式训练。

生成合成车牌检测数据集并训练 smoke 模型：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli dataset create-synthetic-plate --output datasets/plate_synthetic --train-count 80 --val-count 20

python -m trafficrules.cli train yolo --data datasets/plate_synthetic/plate_synthetic.yaml --model yolo11n.pt --epochs 1 --imgsz 320 --batch 1 --device cpu --project runs/train --name plate_synthetic_smoke
```

导入 CCPD 车牌数据集：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli dataset import-ccpd --source D:\datasets\CCPD2019\ccpd_base --output datasets/plate_ccpd --max-images 5000
```

训练轻量 CTC 车牌 OCR 并导出 ONNX：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli dataset create-synthetic-ocr `
  --output datasets\plate_ocr_ctc_smoke `
  --train-count 120 `
  --val-count 24

.\.venv-cu\Scripts\python -m trafficrules.cli train ocr `
  --dataset datasets\plate_ocr_ctc_smoke `
  --epochs 20 `
  --batch 16 `
  --image-width 144 `
  --image-height 32 `
  --device 0 `
  --project runs\ocr `
  --name plate_ocr_ctc_smoke

.\.venv-cu\Scripts\python -m trafficrules.cli export ocr `
  --model runs\ocr\plate_ocr_ctc_smoke\best.pt `
  --output runs\ocr\plate_ocr_ctc_smoke\best_opset12.onnx `
  --device cpu `
  --opset 12
```

OCR 推理验证：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli plate ctc `
  --image datasets\plate_ocr_ctc_smoke\images\val\val_00000.jpg `
  --model runs\ocr\plate_ocr_ctc_smoke\best_opset12.onnx `
  --backend onnx
```

一键生成部署包，把程序、配置、违法代码库和模型打成 zip：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli deploy package `
  --output runs\deploy\trafficrules_rk3588.zip `
  --target rk3588 `
  --name trafficrules_rk3588 `
  --plate-model runs\train\plate\weights\best.onnx `
  --ocr-model runs\ocr\plate_ocr_ctc_smoke\best_opset12.onnx `
  --ocr-metadata runs\ocr\plate_ocr_ctc_smoke\best_opset12.json
```

训练工作台页面也有“一键部署打包”区域，填入训练/导出的模型路径后可直接生成部署 zip。

启动本地复核服务：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli review --host 127.0.0.1 --port 8765
```

打开首页后先看摘要和最近事件；事件列表在 `/events`，单条详情在 `/event?dir=...`。

查看事件列表：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli events list
```

导出事件包：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli events export --dir 2026-05-20/EVT_xxx_TEST123 --output exports/event.zip
```

预览旧事件清理：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli maintenance prune --retention-days 30 --min-free-gb 10
```

## 初始行为标签

常用标签包括：

```text
crossing_solid_line       压实线或跨越禁止标线
unsafe_lane_change        变道影响正常行驶
red_light_crossing        疑似违反信号灯通行
wrong_way                 逆向行驶
wrong_lane                不按规定车道行驶
dedicated_lane_use        违规使用专用车道
queue_cutting             排队缓行时穿插
opposite_lane_overtake    借道超车或占用对向车道
```

一个事件可以传入多个行为标签，系统会输出多个候选违法代码。

## 目录结构

```text
configs/              运行配置
data/                 本地违法代码库
events/               本地事件归档输出目录，默认不提交
src/trafficrules/     主程序代码
tests/                自动化测试
todolist.txt          阶段任务清单
AGENTS.md             仓库协作与工程规则
```

## 后续路线

视频输入、环形缓存、前后片段装配、多目标状态、自动触发、规则引擎和事件归档已经完成软件闭环。下一步重点是：用真实车牌和道路语义数据训练模型，导出 ONNX/RKNN，并在 RK3588 实机上验证帧率、温度、NPU 推理和视频写入压力。

硬件上，RK3588 更适合一体化边缘推理；树莓派 5 建议搭配 AI 加速器、NVMe 存储、主动散热和稳定电源。

Python 与 Go 的选型分析见 `docs/python-vs-go.md`。
多车并发处理和性能设计见 `docs/multi-object-performance.md`。
训练与微调说明见 `docs/training.md`。
一键部署包说明见 `docs/deployment-package.md`。
自动记录和视频判定逻辑见 `docs/auto-evidence-logic.md`。
车牌 OCR 数据与训练路线见 `docs/ocr-training.md`。
RK3588 可部署训练教程见 `docs/rk3588-training-tutorial.md`。

导出 ONNX 作为 RKNN 转换前置模型：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli export yolo --model yolo11n.pt --format onnx --imgsz 640 --device 0
```

在 x86 Linux 或 WSL2 Ubuntu 中把 ONNX 转为 RK3588 RKNN：

```bash
python tools/rknn/convert_onnx_to_rknn.py \
  --onnx yolo11n.onnx \
  --output models/yolo11n_rk3588.rknn \
  --target rk3588
```

在 RK3588 板端先做模型加载和单帧推理烟测：

```bash
python3 tools/rknn/smoke_test_rknn.py \
  --model models/yolo11n_rk3588.rknn \
  --image samples/bus.jpg \
  --width 640 \
  --height 640
```
