# 车牌 OCR 数据、训练与导出

## 当前状态

OCR 已经从“数据准备”推进到“轻量深度模型可训练、可导出、可推理”的阶段。

已完成：

- 生成合成 OCR smoke 数据集。
- 从 YOLO 车牌检测框裁剪 OCR 训练图。
- 生成 `train.txt`、`val.txt`、`charset.txt`。
- 提供模板匹配 OCR 后端，用于合成数据和接口烟测。
- 提供轻量卷积 CTC OCR 训练、PyTorch 推理、ONNX Runtime 推理和 ONNX 导出。
- Web 训练工作台可导出 OCR 裁剪集、启动 OCR 训练、导出 OCR ONNX。

仍需完成：

- 用真实车牌数据训练可用模型。
- 将 OCR ONNX 转成 RKNN，并在 RK3588 板端实测。
- OCR RKNN 后端已经接入程序，可通过 `--plate-reader ctc-rknn` 或配置中的 `.rknn` OCR 模型自动选择；板端模型转换和烟测仍需在 RK3588 上完成。

## OCR 数据格式

推荐结构：

```text
datasets/plate_ocr/
  images/
    train/
    val/
  train.txt
  val.txt
  charset.txt
  meta.json
```

`train.txt` 示例：

```text
images/train/000001.jpg 粤B12345
images/train/000002.jpg 粤A8D888
```

`charset.txt` 是训练集中出现的字符集合，每个字符只需出现一次。中文省份简称也按单字符写入。

## 生成合成 OCR smoke 数据

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli dataset create-synthetic-ocr `
  --output datasets\plate_ocr_ctc_smoke `
  --train-count 120 `
  --val-count 24 `
  --plate-length 6
```

说明：合成 OCR 数据默认使用英文和数字字符，只用于验证 OCR 训练链路，不代表真实中文车牌能力。

## 从车牌检测数据裁剪 OCR 数据

前提：已有 YOLO 车牌检测数据集：

```text
datasets/plate_det/
  images/train/
  labels/train/
  images/val/
  labels/val/
  ocr_train.txt
  ocr_val.txt
```

导出 OCR 裁剪集：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli dataset export-ocr-crops `
  --dataset datasets\plate_det `
  --output datasets\plate_ocr `
  --crop-width 160 `
  --crop-height 48
```

如果数据来自 CCPD，`import-ccpd` 会自动生成 `ocr_train.txt` 和 `ocr_val.txt`，可以直接裁剪。

## 训练轻量 CTC OCR

安装训练依赖：

```powershell
.\.venv-cu\Scripts\python -m pip install -e ".[vision,ocr]"
```

GPU 训练：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli train ocr `
  --dataset datasets\plate_ocr_ctc_smoke `
  --epochs 20 `
  --batch 16 `
  --image-width 144 `
  --image-height 32 `
  --device 0 `
  --project runs\ocr `
  --name plate_ocr_ctc_smoke
```

CPU 训练也可用，把 `--device 0` 改成 `--device cpu` 即可，只是速度更慢。

本机 smoke 结果：

```text
runs\ocr\plate_ocr_ctc_smoke\best.pt
runs\ocr\plate_ocr_ctc_smoke\last.pt
runs\ocr\plate_ocr_ctc_smoke\metrics.json
```

合成验证集在 20 轮后达到过 `val_exact_accuracy = 1.0`。这只证明模型和训练流程跑通，不代表真实道路车牌精度。

## 导出 ONNX

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli export ocr `
  --model runs\ocr\plate_ocr_ctc_smoke\best.pt `
  --output runs\ocr\plate_ocr_ctc_smoke\best_opset12.onnx `
  --device cpu `
  --opset 12
```

导出时会同时生成：

```text
best_opset12.onnx
best_opset12.json
```

JSON 里保存字符集、输入尺寸、输入名、输出名和归一化方式。当前 smoke 模型是静态输入 `[1, 1, 32, 144]`，输出 `[1, 36, 字符数+1]`。

## 推理验证

PyTorch checkpoint 推理：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli plate ctc `
  --image datasets\plate_ocr_ctc_smoke\images\val\val_00000.jpg `
  --model runs\ocr\plate_ocr_ctc_smoke\best.pt `
  --backend torch `
  --device cpu
```

ONNX Runtime 推理：

```powershell
$env:PYTHONPATH='src'
.\.venv-cu\Scripts\python -m trafficrules.cli plate ctc `
  --image datasets\plate_ocr_ctc_smoke\images\val\val_00000.jpg `
  --model runs\ocr\plate_ocr_ctc_smoke\best_opset12.onnx `
  --backend onnx
```

本机 smoke 读图结果示例：

```text
车牌：7CKK1C
置信度：0.9603
```

## RK3588 转换路线

在 x86 Linux 或 WSL2 Ubuntu 的 RKNN-Toolkit2 环境中转换：

```bash
python tools/rknn/convert_onnx_to_rknn.py \
  --onnx runs/ocr/plate_ocr_ctc_smoke/best_opset12.onnx \
  --output models/plate_ocr_ctc_smoke_rk3588.rknn \
  --target rk3588 \
  --mean 127.5 \
  --std 127.5
```

在 RK3588 板端做灰度 OCR 烟测：

```bash
python3 tools/rknn/smoke_test_rknn.py \
  --model models/plate_ocr_ctc_smoke_rk3588.rknn \
  --image datasets/plate_ocr_ctc_smoke/images/val/val_00000.jpg \
  --width 144 \
  --height 32 \
  --channels 1 \
  --layout nchw \
  --normalize minus_0.5_div_0.5 \
  --ctc-decode \
  --charset runs/ocr/plate_ocr_ctc_smoke/charset.txt
```

实际转换时，是否把归一化放在 RKNN `mean/std` 里，还是放在板端预处理里，需要以板端输出一致性为准。建议先用不量化 FP16/FP32 RKNN 跑通，再做 INT8 量化。

## 真实部署建议

- 不建议把 HyperLPR3 当 RK3588 最终方案。
- 不建议把模板 OCR 当真实识别方案。
- 当前 CTC OCR 是项目内可控的第一版轻量方案，适合继续训练真实数据并转 RKNN。
- OCR 不必每帧运行，应在车牌框稳定时运行，并对同一 `track_id` 做多帧投票。
- 真实数据要覆盖昼夜、雨雾、逆光、运动模糊、遮挡、不同省份和新能源车牌。
