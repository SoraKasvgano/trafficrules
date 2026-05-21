# 一键部署包

训练工作台和 CLI 都支持把程序、配置、违法代码库和模型打成一个 zip 部署包。

## CLI 打包

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli deploy package `
  --output runs\deploy\trafficrules_rk3588.zip `
  --target rk3588 `
  --name trafficrules_rk3588 `
  --vehicle-model runs\train\vehicle\weights\best.onnx `
  --plate-model runs\train\plate\weights\best.onnx `
  --road-model runs\train\road\weights\best.onnx `
  --ocr-model runs\ocr\plate_ocr_ctc\best_opset12.onnx `
  --ocr-metadata runs\ocr\plate_ocr_ctc\best_opset12.json
```

也可以传入 RKNN 模型：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli deploy package `
  --output runs\deploy\trafficrules_rk3588.zip `
  --target rk3588 `
  --plate-model models\plate_detector.rknn `
  --ocr-model models\plate_ocr.rknn `
  --ocr-metadata runs\ocr\plate_ocr_ctc\charset.txt
```

额外模型可用 `--model role=path` 传入，例如：

```powershell
--model traffic_light=models\traffic_light.rknn
```

## Web 工作台打包

启动训练工作台：

```powershell
$env:PYTHONPATH='src'
python -m trafficrules.cli train-ui --host 127.0.0.1 --port 8770
```

在页面里按顺序完成：

```text
1. 新建或导入数据集
2. 标注/AI 预标注/人工复核
3. 训练 YOLO 检测模型
4. 训练或导出 OCR 模型
5. 在“一键部署打包”区域填写模型路径
6. 点击“生成一键部署包”
```

打包任务会出现在任务日志中，结果里会显示 zip 路径。

## 部署包结构

```text
trafficrules_rk3588/
  app/
    src/
    configs/
      deploy.json
    data/
    docs/
    tools/rknn/
  models/
    vehicle_detector/
    plate_detector/
    road_semantics/
    plate_ocr/
    plate_ocr_metadata/
  scripts/
    install_linux.sh
    run_review.sh
    run_rknn_smoke.sh
  manifest.json
  README_DEPLOY.md
```

`manifest.json` 会记录目标平台、打包时间、模型角色和模型路径。`app/configs/deploy.json` 会把模型路径写入配置，便于后续主程序读取。

## 板端安装

在 RK3588 或 Linux 目标机：

```bash
unzip trafficrules_rk3588.zip
cd trafficrules_rk3588
bash scripts/install_linux.sh
```

启动本地复核 Web：

```bash
bash scripts/run_review.sh
```

默认端口是 `8765`。

## 当前边界

- 部署包已经能打包程序、配置、模型和脚本。
- RKNN 模型仍需要先在 x86 Linux/WSL2 的 RKNN-Toolkit2 环境转换，或用 Ultralytics 的 RKNN 导出。
- 实时主链路接入 RKNN analyzer 后，部署包会继续扩展为“上电自动采集和自动归档”的完整包。
- 自动识别只输出疑似候选，仍需人工复核。
