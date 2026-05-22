# 一键部署包

训练工作台和 CLI 都支持把程序、配置、违法代码库和模型打成一个 zip 部署包。

## CLI 打包

Windows 下推荐直接运行根目录的：

```bat
Build.bat
```

默认会生成：

```text
runs\deploy\trafficrules_rk3588.zip
```

`Build.bat` 会读取 `configs\default.json` 中 `models.*.path` 配置的模型路径，并自动把这些模型复制进部署包。你也可以传参数：

```bat
Build.bat runs\deploy\my_rk3588.zip my_rk3588 configs\deploy_rk3588.json data\violation_codes.json
```

手动 CLI 打包也可以：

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
  install_and_start.sh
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
    install_armbian_rk3588.sh
    install_linux.sh
    check_runtime.sh
    run_auto_camera.sh
    run_review.sh
    install_systemd.sh
    trafficrules-auto.service
    run_rknn_smoke.sh
  manifest.json
  README_DEPLOY.md
```

`manifest.json` 会记录目标平台、打包时间、模型角色和模型路径。`app/configs/deploy.json` 会把模型路径写入配置，便于后续主程序读取。

仓库里的 `deploy/` 目录是源码模板目录，里面主要是 systemd/logrotate 模板。正常部署不需要复制整个仓库，也不需要单独复制 `deploy/`；只复制 `runs/deploy/*.zip` 这个部署包即可。

## 板端安装

在 RK3588 或 Linux 目标机：

```bash
unzip trafficrules_rk3588.zip
cd trafficrules_rk3588
bash install_and_start.sh
```

这是推荐入口。它会自动安装基础依赖、创建 Python 环境、安装 systemd 开机自启服务并启动自动采集。

如果需要手动排错，RK3588 上的 Armbian 可以分步运行：

```bash
bash scripts/install_armbian_rk3588.sh
bash scripts/check_runtime.sh
```

这个脚本会安装常见系统依赖、创建 venv、安装 `trafficrules[runtime]`，并检查 `/dev/rknpu*` 和 RKNNLite 是否可用。RKNNLite 的 wheel 仍需与你的 Armbian/内核/RKNN runtime 版本匹配；如果检查失败，先安装开发板厂商或 Rockchip 对应版本的 `rknn-toolkit-lite2`。

启动本地复核 Web：

```bash
bash scripts/run_review.sh
```

默认首页是 `/`，会先显示事件摘要和最近事件卡片；事件列表在 `/events`，单条复核详情在 `/event?dir=...`。

默认端口是 `8765`。

启动摄像头自动采集：

```bash
bash scripts/run_auto_camera.sh
```

该脚本会读取 `app/configs/deploy.json` 里的模型路径。常用环境变量：

```bash
TRAFFICRULES_CAMERA_SOURCE=0
TRAFFICRULES_AUTO_DEVICE=cpu
TRAFFICRULES_EXPECTED_TRAFFIC_VECTOR=0,1
```

安装为开机自启：

```bash
sudo bash scripts/install_systemd.sh
sudo systemctl start trafficrules-auto.service
journalctl -u trafficrules-auto.service -f
```

## 当前边界

- 部署包已经能打包程序、配置、模型和脚本。
- 部署包根目录包含 `install_and_start.sh`，这是推荐的一键入口；`scripts/` 下的脚本主要用于排错和高级配置。
- Armbian/RK3588 部署包包含 `install_armbian_rk3588.sh` 和 `check_runtime.sh`，可完成基础依赖安装与运行时检查。
- 部署包已经包含 `run_auto_camera.sh` 和 systemd 安装脚本，可启动摄像头自动采集服务。
- OCR 模型如果配置为 `.rknn`，自动采集会选择 `ctc-rknn` 后端；需要板端安装 RKNNLite。
- 车辆、车牌、道路语义检测模型如果配置为 `.rknn`，自动采集会选择 RKNN YOLO 检测后端；`models.*.input_size`、`names`、`layout`、`normalize`、`output_format` 会从配置读取。
- RKNN 模型仍需要先在 x86 Linux/WSL2 的 RKNN-Toolkit2 环境转换，或用 Ultralytics 的 RKNN 导出。
- 真实板端仍需做 RK3588 烟测，确认 RKNN 输出格式、量化精度、NMS 阈值、帧率、温度和视频写入压力。
- 自动识别只输出疑似候选，仍需人工复核。
