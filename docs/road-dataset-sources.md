# 道路违法行为素材与模型数据源

本项目不建议直接训练“违法/不违法”黑盒分类模型。更稳妥的路线是训练可复核的视觉事实模型，再由 `track_id` 轨迹和规则引擎生成“疑似违法候选”。

## 需要采集的视觉事实

| 疑似行为 | 关键视觉事实 | 推荐素材/标注 |
| --- | --- | --- |
| 压实线/违反禁止标线 | 车辆轨迹、实线/禁止标线 | 车道线折线/分割，必要时人工标定实线 |
| 红灯越线 | 车辆轨迹、停止线、红灯状态 | 停止线框/线段、信号灯颜色框 |
| 不按规定车道/导向车道 | 车辆轨迹、车道方向、地面导向箭头 | 车道线、导向箭头、车道方向配置 |
| 占用公交/专用车道 | 车辆轨迹、专用车道文字/区域 | `bus_lane_mark`、专用车道区域多边形 |
| 逆行 | 车辆轨迹、道路规定方向 | 道路方向标定 + 轨迹方向 |

## 已开始采集的公开素材

当前已有小批量 Wikimedia Commons 道路图片样本：

```text
datasets/raw/road_public_assets/wikimedia/images/
datasets/raw/road_public_assets/wikimedia/source_manifest.json
```

这些图片主要用于初筛和标注工作台测试。`source_manifest.json` 已保存页面 URL、图片 URL、作者、许可证和待复核状态。训练前需要人工检查画面是否真的包含目标类别。

采集命令：

```powershell
.\.venv\Scripts\python tools\datasets\collect_wikimedia_road_assets.py --limit 2 --sleep 3 "traffic light China road" "bus lane China"
```

## TuSimple Lane

用户提供的数据源：

```text
https://opendatalab.org.cn/OpenDataLab/tusimple_lane/explore/main
```

TuSimple Lane 适合训练/验证车道线检测或车道线几何模型。它的原始标注是车道线折线点，不是 YOLO 检测框。

OpenDataLab 页面是前端应用，公开 HTML 没有直接裸下载链接。当前建议：

1. 在 OpenDataLab 页面登录并下载 TuSimple Lane 原始数据。
2. 解压到例如：`datasets/raw/tusimple_lane/`。
3. 确认目录下有 `label_data_*.json` 和 `clips/.../*.jpg`。
4. 运行导入命令：

```powershell
.\.venv\Scripts\python -m trafficrules.cli dataset import-tusimple-lane `
  --source datasets\raw\tusimple_lane `
  --output datasets\tusimple_lane_yolo `
  --max-images 2000
```

导入器会输出：

```text
datasets/tusimple_lane_yolo/tusimple_lane_yolo.yaml
datasets/tusimple_lane_yolo/lane_polylines.jsonl
datasets/tusimple_lane_yolo/images/train|val
datasets/tusimple_lane_yolo/labels/train|val
```

`lane_polylines.jsonl` 保留真实折线点，后续适合训练专门车道线模型；YOLO `lane_line` 框标注先用于道路语义检测烟测。


## CULane

CULane 适合补充复杂道路车道线场景，例如多车道、遮挡、夜间、城市道路和高速/快速路。数据体量较大，建议由用户在官方/镜像页面确认许可条款后下载。

建议解压目录：

```text
datasets/raw/culane/
```

常见目录结构：

```text
datasets/raw/culane/list/train_gt.txt
datasets/raw/culane/list/val_gt.txt
datasets/raw/culane/driver_*/.../*.jpg
datasets/raw/culane/driver_*/.../*.lines.txt
```

下载后运行：

```powershell
.\.venv\Scripts\python -m trafficrules.cli dataset import-culane `
  --source datasets\raw\culane `
  --output datasets\culane_lane_yolo `
  --max-images 5000 `
  --from-archives
```

导入器会输出：

```text
datasets/culane_lane_yolo/culane_lane_yolo.yaml
datasets/culane_lane_yolo/lane_polylines.jsonl
datasets/culane_lane_yolo/images/train|val
datasets/culane_lane_yolo/labels/train|val
```

已验证压缩包直读小样本：

```text
datasets/culane_lane_yolo_sample/culane_lane_yolo.yaml
训练图片：14，验证图片：4，车道线：61
```

第一阶段可以用 `lane_line` YOLO 框模型跑通道路语义检测；后续应优先使用 `lane_polylines.jsonl` 训练更适合车道线的折线/分割模型。


## TT100K 2021

本地已放置：

```text
datasets/raw/tt100k_2021.zip
```

TT100K 用于训练中国交通标志检测模型，适合补充禁令标志、指示标志、限速标志等视觉事实。当前导入器支持直接从 zip 读取 `annotations_all.json` 和图片，不需要完整解压。

类别频次检查：

```powershell
.\.venv\Scripts\python -m trafficrules.cli dataset summarize-tt100k `
  --archive datasets\raw\tt100k_2021.zip `
  --top-k 30
```

抽样导入：

```powershell
.\.venv\Scripts\python -m trafficrules.cli dataset import-tt100k `
  --archive datasets\raw\tt100k_2021.zip `
  --output datasets\tt100k_sign_yolo_sample `
  --max-images 200 `
  --min-objects-per-class 100
```

已验证小样本输出：

```text
datasets/tt100k_sign_yolo_sample/tt100k_sign_yolo.yaml
训练图片：160，验证图片：40，目标：459，类别：45
```

后续训练时建议先用高频类别烟测，再根据项目需要把类别合并成更粗的交通事实，例如 `prohibition_sign`、`speed_limit_sign`、`direction_sign`，降低边缘模型类别压力。

## 下一批建议数据源

- TuSimple Lane：车道线折线，优先级高。
- CULane：更复杂车道线场景，数据较大。
- BDD100K：车辆、信号灯、车道/道路场景丰富，通常需要账号和条款确认。
- TT100K / 中国交通标志数据：适合禁令标志、指示标志检测。
- 自采行车记录仪视频：最贴近最终设备，但必须脱敏，避免提交真实车牌和位置。
## 已完成的道路语义训练烟测

### CULane lane_line 烟测

数据：

```text
datasets/culane_lane_yolo_sample/culane_lane_yolo.yaml
```

模型：

```text
runs/detect/runs/train/culane_lane_yolo11n_smoke/weights/best.pt
runs/detect/runs/train/culane_lane_yolo11n_smoke/weights/best.onnx
```

结果：3 epoch，小样本链路可跑通；由于仅 18 张有效样本，指标只用于验证格式，不用于生产。

### TT100K 高频 5 类交通标志烟测

数据：

```text
datasets/tt100k_sign_top5_yolo/tt100k_sign_yolo.yaml
```

类别：`pn`、`pne`、`i5`、`p11`、`pl40`。

模型：

```text
runs/detect/runs/train/tt100k_sign_top5_yolo11n_smoke/weights/best.pt
runs/detect/runs/train/tt100k_sign_top5_yolo11n_smoke/weights/best.onnx
```

结果：5 epoch，验证集约 `P=0.592`、`R=0.431`、`mAP50=0.480`、`mAP50-95=0.287`。这是训练链路烟测，不代表完整交通标志生产精度。

后续建议：

- CULane 扩到至少 5000-20000 张，优先训练折线/分割模型，而不是长期依赖 YOLO 框。
- TT100K 先按违法规则需要合并成粗类别，例如禁令、限速、指示、警告，减少 RK3588 端类别压力。
- ONNX 模型下一步转 RKNN，并在 RK3588 上做 NPU 烟测。