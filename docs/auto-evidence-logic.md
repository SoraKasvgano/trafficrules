# 自动记录车牌与疑似违法证据的判定逻辑

## 结论

程序要自动记录车牌号、三张图和前后视频，不能只靠单张图片判断。正确链路是：

```text
视频流
  -> 每帧车辆检测
  -> 多目标跟踪 track_id
  -> 车牌检测 + OCR，更新该 track_id 的最佳车牌
  -> 车道线/停止线/红灯/专用车道等道路语义
  -> 轨迹跨线、越线、逆行等时序规则
  -> 触发疑似事件
  -> 从环形缓存取前几秒 + 继续收集后几秒
  -> 保存 img_before / img_trigger / img_after / raw_before_after.mp4 / annotated.mp4 / meta.json
```

所以“判定视频”本质上是：对连续帧中的同一辆车进行轨迹分析，而不是对某一帧直接下结论。

## 什么时候自动保存

当前项目的自动保存条件是：

```text
同一 track_id 的车辆
  有可用轨迹历史
  规则引擎产生至少一个疑似行为
  行为置信度达到阈值
  该行为不在冷却期内
  -> 生成 VehicleEventCandidate
  -> 触发证据片段装配和归档
```

归档由 `AutoEvidenceProcessor` 串联完成：

```text
FrameAnalyzer
  -> StreamingProcessor
  -> MultiVehicleEventManager
  -> EvidenceClipAssembler
  -> EvidenceRecorder
  -> EventArchive
```

## 车牌号怎么记录

每辆车都有独立状态：

```text
track_id
plate
plate_confidence
最近 10 秒分析历史
每个行为的上次触发时间
```

OCR 不是每帧都必须跑。推荐策略：

```text
车辆检测到后
  -> 在车辆 ROI 内找车牌
  -> 车牌框稳定后 OCR
  -> 如果新 OCR 置信度更高，就更新该 track_id 的 plate
  -> 事件触发时使用该 track_id 当前最佳车牌
```

如果触发时没有可靠车牌，事件仍应保存，但车牌写为 `UNKNOWN`，供人工复核补录。

## 视频违法如何判定

### 压实线/违反禁止标线

需要：

- 同一 `track_id` 的车辆底部中心点轨迹。
- 实线位置，来自人工标定、检测或分割。

判定：

```text
上一帧车辆底部中心点和当前帧车辆底部中心点
  连线跨越 solid_line
  -> crossing_solid_line
```

### 红灯越线

需要：

- 红灯状态。
- 停止线位置。
- 同一 `track_id` 的车辆轨迹。

判定：

```text
traffic_light_red == true
  且车辆底部中心点轨迹越过 stop_line
  -> red_light_crossing
```

### 逆行

需要：

- 道路期望方向。
- 同一 `track_id` 的运动方向。

判定：

```text
车辆运动方向与道路期望方向明显相反
  且持续超过阈值
  -> wrong_way
```

## 当前项目已经做到什么

已完成：

- 视频/摄像头读取。
- 最近 N 秒环形缓存。
- 自动触发后的前后片段装配。
- 三张图和视频证据归档。
- `meta.json` 写入车牌、行为、候选违法代码、模型版本、来源。
- 多目标按 `track_id` 独立维护状态。
- 规则引擎支持压实线、红灯越线、逆行、专用车道等候选行为。
- HyperLPR3 可选 OCR 后端，用于 PC 侧验证。
- 训练工作台支持抽帧、批量上传、AI 预标注、人工修框、训练和 ONNX 导出。

未真正完成：

- 自训可部署 RK3588 的车牌 OCR 模型。
- 真实车牌检测模型的道路数据训练。
- 真实车道线/停止线/信号灯模型。
- RKNN 推理适配器接入主程序。
- RK3588 实机长时间帧率、温度、NPU、视频写入验证。

## OCR 模型状态

现在 OCR 已经具备可训练的轻量模型闭环，但真实道路精度和 RK3588 实机部署仍待验证。

当前状态：

```text
HyperLPR3
  -> 已接入
  -> 可做 PC 侧快速验证
  -> 不建议作为 RK3588 最终部署方案

OCR 数据工具
  -> 已支持合成 OCR smoke 数据
  -> 已支持从 YOLO 车牌框裁剪 OCR 数据
  -> 已支持模板 OCR smoke 识别

轻量 CTC OCR
  -> 已支持 PyTorch 训练
  -> 已支持 PyTorch/ONNX Runtime 推理
  -> 已支持静态 ONNX 导出
  -> RKNN 转换和板端实测待完成
```

最终方案建议：

```text
车牌检测 YOLO/RKNN
  -> 裁剪车牌图
  -> 轻量 CTC OCR 或 LPRNet
  -> ONNX
  -> RKNN
  -> RK3588 NPU 或 CPU 小模型推理
```

训练工作台现在可以帮你准备 OCR 前置数据、导出 OCR 裁剪集、启动 OCR 训练和导出 OCR ONNX。真实部署前仍需要用真实行车数据训练，并在 RK3588 上确认 RKNN 输出一致。

## 推荐下一步

1. 用训练工作台从真实行车视频抽帧。
2. 用 VLM 对车牌框预标注。
3. 人工修正车牌框。
4. 训练真实车牌检测模型。
5. 增加车牌裁剪导出工具，生成 OCR 训练清单。
6. 将 OCR ONNX 转为 RKNN，并做板端 CTC 解码烟测。
7. 在 RK3588 上接入车牌检测 RKNN + OCR RKNN。

## 道路语义检测接入状态

当前 `RoadSceneObserver` 已支持两种道路事实来源：

- 人工/配置给定的 `RoadScene`：适合固定摄像头或调试。
- 模型检测输出的动态道路语义：`lane_line`、`solid_line`、`stop_line`、`traffic_light_red`、`traffic_sign*`。

处理方式：

```text
YOLO/RKNN 道路语义检测框
  -> RoadSceneObserver 更新 solid_lines / stop_lines / red_light_active / traffic_signs
  -> 同一帧车辆检测框由 tracker 分配 track_id
  -> 车辆底部中心点轨迹与 RoadScene 几何事实计算 crossing_solid_line / red_light_crossing / wrong_way
  -> MultiVehicleEventManager 按 track_id 生成 VehicleEventCandidate
```

新增 `CompositeFrameAnalyzer` 可把车辆模型、车牌模型、道路语义模型、交通标志模型的检测结果合并成同一帧 `FrameAnalysis`，后续只需把真实 ONNX/RKNN 分析器接入组合分析器即可。