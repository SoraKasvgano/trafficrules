# 架构说明

## 总体链路

```text
摄像头/视频文件
  -> 视频读取
  -> 最近 N 秒环形缓存
  -> 检测与跟踪适配器
  -> 规则引擎
  -> 候选违法代码匹配
  -> 前后证据片段装配
  -> 事件证据包归档
  -> 本地人工复核
```

## 关键边界

- YOLO、车牌 OCR、车道线检测只产生视觉事实，不直接定责。
- 规则引擎根据连续帧观测结果生成“疑似行为”。
- 违法代码库根据疑似行为输出一个或多个候选代码。
- 证据片段装配器在触发时保留前置缓存，并等待后置窗口满足后导出三图和视频。
- 人工复核负责确认车牌、行为、证据是否足够。

## 自动处理主循环

`AutoEvidenceProcessor` 是自动化主循环的代码骨架：

```text
VideoFrame
  -> FrameAnalyzer
  -> SimpleIoUTracker / ByteTrack / OC-SORT
  -> RoadSceneObserver
  -> MultiVehicleEventManager
  -> EvidenceClipAssembler
  -> OpenCVClipExporter
  -> EvidenceRecorder
```

真实部署时只需要替换 `FrameAnalyzer` 和 `EvidenceAssetExporter` 的具体实现。

## Python 与性能策略

项目当前使用 Python，是为了快速把算法、证据归档、复核流程跑通。性能关键路径不应依赖 Python 逐像素处理，而应交给：

- OpenCV/GStreamer 读取和编码视频。
- RK3588 NPU、Hailo、ONNX Runtime、TensorRT 或 RKNN 执行推理。
- 多进程或队列隔离采集、推理、归档。
- 必要时用 C++/Go/Rust 实现热路径服务。

推荐路线是先用 Python 完成 MVP，再把性能瓶颈模块替换为硬件加速或独立服务。
