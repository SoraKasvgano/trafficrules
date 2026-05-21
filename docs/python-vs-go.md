# Python 与 Go 技术选型

## 推荐结论

当前阶段继续使用 Python 更合适。原因不是 Python 性能最好，而是视觉算法、模型转换、OpenCV、YOLO、OCR、RKNN/ONNX 工具链在 Python 生态里更完整，原型迭代成本最低。

## Python 不一定慢在哪里

本项目的性能关键路径主要是：

- 视频采集与编码。
- 模型推理。
- 图片缩放与绘制。
- 存储写入。

这些工作不应该用 Python 逐像素循环完成，而应交给 OpenCV/GStreamer、NPU/GPU、RKNN、ONNX Runtime 或底层 C/C++ 库。Python 主要负责调度、规则判断、归档和复核服务，开销通常不是第一瓶颈。

## Go 是否可行

Go 可行，尤其适合：

- 长期运行的守护进程。
- HTTP 复核服务。
- 事件归档、索引、上传。
- 多路视频任务编排。

但 Go 做视觉推理会遇到这些成本：

- YOLO、OCR、RKNN 示例和社区资料比 Python 少。
- OpenCV Go 绑定可用，但部署和交叉编译成本更高。
- RKNN C API 需要 cgo 封装，调试复杂度会上升。
- 算法团队和模型工具链通常仍围绕 Python。

## 推荐演进路线

第一阶段：Python 完成 MVP 和算法验证。

第二阶段：把推理封装成独立适配器，优先使用 RKNN/ONNX 等底层加速。

第三阶段：如果 Python 调度成为瓶颈，再把视频采集、编码、归档或服务层拆成 Go/C++ 进程。

第四阶段：通过本地 IPC、HTTP 或 ZeroMQ 连接 Python 规则层与 Go/C++ 热路径。

这样能先做出东西，又保留后续性能优化空间。

