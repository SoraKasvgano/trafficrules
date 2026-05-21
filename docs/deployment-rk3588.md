# RK3588 部署说明

## 推荐定位

RK3588 适合作为一体化车载边缘设备：视频采集、NPU 推理、证据归档和本地复核都可以放在同一台设备上。

## 建议配置

- RK3588 / RK3588S 开发板。
- 8GB 或更高内存。
- NVMe 或高速 eMMC 存储，避免长期写入压垮 TF 卡。
- 支持硬件 ISP 的 MIPI 摄像头，或稳定的 USB 摄像头。
- 车载降压电源、主动散热、掉电保护。

## 软件步骤

1. 安装 Python 3.11+、OpenCV、GStreamer。
2. 准备 RKNN Toolkit2 开发环境。
3. 将 YOLO、车牌检测、OCR 模型转换为 RKNN。
4. 用 `trafficrules process-video` 先验证视频文件闭环。
5. 再接摄像头输入和实时推理。

## 运行示例

```bash
export PYTHONPATH=src
python -m trafficrules.cli process-video \
  --input samples/test.mp4 \
  --trigger-second 8 \
  --plate TEST123 \
  --behavior crossing_solid_line
```

## 风险

- NPU 推理不是唯一瓶颈，视频解码、编码、存储写入同样会影响帧率。
- 高温会导致降频，车载环境必须做散热。
- RKNN 模型转换后需要重新校验精度，不能只看 PC 上的模型效果。

