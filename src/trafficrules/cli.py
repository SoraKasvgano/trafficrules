from __future__ import annotations

import argparse
from pathlib import Path

from .analysis_replay import run_analysis_replay
from .auto_run import AutoRunOptions, run_auto_video
from .benchmark import benchmark_multi_object
from .behavior_coverage import check_behavior_catalog_coverage, known_behavior_tags, uncovered_behavior_tags
from .config import load_config
from .culane_tools import import_culane_archives, import_culane_dataset
from .dataset_tools import (
    create_synthetic_plate_dataset,
    create_synthetic_ocr_dataset,
    create_synthetic_road_dataset,
    create_vehicle_demo_dataset,
    extract_video_frames_to_dataset,
    export_ocr_crops_from_yolo_dataset,
    import_ccpd_plate_dataset,
    import_ccpd_plate_dataset_from_zip,
)
from .deployment_package import create_deployment_package
from .demo_yolo import process_demo_image, process_demo_video
from .export import export_yolo_model
from .event_archive import DEFAULT_ASSET_NAMES, EventArchive
from .maintenance import EventMaintenance
from .ocr_training import export_ocr_to_onnx, train_ocr_ctc
from .pipeline import TrafficRulesPipeline
from .plate import (
    HyperLPR3PlateReader,
    read_onnx_ctc_plate_from_file,
    read_plate_from_file,
    read_template_plate_from_file,
    read_torch_ctc_plate_from_file,
)
from .review import EventStore, run_review_server
from .sample_assets import install_ultralytics_demo_assets
from .training_ui import run_training_ui
from .tt100k_tools import import_tt100k_dataset, summarize_tt100k_categories
from .tusimple_tools import import_tusimple_lane_dataset
from .video_processor import process_camera_manual_trigger, process_video_file_manual_trigger
from .violation_catalog import ViolationCatalog
from .violation_catalog_tools import build_catalog_from_icauto_html
from .training import train_yolo_detector


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trafficrules",
        description="车载前向视觉疑似违法证据采集与候选代码标注原型。",
    )
    parser.add_argument("--config", default="configs/default.json", help="配置文件路径。")
    parser.add_argument("--catalog", default="data/violation_codes.json", help="违法代码库路径。")

    subparsers = parser.add_subparsers(dest="command", required=True)

    catalog_parser = subparsers.add_parser("catalog", help="查看本地违法代码库。")
    catalog_parser.add_argument("--behavior", help="按行为标签筛选候选违法代码。")

    coverage_parser = subparsers.add_parser("behavior-coverage", help="检查行为标签是否能映射到候选违法代码。")
    coverage_parser.add_argument(
        "--include-known-labels",
        action="store_true",
        help="同时检查已定义但当前规则引擎暂未输出的预留行为标签。",
    )

    catalog_build_parser = subparsers.add_parser(
        "catalog-build-icauto",
        help="从已缓存的 icauto HTML 生成完整候选违法代码库。",
    )
    catalog_build_parser.add_argument("--html", default="data/icauto_daima.html", help="已缓存的 icauto HTML 路径。")
    catalog_build_parser.add_argument(
        "--output",
        default="data/violation_codes_full.json",
        help="输出违法代码库 JSON 路径。",
    )

    simulate_parser = subparsers.add_parser("simulate-event", help="生成一个模拟疑似事件。")
    simulate_parser.add_argument("--plate", required=True, help="车牌号，例如 粤B12345。")
    simulate_parser.add_argument(
        "--behavior",
        action="append",
        required=True,
        help="行为标签，可重复传入，例如 crossing_solid_line。",
    )
    simulate_parser.add_argument("--plate-confidence", type=float, default=1.0, help="车牌识别置信度。")
    for slot in DEFAULT_ASSET_NAMES:
        simulate_parser.add_argument(f"--{slot.replace('_', '-')}", help=f"证据文件路径：{slot}")

    video_parser = subparsers.add_parser("process-video", help="从视频文件按手动触发时间导出证据包。")
    video_parser.add_argument("--input", required=True, help="输入视频文件路径。")
    video_parser.add_argument("--trigger-second", type=float, required=True, help="疑似违法触发秒数。")
    video_parser.add_argument("--plate", required=True, help="车牌号或临时占位。")
    video_parser.add_argument(
        "--behavior",
        action="append",
        required=True,
        help="行为标签，可重复传入。",
    )

    camera_parser = subparsers.add_parser("capture-camera", help="从摄像头按手动触发时间导出证据包。")
    camera_parser.add_argument("--source", help="摄像头编号或 GStreamer 管线，默认读取配置。")
    camera_parser.add_argument("--trigger-second", type=float, required=True, help="启动后第几秒触发。")
    camera_parser.add_argument("--plate", required=True, help="车牌号或临时占位。")
    camera_parser.add_argument("--behavior", action="append", required=True, help="行为标签，可重复传入。")

    replay_parser = subparsers.add_parser("replay-analysis", help="回放模型分析 JSON，自动触发并归档事件。")
    replay_parser.add_argument("--input", required=True, help="分析结果 JSON 路径。")

    auto_run_parser = subparsers.add_parser("auto-run", help="使用多模型自动分析视频/摄像头并归档疑似事件。")
    auto_run_subparsers = auto_run_parser.add_subparsers(dest="auto_run_command", required=True)
    auto_run_video = auto_run_subparsers.add_parser("video", help="对视频文件运行自动疑似违法识别闭环。")
    auto_run_video.add_argument("--input", required=True, help="输入视频路径。")
    auto_run_video.add_argument("--vehicle-model", help="车辆检测 YOLO 模型路径；不填则读取配置 models.vehicle_detector.path。")
    auto_run_video.add_argument("--road-model", help="道路语义模型路径，例如 CULane/停止线/信号灯模型。")
    auto_run_video.add_argument("--sign-model", help="交通标志模型路径，例如 TT100K 训练模型。")
    auto_run_video.add_argument("--plate-model", help="车牌检测模型路径。")
    auto_run_video.add_argument("--confidence", type=float, default=0.35, help="默认检测置信度。")
    auto_run_video.add_argument("--road-confidence", type=float, help="道路语义检测置信度。")
    auto_run_video.add_argument("--sign-confidence", type=float, help="交通标志检测置信度。")
    auto_run_video.add_argument("--plate-confidence", type=float, help="车牌检测置信度。")
    auto_run_video.add_argument("--device", help="推理设备，例如 cpu、0。")
    auto_run_video.add_argument("--max-frames", type=int, help="最多处理帧数；调试时建议先设 300。")
    auto_run_video.add_argument(
        "--plate-reader",
        choices=["none", "unknown", "hyperlpr3", "ctc-onnx", "ctc-torch", "ctc-rknn"],
        default="unknown",
        help="车牌 OCR 后端；unknown 只记录 UNKNOWN，适合先验证行为归档。",
    )
    auto_run_video.add_argument("--ocr-model", help="CTC OCR 模型路径，支持 .onnx 或 .pt。")
    auto_run_video.add_argument("--ocr-metadata", help="OCR ONNX 元数据 JSON 或字符集文件。")
    auto_run_video.add_argument("--ocr-device", default="cpu", help="ctc-torch 的 PyTorch 推理设备。")
    auto_run_video.add_argument("--ocr-interval-frames", type=int, default=5, help="每隔多少帧尝试一次 OCR。")
    auto_run_video.add_argument(
        "--expected-traffic-vector",
        help="画面中的正常行驶方向向量，例如 0,1；用于逆行候选判断。",
    )
    auto_run_camera = auto_run_subparsers.add_parser("camera", help="对摄像头运行自动疑似违法识别闭环。")
    auto_run_camera.add_argument("--source", help="摄像头编号或 GStreamer 管线，默认读取配置。")
    auto_run_camera.add_argument("--vehicle-model", help="车辆检测 YOLO 模型路径；不填则读取配置 models.vehicle_detector.path。")
    auto_run_camera.add_argument("--road-model", help="道路语义模型路径，例如 CULane/停止线/信号灯模型。")
    auto_run_camera.add_argument("--sign-model", help="交通标志模型路径，例如 TT100K 训练模型。")
    auto_run_camera.add_argument("--plate-model", help="车牌检测模型路径。")
    auto_run_camera.add_argument("--confidence", type=float, default=0.35, help="默认检测置信度。")
    auto_run_camera.add_argument("--road-confidence", type=float, help="道路语义检测置信度。")
    auto_run_camera.add_argument("--sign-confidence", type=float, help="交通标志检测置信度。")
    auto_run_camera.add_argument("--plate-confidence", type=float, help="车牌检测置信度。")
    auto_run_camera.add_argument("--device", help="推理设备，例如 cpu、0。")
    auto_run_camera.add_argument("--max-frames", type=int, help="最多处理帧数；不传则持续到视频源结束。")
    auto_run_camera.add_argument(
        "--plate-reader",
        choices=["none", "unknown", "hyperlpr3", "ctc-onnx", "ctc-torch", "ctc-rknn"],
        default="unknown",
        help="车牌 OCR 后端。",
    )
    auto_run_camera.add_argument("--ocr-model", help="CTC OCR 模型路径，支持 .onnx 或 .pt。")
    auto_run_camera.add_argument("--ocr-metadata", help="OCR ONNX 元数据 JSON 或字符集文件。")
    auto_run_camera.add_argument("--ocr-device", default="cpu", help="ctc-torch 的 PyTorch 推理设备。")
    auto_run_camera.add_argument("--ocr-interval-frames", type=int, default=5, help="每隔多少帧尝试一次 OCR。")
    auto_run_camera.add_argument(
        "--expected-traffic-vector",
        help="画面中的正常行驶方向向量，例如 0,1；用于逆行候选判断。",
    )

    demo_parser = subparsers.add_parser("demo-yolo", help="使用真实 YOLO 模型演示自动证据归档。")
    demo_subparsers = demo_parser.add_subparsers(dest="demo_command", required=True)
    demo_image = demo_subparsers.add_parser("image", help="对图片运行 YOLO 并生成演示事件。")
    demo_image.add_argument("--input", required=True, help="输入图片路径。")
    demo_image.add_argument("--model", default="yolo11n.pt", help="YOLO 模型路径或名称。")
    demo_image.add_argument("--behavior", action="append", required=True, help="演示行为标签，可重复。")
    demo_image.add_argument("--confidence", type=float, default=0.35, help="检测置信度。")
    demo_image.add_argument("--device", help="推理设备，例如 cpu、0。")
    demo_image.add_argument("--plate-prefix", default="DEMO", help="演示车牌前缀。")
    demo_image.add_argument(
        "--plate-reader",
        choices=["demo", "hyperlpr3"],
        default="demo",
        help="车牌识别后端；demo 使用占位车牌，hyperlpr3 使用可选 OCR。",
    )
    demo_image.add_argument("--max-targets", type=int, default=3, help="最多对几辆车生成事件。")

    demo_video = demo_subparsers.add_parser("video", help="对视频运行 YOLO 并生成演示事件。")
    demo_video.add_argument("--input", required=True, help="输入视频路径。")
    demo_video.add_argument("--model", default="yolo11n.pt", help="YOLO 模型路径或名称。")
    demo_video.add_argument("--behavior", action="append", required=True, help="演示行为标签，可重复。")
    demo_video.add_argument("--confidence", type=float, default=0.35, help="检测置信度。")
    demo_video.add_argument("--device", help="推理设备，例如 cpu、0。")
    demo_video.add_argument("--plate-prefix", default="DEMO", help="演示车牌前缀。")
    demo_video.add_argument(
        "--plate-reader",
        choices=["demo", "hyperlpr3"],
        default="demo",
        help="车牌识别后端；demo 使用占位车牌，hyperlpr3 使用可选 OCR。",
    )
    demo_video.add_argument("--max-targets", type=int, default=3, help="最多对几辆车生成事件。")
    demo_video.add_argument("--max-frames", type=int, default=120, help="最多处理视频帧数。")

    samples_parser = subparsers.add_parser("samples", help="样例素材工具。")
    samples_subparsers = samples_parser.add_subparsers(dest="samples_command", required=True)
    install_demo = samples_subparsers.add_parser("install-demo", help="复制 ultralytics 内置 demo 图片到 samples/。")
    install_demo.add_argument("--output", default="samples", help="输出目录。")

    events_parser = subparsers.add_parser("events", help="查看本地事件。")
    events_subparsers = events_parser.add_subparsers(dest="events_command", required=True)
    list_parser = events_subparsers.add_parser("list", help="列出事件。")
    list_parser.add_argument("--date", help="按日期筛选，格式 YYYY-MM-DD。")
    list_parser.add_argument("--plate", help="按车牌筛选。")
    list_parser.add_argument("--status", help="按复核状态筛选。")
    list_parser.add_argument("--behavior", help="按行为标签筛选。")
    export_parser = events_subparsers.add_parser("export", help="导出复核后的事件包 zip。")
    export_parser.add_argument("--dir", required=True, help="事件相对目录，可从 events list 获取。")
    export_parser.add_argument("--output", required=True, help="输出 zip 路径。")

    review_parser = subparsers.add_parser("review", help="启动本地人工复核服务。")
    review_parser.add_argument("--host", help="监听地址，默认读取配置。")
    review_parser.add_argument("--port", type=int, help="监听端口，默认读取配置。")

    train_ui_parser = subparsers.add_parser("train-ui", help="启动本地训练、标注和导出工作台。")
    train_ui_parser.add_argument("--host", default="127.0.0.1", help="监听地址。")
    train_ui_parser.add_argument("--port", type=int, default=8770, help="监听端口。")
    train_ui_parser.add_argument("--datasets-dir", default="datasets", help="数据集目录。")
    train_ui_parser.add_argument("--runs-dir", default="runs", help="训练输出目录。")
    train_ui_parser.add_argument("--ui-config", default="configs/training_ui.json", help="训练工作台配置文件。")

    maintenance_parser = subparsers.add_parser("maintenance", help="事件归档维护。")
    maintenance_subparsers = maintenance_parser.add_subparsers(dest="maintenance_command", required=True)
    prune_parser = maintenance_subparsers.add_parser("prune", help="按保留天数清理旧事件。")
    prune_parser.add_argument("--retention-days", type=int, help="保留天数，默认读取配置。")
    prune_parser.add_argument("--min-free-gb", type=float, help="最低可用磁盘空间 GB，默认读取配置。")
    prune_parser.add_argument("--confirm", action="store_true", help="真正删除；不传时只预览。")

    benchmark_parser = subparsers.add_parser("benchmark", help="运行本地性能基准。")
    benchmark_subparsers = benchmark_parser.add_subparsers(dest="benchmark_command", required=True)
    multi_parser = benchmark_subparsers.add_parser("multi-object", help="测试多目标状态和规则后处理性能。")
    multi_parser.add_argument("--frames", type=int, default=1000, help="模拟帧数。")
    multi_parser.add_argument("--tracks", type=int, default=10, help="每帧模拟车辆数。")

    dataset_parser = subparsers.add_parser("dataset", help="数据集工具。")
    dataset_subparsers = dataset_parser.add_subparsers(dest="dataset_command", required=True)
    demo_dataset = dataset_subparsers.add_parser("create-demo", help="用样例图生成极小 YOLO demo 数据集。")
    demo_dataset.add_argument("--image", required=True, help="样例图片路径。")
    demo_dataset.add_argument("--output", default="datasets/vehicle_demo", help="输出数据集目录。")
    demo_dataset.add_argument("--model", default="yolo11n.pt", help="用于伪标注的 YOLO 模型。")
    demo_dataset.add_argument("--confidence", type=float, default=0.25, help="伪标注检测置信度。")
    plate_synth = dataset_subparsers.add_parser("create-synthetic-plate", help="生成合成车牌检测数据集。")
    plate_synth.add_argument("--output", default="datasets/plate_synthetic", help="输出数据集目录。")
    plate_synth.add_argument("--train-count", type=int, default=80, help="训练图片数量。")
    plate_synth.add_argument("--val-count", type=int, default=20, help="验证图片数量。")
    road_synth = dataset_subparsers.add_parser("create-synthetic-road", help="生成合成道路语义检测数据集。")
    road_synth.add_argument("--output", default="datasets/road_synthetic", help="输出数据集目录。")
    road_synth.add_argument("--train-count", type=int, default=80, help="训练图片数量。")
    road_synth.add_argument("--val-count", type=int, default=20, help="验证图片数量。")
    ccpd_import = dataset_subparsers.add_parser("import-ccpd", help="把 CCPD 文件名标注转换为 YOLO 车牌数据集。")
    ccpd_import.add_argument("--source", required=True, help="CCPD 图片目录。")
    ccpd_import.add_argument("--output", default="datasets/plate_ccpd", help="输出数据集目录。")
    ccpd_import.add_argument("--max-images", type=int, help="最多导入图片数量。")
    ccpd_import.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例。")
    ccpd_zip_import = dataset_subparsers.add_parser("import-ccpd-zip", help="从 CCPD zip/tar 直接抽样转换为 YOLO 车牌数据集。")
    ccpd_zip_import.add_argument("--archive", required=True, help="CCPD zip、tar 或 tar.xz 压缩包路径。")
    ccpd_zip_import.add_argument("--output", default="datasets/plate_ccpd", help="输出数据集目录。")
    ccpd_zip_import.add_argument("--max-images", type=int, default=2000, help="最多导入图片数量。")
    ccpd_zip_import.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例。")
    ccpd_zip_import.add_argument("--seed", type=int, default=2029, help="抽样随机种子。")
    ccpd_zip_import.add_argument(
        "--include-keyword",
        action="append",
        default=[],
        help="只导入路径包含该关键词的图片，可重复；例如 ccpd_green/train。",
    )
    tusimple_import = dataset_subparsers.add_parser("import-tusimple-lane", help="把 TuSimple Lane 折线标注转换为车道线训练数据。")
    tusimple_import.add_argument("--source", required=True, help="TuSimple 原始数据目录，包含 label_data_*.json。")
    tusimple_import.add_argument("--output", default="datasets/tusimple_lane_yolo", help="输出数据集目录。")
    tusimple_import.add_argument("--max-images", type=int, help="最多导入图片数量。")
    tusimple_import.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例。")
    tusimple_import.add_argument("--seed", type=int, default=2030, help="随机种子。")
    culane_import = dataset_subparsers.add_parser("import-culane", help="把 CULane 折线标注转换为车道线训练数据。")
    culane_import.add_argument("--source", required=True, help="CULane 原始数据目录，包含 list/*.txt 和 .lines.txt。")
    culane_import.add_argument("--output", default="datasets/culane_lane_yolo", help="输出数据集目录。")
    culane_import.add_argument("--max-images", type=int, help="最多导入图片数量。")
    culane_import.add_argument("--val-ratio", type=float, default=0.2, help="没有 val 列表时的验证集比例。")
    culane_import.add_argument("--seed", type=int, default=2031, help="随机种子。")
    culane_import.add_argument("--from-archives", action="store_true", help="直接从 source 下的 CULane tar.gz 抽样导入，避免完整解压。")
    tt100k_import = dataset_subparsers.add_parser("import-tt100k", help="把 TT100K 交通标志标注转换为 YOLO 数据集。")
    tt100k_import.add_argument("--archive", required=True, help="TT100K zip 路径，例如 datasets/raw/tt100k_2021.zip。")
    tt100k_import.add_argument("--output", default="datasets/tt100k_sign_yolo", help="输出数据集目录。")
    tt100k_import.add_argument("--max-images", type=int, default=3000, help="最多导入图片数量。")
    tt100k_import.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例。")
    tt100k_import.add_argument("--seed", type=int, default=2032, help="随机种子。")
    tt100k_import.add_argument("--min-objects-per-class", type=int, default=20, help="自动保留类别的最低标注数。")
    tt100k_import.add_argument("--include-category", action="append", default=[], help="只导入指定类别，可重复。")
    tt100k_summary = dataset_subparsers.add_parser("summarize-tt100k", help="统计 TT100K 交通标志类别频次。")
    tt100k_summary.add_argument("--archive", required=True, help="TT100K zip 路径。")
    tt100k_summary.add_argument("--top-k", type=int, default=30, help="显示前 K 个类别。")
    extract_frames = dataset_subparsers.add_parser("extract-frames", help="从视频抽帧到 YOLO 数据集图片目录。")
    extract_frames.add_argument("--input", required=True, help="输入视频路径。")
    extract_frames.add_argument("--output", default="datasets/plate_manual", help="输出数据集目录。")
    extract_frames.add_argument("--split", choices=["train", "val"], default="train", help="写入 train 或 val。")
    extract_frames.add_argument("--fps", type=float, default=2.0, help="抽帧 FPS。")
    extract_frames.add_argument("--max-frames", type=int, help="最多抽取帧数。")
    extract_frames.add_argument("--prefix", help="输出图片文件名前缀。")
    extract_frames.add_argument("--classes", default="license_plate", help="新建 yaml 时使用的类别，逗号分隔。")
    ocr_synth = dataset_subparsers.add_parser("create-synthetic-ocr", help="生成合成车牌 OCR smoke 数据集。")
    ocr_synth.add_argument("--output", default="datasets/plate_ocr_synthetic", help="输出 OCR 数据集目录。")
    ocr_synth.add_argument("--train-count", type=int, default=200, help="训练图片数量。")
    ocr_synth.add_argument("--val-count", type=int, default=50, help="验证图片数量。")
    ocr_synth.add_argument("--plate-length", type=int, default=6, help="合成车牌字符数。")
    ocr_synth.add_argument("--charset", default="123456789ABCDEFGHJKLMNPRTUVWY", help="合成字符集。")
    ocr_crops = dataset_subparsers.add_parser("export-ocr-crops", help="从 YOLO 车牌框裁剪 OCR 数据集。")
    ocr_crops.add_argument("--dataset", required=True, help="输入 YOLO 车牌检测数据集目录。")
    ocr_crops.add_argument("--output", default="datasets/plate_ocr", help="输出 OCR 数据集目录。")
    ocr_crops.add_argument("--crop-width", type=int, default=160, help="OCR 裁剪宽度。")
    ocr_crops.add_argument("--crop-height", type=int, default=48, help="OCR 裁剪高度。")
    ocr_crops.add_argument("--padding-ratio", type=float, default=0.08, help="车牌框扩边比例。")
    ocr_crops.add_argument("--label-source", help="可选 OCR 标签清单，格式：图片路径 车牌号。")

    train_parser = subparsers.add_parser("train", help="训练/微调模型。")
    train_subparsers = train_parser.add_subparsers(dest="train_command", required=True)
    train_yolo = train_subparsers.add_parser("yolo", help="训练 YOLO 检测模型。")
    train_yolo.add_argument("--data", required=True, help="YOLO 数据集 yaml。")
    train_yolo.add_argument("--model", default="yolo11n.pt", help="初始模型。")
    train_yolo.add_argument("--epochs", type=int, default=1, help="训练轮数。")
    train_yolo.add_argument("--imgsz", type=int, default=320, help="输入尺寸。")
    train_yolo.add_argument("--batch", type=int, default=1, help="批大小。")
    train_yolo.add_argument("--device", default="cpu", help="训练设备，例如 cpu、0。")
    train_yolo.add_argument("--project", default="runs/train", help="训练输出目录。")
    train_yolo.add_argument("--name", default="vehicle_demo", help="训练 run 名称。")
    train_ocr = train_subparsers.add_parser("ocr", help="训练轻量 CTC 车牌 OCR 模型。")
    train_ocr.add_argument("--dataset", required=True, help="OCR 数据集目录，包含 train.txt、val.txt、charset.txt。")
    train_ocr.add_argument("--train-manifest", help="训练清单路径，默认 dataset/train.txt。")
    train_ocr.add_argument("--val-manifest", help="验证清单路径，默认 dataset/val.txt。")
    train_ocr.add_argument("--charset", help="字符集路径，默认 dataset/charset.txt；不存在时从清单推导。")
    train_ocr.add_argument("--epochs", type=int, default=10, help="训练轮数。")
    train_ocr.add_argument("--batch", type=int, default=16, help="批大小。")
    train_ocr.add_argument("--lr", type=float, default=1e-3, help="学习率。")
    train_ocr.add_argument("--image-width", type=int, default=160, help="OCR 输入宽度。")
    train_ocr.add_argument("--image-height", type=int, default=48, help="OCR 输入高度。")
    train_ocr.add_argument("--device", default="cpu", help="训练设备，例如 cpu、0。")
    train_ocr.add_argument("--project", default="runs/ocr", help="训练输出目录。")
    train_ocr.add_argument("--name", default="plate_ocr_ctc", help="训练 run 名称。")
    train_ocr.add_argument("--workers", type=int, default=0, help="DataLoader workers，Windows 默认建议 0。")

    export_parser = subparsers.add_parser("export", help="模型导出工具。")
    export_subparsers = export_parser.add_subparsers(dest="export_command", required=True)
    export_yolo = export_subparsers.add_parser("yolo", help="导出 YOLO 模型为 ONNX/RKNN 等格式。")
    export_yolo.add_argument("--model", required=True, help="输入 YOLO 模型路径。")
    export_yolo.add_argument("--format", default="onnx", help="导出格式，例如 onnx、rknn。")
    export_yolo.add_argument("--imgsz", type=int, default=640, help="导出输入尺寸。")
    export_yolo.add_argument("--device", help="导出设备，例如 cpu、0。")
    export_yolo.add_argument("--half", action="store_true", help="使用 FP16 导出。")
    export_yolo.add_argument("--no-simplify", action="store_true", help="关闭 ONNX simplify。")
    export_yolo.add_argument("--name", help="RKNN 目标平台名称，例如 rk3588。")
    export_ocr = export_subparsers.add_parser("ocr", help="导出自训 OCR checkpoint 为 ONNX。")
    export_ocr.add_argument("--model", required=True, help="输入 OCR best.pt/last.pt。")
    export_ocr.add_argument("--output", help="输出 ONNX 路径，默认与模型同名 .onnx。")
    export_ocr.add_argument("--device", default="cpu", help="导出设备。")
    export_ocr.add_argument("--opset", type=int, default=12, help="ONNX opset。")

    deploy_parser = subparsers.add_parser("deploy", help="部署包工具。")
    deploy_subparsers = deploy_parser.add_subparsers(dest="deploy_command", required=True)
    deploy_package = deploy_subparsers.add_parser("package", help="一键打包程序、配置和模型为部署 zip。")
    deploy_package.add_argument("--output", default="runs/deploy/trafficrules_deploy.zip", help="输出 zip 路径。")
    deploy_package.add_argument("--target", default="rk3588", help="目标平台，例如 rk3588、raspberry-pi、pc。")
    deploy_package.add_argument("--name", default="trafficrules_deploy", help="部署包根目录名称。")
    deploy_package.add_argument("--vehicle-model", help="车辆检测模型路径。")
    deploy_package.add_argument("--plate-model", help="车牌检测模型路径。")
    deploy_package.add_argument("--road-model", help="道路语义/信号灯模型路径。")
    deploy_package.add_argument("--ocr-model", help="车牌 OCR 模型路径。")
    deploy_package.add_argument("--ocr-metadata", help="OCR ONNX 元数据 JSON 或字符集文件路径。")
    deploy_package.add_argument(
        "--model",
        action="append",
        default=[],
        help="额外模型，格式 role=path，可重复传入。",
    )
    deploy_package.add_argument("--deploy-config", default="configs/default.json", help="基础配置文件。")
    deploy_package.add_argument("--deploy-catalog", default="data/violation_codes.json", help="违法代码库。")
    deploy_package.add_argument("--no-docs", action="store_true", help="不打包 docs 文档。")

    plate_parser = subparsers.add_parser("plate", help="车牌识别工具。")
    plate_subparsers = plate_parser.add_subparsers(dest="plate_command", required=True)
    plate_hyperlpr = plate_subparsers.add_parser("hyperlpr3", help="使用 HyperLPR3 识别图片车牌。")
    plate_hyperlpr.add_argument("--image", required=True, help="输入图片路径。")
    plate_template = plate_subparsers.add_parser("template", help="使用模板匹配 OCR 识别合成车牌。")
    plate_template.add_argument("--image", required=True, help="输入车牌裁剪图片路径。")
    plate_template.add_argument("--plate-length", type=int, default=6, help="车牌字符数。")
    plate_template.add_argument("--charset", default="123456789ABCDEFGHJKLMNPRTUVWY", help="字符集。")
    plate_ctc = plate_subparsers.add_parser("ctc", help="使用自训 CTC OCR 识别车牌裁剪图。")
    plate_ctc.add_argument("--image", required=True, help="输入车牌裁剪图片路径。")
    plate_ctc.add_argument("--model", required=True, help="OCR 模型路径，支持 .pt 或 .onnx。")
    plate_ctc.add_argument("--backend", choices=["auto", "torch", "onnx"], default="auto", help="推理后端。")
    plate_ctc.add_argument("--metadata", help="ONNX 元数据 JSON，默认与 ONNX 同名。")
    plate_ctc.add_argument("--device", default="cpu", help="PyTorch 推理设备。")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = load_config(args.config)
    catalog = ViolationCatalog.load(args.catalog)

    if args.command == "catalog":
        return handle_catalog(args, catalog)
    if args.command == "behavior-coverage":
        return handle_behavior_coverage(args, catalog)
    if args.command == "catalog-build-icauto":
        return handle_catalog_build_icauto(args)
    if args.command == "simulate-event":
        return handle_simulate_event(args, config, catalog)
    if args.command == "process-video":
        return handle_process_video(args, config, catalog)
    if args.command == "capture-camera":
        return handle_capture_camera(args, config, catalog)
    if args.command == "replay-analysis":
        return handle_replay_analysis(args, config, catalog)
    if args.command == "auto-run":
        return handle_auto_run(args, config, catalog)
    if args.command == "demo-yolo":
        return handle_demo_yolo(args, config, catalog)
    if args.command == "samples":
        return handle_samples(args)
    if args.command == "events":
        return handle_events(args, config)
    if args.command == "review":
        return handle_review(args, config)
    if args.command == "train-ui":
        return handle_train_ui(args)
    if args.command == "maintenance":
        return handle_maintenance(args, config)
    if args.command == "benchmark":
        return handle_benchmark(args, catalog)
    if args.command == "dataset":
        return handle_dataset(args)
    if args.command == "train":
        return handle_train(args)
    if args.command == "export":
        return handle_export(args)
    if args.command == "deploy":
        return handle_deploy(args)
    if args.command == "plate":
        return handle_plate(args)

    parser.error(f"未知命令：{args.command}")
    return 2


def handle_catalog(args: argparse.Namespace, catalog: ViolationCatalog) -> int:
    if args.behavior:
        codes = catalog.match_behavior_tags([args.behavior])
        if not codes:
            print(f"未找到行为标签对应的候选违法代码：{args.behavior}")
            return 0
        for item in codes:
            print(f"{item.code}\t{item.title}\t匹配行为：{','.join(item.matched_behavior_tags)}")
        return 0

    for item in catalog.list_codes():
        print(f"{item.code}\t{item.title}\t行为标签：{','.join(item.behavior_tags)}")
    return 0


def handle_catalog_build_icauto(args: argparse.Namespace) -> int:
    output = build_catalog_from_icauto_html(args.html, args.output)
    built = ViolationCatalog.load(output)
    tagged = sum(1 for item in built.entries if item.behavior_tags)
    print(f"已生成候选违法代码库：{output}")
    print(f"共 {len(built.entries)} 条代码，其中 {tagged} 条已自动推断行为标签。")
    print("来源为第三方页面缓存，仅作候选说明；正式使用前仍需官方或地方权威来源复核。")
    return 0


def handle_behavior_coverage(args: argparse.Namespace, catalog: ViolationCatalog) -> int:
    tags = known_behavior_tags() if args.include_known_labels else None
    items = check_behavior_catalog_coverage(catalog, tags)
    for item in items:
        status = "已覆盖" if item.covered else "未覆盖"
        codes = ",".join(item.codes[:8]) if item.codes else "-"
        if len(item.codes) > 8:
            codes += f",...(+{len(item.codes) - 8})"
        print(f"{status}\t{item.tag}\t{item.label}\t候选代码数：{item.code_count}\t{codes}")

    missing = uncovered_behavior_tags(items)
    if missing:
        print("未覆盖行为标签：" + ",".join(missing))
        return 1
    print("全部检查的行为标签都已映射到候选违法代码。")
    return 0


def handle_simulate_event(
    args: argparse.Namespace,
    config,
    catalog: ViolationCatalog,
) -> int:
    archive = EventArchive(
        root=config.storage.events_dir,
        hash_algorithm=config.storage.hash_algorithm,
    )
    pipeline = TrafficRulesPipeline(catalog=catalog, archive=archive)

    assets = {}
    for slot in DEFAULT_ASSET_NAMES:
        value = getattr(args, slot)
        if value:
            assets[slot] = Path(value)

    result = pipeline.create_manual_event(
        plate=args.plate,
        behavior_tags=list(args.behavior),
        plate_confidence=args.plate_confidence,
        model_versions={
            name: str(value.get("version", "unconfigured"))
            for name, value in config.models.items()
            if isinstance(value, dict)
        },
        assets=assets,
    )
    print(f"已生成疑似事件目录：{result.event_dir}")
    print(f"元数据：{result.metadata_path}")
    print(f"哈希：{result.hash_path}")
    return 0


def handle_process_video(args: argparse.Namespace, config, catalog: ViolationCatalog) -> int:
    event_dir = process_video_file_manual_trigger(
        input_path=args.input,
        trigger_second=args.trigger_second,
        plate=args.plate,
        behavior_tags=list(args.behavior),
        config=config,
        catalog=catalog,
    )
    print(f"已从视频生成疑似事件目录：{event_dir}")
    return 0


def handle_events(args: argparse.Namespace, config) -> int:
    if args.events_command == "list":
        store = EventStore(config.storage.events_dir)
        records = store.list_events(date=args.date, plate=args.plate, status=args.status, behavior=args.behavior)
        if not records:
            print("暂无匹配事件。")
            return 0
        for record in records:
            metadata = record.metadata
            codes = ",".join(item.get("code", "") for item in metadata.get("violation_codes", []))
            print(
                f"{store.relative_event_dir(record.event_dir)}\t"
                f"{metadata.get('occurred_at', '')}\t"
                f"{metadata.get('plate', '')}\t"
                f"{metadata.get('review_status', '')}\t"
                f"{codes}"
            )
        return 0
    if args.events_command == "export":
        store = EventStore(config.storage.events_dir)
        output = store.export_event(args.dir, args.output)
        print(f"已导出事件包：{output}")
        return 0
    return 2


def handle_review(args: argparse.Namespace, config) -> int:
    host = args.host or str(config.review.get("host", "127.0.0.1"))
    port = args.port or int(config.review.get("port", 8765))
    run_review_server(config.storage.events_dir, host=host, port=port)
    return 0


def handle_train_ui(args: argparse.Namespace) -> int:
    run_training_ui(
        root=".",
        host=args.host,
        port=args.port,
        datasets_dir=args.datasets_dir,
        runs_dir=args.runs_dir,
        ui_config=args.ui_config,
    )
    return 0


def handle_capture_camera(args: argparse.Namespace, config, catalog: ViolationCatalog) -> int:
    source = args.source if args.source is not None else config.video.camera_source
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    event_dir = process_camera_manual_trigger(
        camera_source=source,
        trigger_second=args.trigger_second,
        plate=args.plate,
        behavior_tags=list(args.behavior),
        config=config,
        catalog=catalog,
    )
    print(f"已从摄像头生成疑似事件目录：{event_dir}")
    return 0


def handle_replay_analysis(args: argparse.Namespace, config, catalog: ViolationCatalog) -> int:
    result = run_analysis_replay(args.input, config=config, catalog=catalog)
    print(f"已回放分析帧数：{result.frames}")
    print(f"自动触发疑似事件数：{len(result.candidates)}")
    for event_dir in result.event_dirs:
        print(f"事件目录：{event_dir}")
    return 0


def handle_auto_run(args: argparse.Namespace, config, catalog: ViolationCatalog) -> int:
    if args.auto_run_command == "video":
        source = args.input
    elif args.auto_run_command == "camera":
        source = args.source if args.source is not None else config.video.camera_source
        if isinstance(source, str) and source.isdigit():
            source = int(source)
    else:
        return 2

    result = run_auto_video(
        AutoRunOptions(
            source=source,
            vehicle_model=_model_path_from_args_or_config(args.vehicle_model, config, "vehicle_detector"),
            road_model=_model_path_from_args_or_config(args.road_model, config, "road_semantics"),
            sign_model=_model_path_from_args_or_config(args.sign_model, config, "traffic_sign_detector"),
            plate_model=_model_path_from_args_or_config(args.plate_model, config, "plate_detector"),
            confidence=args.confidence,
            road_confidence=args.road_confidence,
            sign_confidence=args.sign_confidence,
            plate_confidence=args.plate_confidence,
            device=args.device,
            max_frames=args.max_frames,
            plate_reader=_plate_reader_from_args_or_config(args.plate_reader, config),
            ocr_model=_model_path_from_args_or_config(args.ocr_model, config, "plate_ocr"),
            ocr_metadata=_model_path_from_args_or_config(args.ocr_metadata, config, "plate_ocr_metadata"),
            ocr_device=args.ocr_device,
            ocr_interval_frames=args.ocr_interval_frames,
            expected_traffic_vector=_parse_vector(args.expected_traffic_vector),
            model_configs=_model_configs_from_config(config),
        ),
        config=config,
        catalog=catalog,
    )
    print(f"已处理帧数：{result.frames}")
    print(f"自动触发疑似候选数：{len(result.candidates)}")
    print(f"已归档事件数：{len(result.archives)}")
    for archive in result.archives:
        print(f"事件目录：{archive.event_dir}")
    if not result.archives:
        print("没有归档事件。可先降低置信度、增加 max-frames，或确认道路语义模型能输出 solid_line/stop_line/traffic_light_red。")
    return 0


def _model_path_from_args_or_config(value: str | None, config, role: str) -> str | None:
    if value:
        return value
    model_info = config.models.get(role)
    if isinstance(model_info, dict):
        path = model_info.get("path")
        return str(path) if path else None
    if isinstance(model_info, str) and model_info.strip():
        return model_info
    return None


def _model_configs_from_config(config) -> dict[str, dict]:
    return {role: dict(value) for role, value in config.models.items() if isinstance(value, dict)}


def _plate_reader_from_args_or_config(value: str, config) -> str:
    if value != "unknown":
        return value
    ocr_model = _model_path_from_args_or_config(None, config, "plate_ocr")
    if not ocr_model:
        return value
    suffix = Path(ocr_model).suffix.lower()
    if suffix == ".onnx":
        return "ctc-onnx"
    if suffix == ".pt":
        return "ctc-torch"
    if suffix == ".rknn":
        return "ctc-rknn"
    return value


def handle_demo_yolo(args: argparse.Namespace, config, catalog: ViolationCatalog) -> int:
    if args.demo_command == "image":
        event_dirs = process_demo_image(
            image_path=args.input,
            model_path=args.model,
            behavior_tags=list(args.behavior),
            config=config,
            catalog=catalog,
            confidence=args.confidence,
            device=args.device,
            plate_prefix=args.plate_prefix,
            plate_reader_name=args.plate_reader,
            max_targets=args.max_targets,
        )
    elif args.demo_command == "video":
        event_dirs = process_demo_video(
            input_path=args.input,
            model_path=args.model,
            behavior_tags=list(args.behavior),
            config=config,
            catalog=catalog,
            confidence=args.confidence,
            device=args.device,
            plate_prefix=args.plate_prefix,
            plate_reader_name=args.plate_reader,
            max_targets=args.max_targets,
            max_frames=args.max_frames,
        )
    else:
        return 2

    print(f"已生成演示事件数：{len(event_dirs)}")
    for event_dir in event_dirs:
        print(f"事件目录：{event_dir}")
    return 0


def handle_samples(args: argparse.Namespace) -> int:
    if args.samples_command == "install-demo":
        result = install_ultralytics_demo_assets(args.output)
        print(f"已安装 demo 素材到：{result.output_dir}")
        for path in result.files:
            print(path)
        return 0
    return 2


def handle_maintenance(args: argparse.Namespace, config) -> int:
    if args.maintenance_command == "prune":
        retention_days = args.retention_days or config.storage.retention_days
        min_free_gb = args.min_free_gb or config.storage.min_free_gb
        maintenance = EventMaintenance(config.storage.events_dir)
        plan = maintenance.prune(retention_days, min_free_gb, confirm=args.confirm)
        mode = "已删除" if args.confirm else "预览"
        print(f"{mode}旧事件数量：{len(plan.candidates)}")
        print(f"当前可用磁盘空间：{plan.free_gb:.2f} GB，最低要求：{plan.required_free_gb:.2f} GB")
        for path in plan.candidates:
            print(path)
        return 0
    return 2


def handle_benchmark(args: argparse.Namespace, catalog: ViolationCatalog) -> int:
    if args.benchmark_command == "multi-object":
        result = benchmark_multi_object(catalog=catalog, frames=args.frames, tracks=args.tracks)
        print(f"模拟帧数：{result.frames}")
        print(f"每帧车辆数：{result.tracks}")
        print(f"触发事件数：{result.events}")
        print(f"总耗时：{result.elapsed_ms:.2f} ms")
        print(f"后处理吞吐：{result.frames_per_second:.2f} FPS")
        print(f"平均后处理耗时：{result.avg_postprocess_ms:.4f} ms/frame")
        print("说明：该基准只覆盖多目标状态、规则和代码匹配，不包含 YOLO/RKNN 推理耗时。")
        return 0
    return 2


def handle_dataset(args: argparse.Namespace) -> int:
    if args.dataset_command == "create-demo":
        result = create_vehicle_demo_dataset(
            image_path=args.image,
            output_dir=args.output,
            model_path=args.model,
            confidence=args.confidence,
        )
        print(f"已生成 demo 数据集：{result.dataset_dir}")
        print(f"数据配置：{result.yaml_path}")
        print(f"标签文件：{result.label_path}")
        return 0
    if args.dataset_command == "create-synthetic-plate":
        result = create_synthetic_plate_dataset(
            output_dir=args.output,
            train_count=args.train_count,
            val_count=args.val_count,
        )
        print(f"已生成合成车牌数据集：{result.dataset_dir}")
        print(f"数据配置：{result.yaml_path}")
        print(f"训练图片：{result.train_images}，验证图片：{result.val_images}")
        return 0
    if args.dataset_command == "create-synthetic-road":
        result = create_synthetic_road_dataset(
            output_dir=args.output,
            train_count=args.train_count,
            val_count=args.val_count,
        )
        print(f"已生成合成道路语义数据集：{result.dataset_dir}")
        print(f"数据配置：{result.yaml_path}")
        print(f"训练图片：{result.train_images}，验证图片：{result.val_images}")
        return 0
    if args.dataset_command == "import-ccpd":
        result = import_ccpd_plate_dataset(
            source_dir=args.source,
            output_dir=args.output,
            max_images=args.max_images,
            val_ratio=args.val_ratio,
        )
        print(f"已导入 CCPD 车牌数据集：{result.dataset_dir}")
        print(f"数据配置：{result.yaml_path}")
        print(f"训练图片：{result.train_images}，验证图片：{result.val_images}")
        return 0
    if args.dataset_command == "import-ccpd-zip":
        result = import_ccpd_plate_dataset_from_zip(
            archive_path=args.archive,
            output_dir=args.output,
            max_images=args.max_images,
            val_ratio=args.val_ratio,
            seed=args.seed,
            include_keywords=list(args.include_keyword),
        )
        print(f"已从 CCPD 压缩包导入车牌数据集：{result.dataset_dir}")
        print(f"数据配置：{result.yaml_path}")
        print(f"训练图片：{result.train_images}，验证图片：{result.val_images}")
        return 0
    if args.dataset_command == "import-tusimple-lane":
        result = import_tusimple_lane_dataset(
            source_dir=args.source,
            output_dir=args.output,
            max_images=args.max_images,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        print(f"已导入 TuSimple Lane 数据集：{result.dataset_dir}")
        print(f"YOLO 数据配置：{result.yaml_path}")
        print(f"折线清单：{result.polyline_manifest}")
        print(f"训练图片：{result.train_images}，验证图片：{result.val_images}，车道线：{result.lanes}")
        return 0
    if args.dataset_command == "import-culane":
        importer = import_culane_archives if args.from_archives else import_culane_dataset
        result = importer(
            args.source,
            output_dir=args.output,
            max_images=args.max_images,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        print(f"已导入 CULane 数据集：{result.dataset_dir}")
        print(f"YOLO 数据配置：{result.yaml_path}")
        print(f"折线清单：{result.polyline_manifest}")
        print(f"训练图片：{result.train_images}，验证图片：{result.val_images}，车道线：{result.lanes}")
        return 0
    if args.dataset_command == "import-tt100k":
        result = import_tt100k_dataset(
            archive_path=args.archive,
            output_dir=args.output,
            max_images=args.max_images,
            val_ratio=args.val_ratio,
            seed=args.seed,
            min_objects_per_class=args.min_objects_per_class,
            include_categories=list(args.include_category) or None,
        )
        print(f"已导入 TT100K 数据集：{result.dataset_dir}")
        print(f"YOLO 数据配置：{result.yaml_path}")
        print(f"类别映射：{result.class_map_path}")
        print(f"训练图片：{result.train_images}，验证图片：{result.val_images}，目标：{result.objects}，类别：{result.classes}")
        return 0
    if args.dataset_command == "summarize-tt100k":
        for category, count in summarize_tt100k_categories(args.archive, top_k=args.top_k):
            print(f"{category}\t{count}")
        return 0
    if args.dataset_command == "extract-frames":
        result = extract_video_frames_to_dataset(
            input_path=args.input,
            output_dir=args.output,
            split=args.split,
            target_fps=args.fps,
            max_frames=args.max_frames,
            prefix=args.prefix,
            classes=[item.strip() for item in args.classes.split(",") if item.strip()],
        )
        print(f"已抽帧到数据集：{result.dataset_dir}")
        print(f"划分：{result.split}")
        print(f"图片目录：{result.image_dir}")
        print(f"抽取帧数：{result.frames}")
        return 0
    if args.dataset_command == "create-synthetic-ocr":
        result = create_synthetic_ocr_dataset(
            output_dir=args.output,
            train_count=args.train_count,
            val_count=args.val_count,
            plate_length=args.plate_length,
            charset=args.charset,
        )
        print(f"已生成合成 OCR 数据集：{result.dataset_dir}")
        print(f"训练清单：{result.train_manifest}")
        print(f"验证清单：{result.val_manifest}")
        print(f"字符集：{result.charset_path}")
        print(f"训练图片：{result.train_images}，验证图片：{result.val_images}")
        return 0
    if args.dataset_command == "export-ocr-crops":
        result = export_ocr_crops_from_yolo_dataset(
            dataset_dir=args.dataset,
            output_dir=args.output,
            crop_width=args.crop_width,
            crop_height=args.crop_height,
            padding_ratio=args.padding_ratio,
            label_source=args.label_source,
        )
        print(f"已导出 OCR 裁剪数据集：{result.dataset_dir}")
        print(f"训练清单：{result.train_manifest}")
        print(f"验证清单：{result.val_manifest}")
        print(f"字符集：{result.charset_path}")
        print(f"训练图片：{result.train_images}，验证图片：{result.val_images}")
        return 0
    return 2


def handle_train(args: argparse.Namespace) -> int:
    if args.train_command == "yolo":
        result = train_yolo_detector(
            data_yaml=args.data,
            model_path=args.model,
            epochs=args.epochs,
            image_size=args.imgsz,
            batch=args.batch,
            device=args.device,
            project=args.project,
            name=args.name,
        )
        print(f"训练输出目录：{result.run_dir}")
        print(f"best 模型：{result.best_model}")
        print(f"last 模型：{result.last_model}")
        return 0
    if args.train_command == "ocr":
        default_charset = Path(args.dataset) / "charset.txt"
        charset_path = args.charset or (default_charset if default_charset.exists() else None)
        result = train_ocr_ctc(
            dataset_dir=args.dataset,
            train_manifest=args.train_manifest,
            val_manifest=args.val_manifest,
            charset_path=charset_path,
            epochs=args.epochs,
            batch=args.batch,
            learning_rate=args.lr,
            image_width=args.image_width,
            image_height=args.image_height,
            device=args.device,
            project=args.project,
            name=args.name,
            workers=args.workers,
        )
        print(f"OCR 训练输出目录：{result.run_dir}")
        print(f"best 模型：{result.best_model}")
        print(f"last 模型：{result.last_model}")
        print(f"训练指标：{result.metrics_path}")
        print(f"字符集：{result.charset_path}")
        return 0
    return 2


def handle_export(args: argparse.Namespace) -> int:
    if args.export_command == "yolo":
        result = export_yolo_model(
            model_path=args.model,
            export_format=args.format,
            image_size=args.imgsz,
            device=args.device,
            half=args.half,
            simplify=not args.no_simplify,
            name=args.name,
        )
        print(f"导出模型：{result.output}")
        return 0
    if args.export_command == "ocr":
        result = export_ocr_to_onnx(
            model_path=args.model,
            output_path=args.output,
            device=args.device,
            opset=args.opset,
        )
        print(f"导出 OCR ONNX：{result.output}")
        print(f"元数据：{result.metadata_path}")
        return 0
    return 2


def handle_deploy(args: argparse.Namespace) -> int:
    if args.deploy_command == "package":
        model_paths = _deploy_model_paths_from_args(args)
        result = create_deployment_package(
            root=".",
            output=args.output,
            target=args.target,
            package_name=args.name,
            model_paths=model_paths,
            config_path=args.deploy_config,
            catalog_path=args.deploy_catalog,
            include_docs=not args.no_docs,
        )
        print(f"部署包：{result.output}")
        print(f"模型数量：{result.model_count}")
        print(f"清单：{result.manifest_path}")
        return 0
    return 2


def _deploy_model_paths_from_args(args: argparse.Namespace) -> dict[str, str | None]:
    model_paths: dict[str, str | None] = {
        "vehicle_detector": args.vehicle_model,
        "plate_detector": args.plate_model,
        "road_semantics": args.road_model,
        "plate_ocr": args.ocr_model,
        "plate_ocr_metadata": args.ocr_metadata,
    }
    for item in args.model:
        if "=" not in item:
            raise ValueError("--model 格式必须是 role=path")
        role, path = item.split("=", 1)
        model_paths[role.strip()] = path.strip()
    return {role: path for role, path in model_paths.items() if path}


def _parse_vector(raw: str | None) -> tuple[float, float] | None:
    if raw is None or raw.strip() == "":
        return None
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 2:
        raise ValueError("--expected-traffic-vector 格式必须是 x,y，例如 0,1")
    return (float(parts[0]), float(parts[1]))


def handle_plate(args: argparse.Namespace) -> int:
    if args.plate_command == "hyperlpr3":
        result = read_plate_from_file(args.image, HyperLPR3PlateReader())
        print(f"车牌：{result.text}")
        print(f"置信度：{result.confidence:.4f}")
        if result.bbox_xyxy is not None:
            print(f"位置：{result.bbox_xyxy}")
        return 0
    if args.plate_command == "template":
        result = read_template_plate_from_file(
            args.image,
            charset=args.charset,
            plate_length=args.plate_length,
        )
        print(f"车牌：{result.text}")
        print(f"置信度：{result.confidence:.4f}")
        return 0
    if args.plate_command == "ctc":
        model_path = Path(args.model)
        backend = args.backend
        if backend == "auto":
            backend = "onnx" if model_path.suffix.lower() == ".onnx" else "torch"
        if backend == "onnx":
            result = read_onnx_ctc_plate_from_file(
                args.image,
                model_path=model_path,
                metadata_path=args.metadata,
            )
        else:
            result = read_torch_ctc_plate_from_file(
                args.image,
                model_path=model_path,
                device=args.device,
            )
        print(f"车牌：{result.text}")
        print(f"置信度：{result.confidence:.4f}")
        print(f"后端：{backend}")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
