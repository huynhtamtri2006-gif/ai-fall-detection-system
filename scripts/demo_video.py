"""Giao diện dòng lệnh (CLI) chạy pipeline xử lý video MP4 với YOLOv8n-Pose trên CPU.

Phạm vi Phase 1.3 — FallGuard AI:
- Đọc video MP4 cục bộ tuần tự từng khung hình (không mở webcam, không nhận URL/RTSP).
- Suy luận 1 lần/frame bằng `models/yolov8n-pose.pt` trên CPU.
- Mặc định KHÔNG bật preview và KHÔNG lưu video đầu ra.
- Khi bật `--save-output`, chỉ cho phép lưu tệp `.mp4` bên trong `results/tmp/` và không
  ghi đè video nguồn.
- Không triển khai Tracking (ByteTrack) hay phát hiện té ngã (Fall Detection) tại Phase 1.3.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

# Đảm bảo import được gói `backend` ngay cả khi gọi trực tiếp `python scripts/demo_video.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.core.pose_utils import (  # noqa: E402
    PROJECT_ROOT,
    configure_process_environment,
    load_config,
)
from backend.core.video_pipeline import (  # noqa: E402
    VideoPosePipeline,
    format_video_pipeline_report,
)
from backend.core.video_source import VideoSourceError  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho CLI xử lý video MP4 (Phase 1.3)."""
    parser = argparse.ArgumentParser(
        description=(
            "Chạy pipeline xử lý video MP4 cục bộ với YOLOv8n-Pose trên CPU "
            "(Phase 1.3 — FallGuard AI)."
        )
    )
    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Đường dẫn tới tệp video MP4 cục bộ (tương đối theo PROJECT_ROOT hoặc tuyệt đối).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Đường dẫn tệp cấu hình YAML (mặc định: configs/default.yaml).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Giới hạn số lượng khung hình cần xử lý (số nguyên > 0; mặc định xử lý toàn bộ).",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Hiển thị cửa sổ xem trực tiếp (mặc định tắt; nhấn Q để thoát an toàn).",
    )
    parser.add_argument(
        "--save-output",
        type=str,
        default=None,
        help=(
            "Đường dẫn lưu video MP4 đã chú thích (chỉ cho phép bên trong results/tmp/ "
            "và không được ghi đè video nguồn)."
        ),
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help=(
            "Ghi đè ngưỡng confidence nhận diện người trong [0.0, 1.0] "
            "(KHÔNG phải xác suất té ngã)."
        ),
    )
    parser.add_argument(
        "--keypoint-confidence",
        type=float,
        default=None,
        help="Ghi đè ngưỡng keypoint confidence hiển thị và đánh giá chất lượng trong [0.0, 1.0].",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help=(
            "Ghi đè kích thước cạnh ảnh suy luận (số nguyên > 0; mặc định YAML 768 cho MP4, "
            "có thể dùng --imgsz 640 làm cấu hình nhẹ hơn)."
        ),
    )
    parser.add_argument(
        "--diagnostic-raw",
        action="store_true",
        help="Chế độ chẩn đoán: hiển thị mọi detection thô kèm số khớp đạt ngưỡng để đối chiếu FP.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, project_root: Path = PROJECT_ROOT) -> int:
    """Điểm vào chính của CLI xử lý video MP4."""
    args = parse_args(argv)

    if args.max_frames is not None and args.max_frames <= 0:
        print(
            f"[FallGuard AI] Lỗi tham số: --max-frames phải > 0, nhận được {args.max_frames}.",
            file=sys.stderr,
        )
        return 1

    try:
        configure_process_environment(project_root=project_root)

        cli_overrides: dict[str, Any] = {}
        if args.confidence is not None:
            cli_overrides["confidence"] = args.confidence
        if args.keypoint_confidence is not None:
            cli_overrides["keypoint_confidence_threshold"] = args.keypoint_confidence
        if args.imgsz is not None:
            cli_overrides["imgsz"] = args.imgsz

        config = load_config(
            config_path=args.config,
            project_root=project_root,
            cli_overrides=cli_overrides,
        )

        pipeline = VideoPosePipeline(config=config, project_root=project_root)
        report = pipeline.run(
            video_path=args.video,
            max_frames=args.max_frames,
            preview=args.preview,
            save_output=args.save_output,
            diagnostic_raw=args.diagnostic_raw,
        )
    except (ValueError, FileNotFoundError, FileExistsError, VideoSourceError, RuntimeError) as exc:
        print(f"[FallGuard AI] Lỗi xử lý video MP4: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[FallGuard AI] Đã dừng an toàn theo yêu cầu người dùng (Ctrl+C).")
        return 130

    print(format_video_pipeline_report(report))

    if report.stopped_reason == "keyboard_interrupt":
        print("[FallGuard AI] Đã dừng an toàn theo tín hiệu Ctrl+C và giải phóng tài nguyên.")
        return 130

    return 0 if report.is_successful else 1


if __name__ == "__main__":
    sys.exit(main())
