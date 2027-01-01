"""Script kiểm thử khói (smoke test) mô hình YOLOv8n-Pose trên CPU cho FallGuard AI.

Phạm vi Phase 1.2 / 1.2A (đồng bộ tái sử dụng `backend/core/pose_utils.py` tại Phase 1.3):
- Đọc cấu hình YAML an toàn theo thứ tự ưu tiên:
  CLI > Biến môi trường tiến trình > .env > configs/default.yaml > Mặc định.
- Xác minh tệp trọng số cục bộ tồn tại trước khi nạp (không tự tải ẩn ngoài quy trình).
- Chạy đúng 1 lượt suy luận CPU trên từng ảnh tĩnh (Test A: ảnh giả lập không có người;
  Test B: ảnh tĩnh có người từ nguồn chính thức của Ultralytics hoặc ảnh chỉ định).
- Xác minh số đối tượng, bounding box, 17 keypoints COCO, tính hữu hạn tọa độ và đo
  thời gian suy luận thử (KHÔNG phải benchmark FPS chính thức).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Đảm bảo import được gói `backend` ngay cả khi chạy trực tiếp `python scripts/smoke_test_pose.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.core.pose_utils import (  # noqa: E402
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_OUTPUT_SUBDIR,
    APPROVED_MODEL_FILENAMES,
    COCO_SKELETON_EDGES,
    PROJECT_ROOT,
    DetectedPose,
    PoseInspectionReport,
    PoseModelConfig,
    PoseQualityConfig,
    SmokeTestConfig,
    VisualizationConfig,
    configure_process_environment,
    inspect_pose_result,
    load_config,
    load_pose_model,
    parse_dotenv_file,
    render_annotated_image,
    resolve_project_path,
    run_single_inference,
    validate_approved_model_path,
    validate_save_output_path,
)

__all__ = [
    "ALLOWED_IMAGE_EXTENSIONS",
    "ALLOWED_OUTPUT_SUBDIR",
    "APPROVED_MODEL_FILENAMES",
    "COCO_SKELETON_EDGES",
    "PROJECT_ROOT",
    "DetectedPose",
    "PoseInspectionReport",
    "PoseModelConfig",
    "PoseQualityConfig",
    "SmokeTestConfig",
    "VisualizationConfig",
    "build_synthetic_empty_image",
    "configure_process_environment",
    "evaluate_test_a_status",
    "evaluate_test_b_status",
    "format_report",
    "inspect_pose_result",
    "load_config",
    "load_pose_model",
    "main",
    "parse_args",
    "parse_dotenv_file",
    "render_annotated_image",
    "resolve_bundled_ultralytics_asset",
    "resolve_project_path",
    "run_single_inference",
    "validate_approved_model_path",
    "validate_save_output_path",
]


def evaluate_test_a_status(report: PoseInspectionReport) -> str:
    """Test A chỉ PASS khi cấu trúc đầu ra hợp lệ và số người phát hiện đúng bằng 0."""
    if report.is_valid and report.person_count == 0:
        return "PASS"
    return "FAIL"


def evaluate_test_b_status(report: PoseInspectionReport | None) -> str:
    """Test B chỉ PASS khi có ảnh đầu vào, cấu trúc hợp lệ, >= 1 người và đủ 17 keypoints."""
    if report is None:
        return "NOT RUN"
    if (
        report.is_valid
        and report.person_count >= 1
        and report.keypoints_match_boxes
        and report.valid_keypoint_counts
    ):
        return "PASS"
    return "FAIL"


def build_synthetic_empty_image(height: int = 480, width: int = 640) -> np.ndarray:
    """Tạo ảnh tĩnh giả lập nền trơn trong bộ nhớ cho Test A (không có người)."""
    image = np.full((height, width, 3), 128, dtype=np.uint8)
    cv2.rectangle(image, (40, 40), (200, 140), (160, 160, 160), -1)
    return image


def resolve_bundled_ultralytics_asset(
    asset_name: str = "bus.jpg",
    project_root: Path = PROJECT_ROOT,
) -> Path | None:
    """Tìm ảnh mẫu chính thức đi kèm sẵn trong gói Ultralytics đã cài (không tải dataset)."""
    configure_process_environment(project_root=project_root)
    import ultralytics

    asset_path = Path(ultralytics.__file__).resolve().parent / "assets" / asset_name
    return asset_path if asset_path.is_file() else None


def format_report(report: PoseInspectionReport, task_status: str | None = None) -> str:
    """Định dạng báo cáo kiểm thử khói dễ đọc bằng tiếng Việt."""
    status_label = (
        task_status if task_status is not None else ("PASS" if report.is_valid else "FAIL")
    )
    lines = [
        f"=== KẾT QUẢ SMOKE TEST: {report.test_name} ===",
        f"- Kích thước ảnh (H, W, C): {report.image_shape}",
        (
            "- Thời gian suy luận thử trên CPU (KHÔNG phải benchmark FPS): "
            f"{report.inference_time_ms:.2f} ms"
        ),
        f"- Số lượng đối tượng phát hiện thô: {report.person_count} "
        f"(Pose đủ dữ liệu kỹ thuật: {report.qualified_person_count} | "
        f"cần xác minh: {report.low_quality_person_count} | "
        f"hình học lỗi: {report.invalid_geometry_person_count})",
        f"- Keypoints khớp số lượng bounding box: {report.keypoints_match_boxes}",
        (
            f"- Tọa độ bbox hữu hạn: {report.all_bbox_finite} | "
            f"Tọa độ keypoints hữu hạn: {report.all_keypoints_finite}"
        ),
        f"- Confidence hợp lệ trong [0, 1] và hữu hạn: {report.all_confidence_valid}",
        (
            f"- Số keypoints mỗi người đạt kỳ vọng ({report.expected_keypoints}): "
            f"{report.valid_keypoint_counts}"
        ),
        f"- Có confidence từng keypoint: {report.keypoint_conf_present}",
        f"- Kết luận kiểm thử kỹ thuật (cấu trúc & vận hành mô hình): {status_label}",
    ]
    for det in report.detections:
        conf_text = f"{det.object_confidence:.4f}" if det.object_confidence is not None else "N/A"
        bbox_text = ", ".join(f"{v:.1f}" for v in det.bbox_xyxy)
        kpt_conf_text = (
            str(det.confident_keypoints_count)
            if det.confident_keypoints_count is not None
            else "N/A (thiếu keypoints.conf)"
        )
        lines.append(
            f"  * Phát hiện #{det.index + 1}: conf={conf_text}, bbox=[{bbox_text}], "
            f"keypoints={det.keypoint_count}, "
            f"tọa_độ_trong_ảnh={det.in_bounds_keypoints_count}, "
            f"khớp>=ngưỡng_conf={kpt_conf_text}, "
            f"chất_lượng_pose={det.quality_status}"
        )
    if report.errors:
        lines.append("- Lỗi phát hiện:")
        for err in report.errors:
            lines.append(f"  ! {err}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh đồng bộ với thứ tự ưu tiên cấu hình (CLI > env > YAML)."""
    parser = argparse.ArgumentParser(
        description="Kiểm thử khói mô hình YOLOv8n-Pose trên CPU (Phase 1.2 — FallGuard AI)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Đường dẫn tệp cấu hình YAML (tương đối theo PROJECT_ROOT).",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Ghi đè đường dẫn trọng số (phải nằm trong models/ và thuộc danh sách phê duyệt).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Ghi đè thiết bị suy luận (Phase 1.2 chỉ cho phép 'cpu').",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help=(
            "Ghi đè kích thước cạnh ảnh đầu vào khi suy luận (mặc định YAML 768; "
            "có thể dùng --imgsz 640 làm cấu hình nhẹ hơn)."
        ),
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Ghi đè ngưỡng confidence phát hiện đối tượng trong [0.0, 1.0].",
    )
    parser.add_argument(
        "--keypoint-confidence",
        type=float,
        default=None,
        help="Ghi đè ngưỡng keypoint confidence hiển thị và đánh giá chất lượng trong [0.0, 1.0].",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Đường dẫn ảnh tĩnh cho Test B (mặc định dùng bus.jpg đi kèm Ultralytics).",
    )
    parser.add_argument(
        "--save-output",
        type=str,
        default=None,
        help="Đường dẫn lưu ảnh minh họa Test B (chỉ cho phép bên trong results/tmp/).",
    )
    parser.add_argument(
        "--skip-test-a",
        action="store_true",
        help="Bỏ qua Test A (ảnh giả lập không có người).",
    )
    parser.add_argument(
        "--skip-test-b",
        action="store_true",
        help="Bỏ qua Test B (ảnh tĩnh có người).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, project_root: Path = PROJECT_ROOT) -> int:
    """Điểm vào chính thực hiện tuần tự: môi trường -> cấu hình -> nạp model -> Test A/B."""
    args = parse_args(argv)

    if args.skip_test_a and args.skip_test_b:
        print(
            "[FallGuard AI] KHÔNG THÀNH CÔNG: Cả Test A và Test B đều bị bỏ qua (SKIPPED). "
            "Cần chạy ít nhất một bài kiểm thử."
        )
        return 1

    try:
        configure_process_environment(project_root=project_root)

        cli_overrides: dict[str, Any] = {}
        if args.model_path is not None:
            cli_overrides["model_path"] = args.model_path
        if args.device is not None:
            cli_overrides["device"] = args.device
        if args.imgsz is not None:
            cli_overrides["imgsz"] = args.imgsz
        if args.confidence is not None:
            cli_overrides["confidence"] = args.confidence
        if args.keypoint_confidence is not None:
            cli_overrides["keypoint_confidence_threshold"] = args.keypoint_confidence

        config = load_config(
            config_path=args.config,
            project_root=project_root,
            cli_overrides=cli_overrides,
        )
        model = load_pose_model(config.model, project_root=project_root)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(f"[FallGuard AI] Lỗi khởi tạo smoke test Pose: {exc}", file=sys.stderr)
        return 1

    print(
        f"[FallGuard AI] Đã nạp mô hình Pose: {config.model.path.name} | "
        f"task={getattr(model, 'task', None)} | device={config.model.device} | "
        f"imgsz={config.model.imgsz} | conf={config.model.confidence} | "
        f"kpt_conf={config.visualization.keypoint_confidence_threshold}"
    )

    status_a = "SKIPPED"
    status_b = "SKIPPED"

    if not args.skip_test_a:
        empty_img = build_synthetic_empty_image()
        res_a, time_a_ms = run_single_inference(model, empty_img, config.model)
        report_a = inspect_pose_result(
            result=res_a,
            image_shape=empty_img.shape,
            inference_time_ms=time_a_ms,
            test_name="Test A — Ảnh giả lập không có người",
            expected_keypoints=config.model.expected_keypoints,
            keypoint_conf_threshold=config.visualization.keypoint_confidence_threshold,
            quality_config=config.pose_quality,
        )
        status_a = evaluate_test_a_status(report_a)
        print(format_report(report_a, task_status=status_a))

    if not args.skip_test_b:
        if args.image:
            image_b_path = resolve_project_path(args.image, project_root=project_root)
        else:
            image_b_path = resolve_bundled_ultralytics_asset("bus.jpg", project_root=project_root)

        if image_b_path is None or not image_b_path.is_file():
            status_b = "NOT RUN"
            print("[Test B] NOT RUN: Không tìm thấy ảnh kiểm thử tĩnh hợp lệ.")
        else:
            img_b = cv2.imread(str(image_b_path))
            if img_b is None:
                print(
                    f"[FallGuard AI] Lỗi: OpenCV không đọc được tệp ảnh kiểm thử: {image_b_path}",
                    file=sys.stderr,
                )
                return 1

            res_b, time_b_ms = run_single_inference(model, img_b, config.model)
            report_b = inspect_pose_result(
                result=res_b,
                image_shape=img_b.shape,
                inference_time_ms=time_b_ms,
                test_name=f"Test B — Ảnh tĩnh có người ({image_b_path.name})",
                expected_keypoints=config.model.expected_keypoints,
                keypoint_conf_threshold=config.visualization.keypoint_confidence_threshold,
                quality_config=config.pose_quality,
            )
            status_b = evaluate_test_b_status(report_b)
            print(format_report(report_b, task_status=status_b))

            raw_save_target: str | Path | None = args.save_output
            if raw_save_target is None and config.save_outputs:
                raw_save_target = ALLOWED_OUTPUT_SUBDIR / "smoke_test_pose_output.jpg"

            if raw_save_target is not None and status_b == "PASS":
                try:
                    safe_out_path = validate_save_output_path(
                        raw_save_target,
                        project_root=project_root,
                        input_image_path=image_b_path,
                    )
                except (ValueError, FileExistsError) as exc:
                    print(f"[FallGuard AI] Lỗi đường dẫn lưu ảnh: {exc}", file=sys.stderr)
                    return 1
                safe_out_path.parent.mkdir(parents=True, exist_ok=True)
                annotated = render_annotated_image(img_b, report_b, config.visualization)
                if not cv2.imwrite(str(safe_out_path), annotated):
                    print(
                        f"[FallGuard AI] Lỗi: Không thể ghi ảnh minh họa tới: {safe_out_path}",
                        file=sys.stderr,
                    )
                    return 1
                print(f"[Test B] Đã lưu ảnh minh họa bbox + skeleton tại: {safe_out_path}")

    executed_statuses = [st for st in (status_a, status_b) if st != "SKIPPED"]
    overall_pass = bool(executed_statuses) and all(st == "PASS" for st in executed_statuses)
    print(
        f"[TỔNG KẾT SMOKE TEST] Test A: {status_a} | Test B: {status_b} | "
        f"Tổng thể kỹ thuật: {'PASS' if overall_pass else 'NOT PASS'} "
        "(Lưu ý: PASS chỉ xác nhận cấu trúc dữ liệu và vận hành mô hình, "
        "KHÔNG chứng nhận mọi lượt phát hiện đều là người thật)"
    )
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
