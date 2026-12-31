"""Script kiểm thử khói (smoke test) mô hình YOLOv8n-Pose trên CPU cho FallGuard AI.

Phạm vi Phase 1.2:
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
import os
import sys
import time
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

# Xác định thư mục gốc dự án (PROJECT_ROOT) độc lập với thư mục làm việc hiện hành (CWD).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Danh sách tệp trọng số được phê duyệt trong phạm vi Phase 1.2 và thư mục xuất ảnh hợp lệ.
APPROVED_MODEL_FILENAMES: tuple[str, ...] = ("yolov8n-pose.pt",)
ALLOWED_OUTPUT_SUBDIR = Path("results") / "tmp"
ALLOWED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})

# Danh sách cặp chỉ số kết nối khung xương 17 điểm khớp chuẩn COCO Pose (0-indexed).
COCO_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)


@dataclass(frozen=True)
class PoseModelConfig:
    """Cấu hình nạp và suy luận mô hình YOLOv8n-Pose trên CPU."""

    path: Path
    device: str = "cpu"
    imgsz: int = 640
    confidence: float = 0.25
    expected_keypoints: int = 17


@dataclass(frozen=True)
class VisualizationConfig:
    """Cấu hình vẽ minh họa bounding box và skeleton trên ảnh tĩnh."""

    show_bbox: bool = True
    show_skeleton: bool = True
    keypoint_confidence_threshold: float = 0.25


@dataclass(frozen=True)
class SmokeTestConfig:
    """Cấu hình tổng hợp cho quy trình smoke test Phase 1.2."""

    model: PoseModelConfig
    visualization: VisualizationConfig
    save_outputs: bool = False


@dataclass(frozen=True)
class DetectedPose:
    """Thông tin một đối tượng người và bộ keypoints trích xuất từ 1 lượt suy luận."""

    index: int
    bbox_xyxy: tuple[float, float, float, float]
    object_confidence: float | None
    keypoints_xy: np.ndarray | None
    keypoints_conf: np.ndarray | None
    keypoint_count: int
    valid_coordinate_keypoints_count: int
    confident_keypoints_count: int | None


@dataclass(frozen=True)
class PoseInspectionReport:
    """Báo cáo kết quả kiểm tra đầu ra suy luận Pose Estimation cho 1 ảnh tĩnh."""

    test_name: str
    image_shape: tuple[int, int, int]
    inference_time_ms: float
    person_count: int
    expected_keypoints: int
    keypoints_present: bool
    keypoint_conf_present: bool
    keypoints_match_boxes: bool
    all_bbox_finite: bool
    all_keypoints_finite: bool
    all_confidence_valid: bool
    valid_keypoint_counts: bool
    detections: list[DetectedPose] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Trả về True nếu không có lỗi cấu trúc, shape hoặc giá trị không hợp lệ."""
        return len(self.errors) == 0


def configure_process_environment(
    project_root: Path = PROJECT_ROOT,
    env: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Bảo đảm YOLO_AUTOINSTALL=False và cache nằm trong `.cache/` cấp tiến trình.

    Nếu biến `YOLO_AUTOINSTALL` đã tồn tại với giá trị khác `False`/`0`, dừng ngay với
    RuntimeError thay vì âm thầm giữ lại cấu hình trái quy định cách ly dự án.
    """
    target_env = os.environ if env is None else env
    existing_autoinstall = target_env.get("YOLO_AUTOINSTALL")
    if existing_autoinstall is not None and existing_autoinstall.strip() != "":
        if existing_autoinstall.strip().lower() not in {"false", "0"}:
            raise RuntimeError(
                f"Phát hiện YOLO_AUTOINSTALL='{existing_autoinstall}' trái quy định cách ly dự án "
                "(bắt buộc 'False'). Dừng thực thi để ngăn thư viện tự cài đặt phụ thuộc ẩn."
            )
    target_env["YOLO_AUTOINSTALL"] = "False"

    cache_root = (project_root / ".cache").resolve()
    defaults = {
        "YOLO_CONFIG_DIR": cache_root / "ultralytics",
        "TORCH_HOME": cache_root / "torch",
    }
    applied: dict[str, str] = {"YOLO_AUTOINSTALL": "False"}
    for key, default_dir in defaults.items():
        current = target_env.get(key)
        use_dir = default_dir
        if current is not None and current.strip() != "":
            resolved_current = Path(current).resolve(strict=False)
            if resolved_current.is_relative_to(cache_root):
                use_dir = resolved_current
        target_env[key] = str(use_dir)
        applied[key] = str(use_dir)
    return applied


def _assert_no_symlink_escape(target_path: Path, allowed_dir: Path) -> None:
    """Chặn các liên kết thư mục/symlink dẫn đích ghi ra ngoài thư mục được phép."""
    if allowed_dir.is_symlink():
        raise ValueError(f"Thư mục đích được phép không được là symlink: {allowed_dir}")
    # Kiểm tra từng thành phần hiện hữu từ gốc đường dẫn mục tiêu đi lên.
    for candidate in (target_path, *target_path.parents):
        if candidate.is_symlink():
            resolved_link = candidate.resolve(strict=False)
            if not resolved_link.is_relative_to(allowed_dir):
                raise ValueError(
                    f"Phát hiện liên kết (symlink) vượt khỏi thư mục được phép '{allowed_dir}': "
                    f"{candidate}"
                )
        if candidate == allowed_dir:
            break


def validate_approved_model_path(
    model_path: Path,
    project_root: Path = PROJECT_ROOT,
    approved_filenames: tuple[str, ...] = APPROVED_MODEL_FILENAMES,
) -> Path:
    """Xác minh trọng số nằm trong `<PROJECT_ROOT>/models/` và thuộc danh sách được phê duyệt."""
    models_dir = (project_root / "models").resolve()
    resolved_model = model_path.resolve(strict=False)
    _assert_no_symlink_escape(model_path, models_dir)
    if not resolved_model.is_relative_to(models_dir):
        raise ValueError(
            f"Đường dẫn trọng số '{model_path}' nằm ngoài thư mục được phép '{models_dir}'."
        )
    if resolved_model.name not in approved_filenames:
        raise ValueError(
            f"Trọng số '{resolved_model.name}' chưa được phê duyệt trong Phase 1.2 "
            f"(chỉ cho phép: {', '.join(approved_filenames)})."
        )
    return resolved_model


def validate_save_output_path(
    raw_output_path: str | Path,
    project_root: Path = PROJECT_ROOT,
    input_image_path: Path | None = None,
) -> Path:
    """Chỉ cho phép lưu ảnh minh họa bên trong `<PROJECT_ROOT>/results/tmp/`."""
    allowed_dir = (project_root / ALLOWED_OUTPUT_SUBDIR).resolve()
    candidate = Path(raw_output_path)
    if not candidate.is_absolute():
        candidate = project_root / candidate

    _assert_no_symlink_escape(candidate, allowed_dir)
    resolved_target = candidate.resolve(strict=False)

    if not resolved_target.is_relative_to(allowed_dir) or resolved_target == allowed_dir:
        raise ValueError(
            f"Đường dẫn lưu ảnh '{raw_output_path}' không hợp lệ: chỉ cho phép ghi tệp bên trong "
            f"'{allowed_dir}'."
        )
    if resolved_target.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Định dạng tệp lưu ảnh '{resolved_target.suffix}' không được hỗ trợ "
            f"(chỉ cho phép: {', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))})."
        )
    if input_image_path is not None and resolved_target == input_image_path.resolve(strict=False):
        raise ValueError("Không được phép ghi đè trực tiếp lên tệp ảnh đầu vào.")
    return resolved_target


def resolve_project_path(raw_path: str | Path, project_root: Path = PROJECT_ROOT) -> Path:
    """Giải quyết đường dẫn tương đối theo PROJECT_ROOT (giữ nguyên đường dẫn tuyệt đối)."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return (project_root / candidate).resolve()


def parse_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    """Đọc tệp `.env` cục bộ đơn giản bằng thư viện chuẩn (không cần cài thêm gói ngoài)."""
    values: dict[str, str] = {}
    if not dotenv_path.is_file():
        return values
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            values[key] = val
    return values


def _get_override(
    env_key: str,
    dotenv_values: dict[str, str],
    process_env: dict[str, str] | None = None,
) -> str | None:
    """Lấy giá trị ghi đè theo thứ tự ưu tiên: Biến môi trường tiến trình > .env."""
    env_source = os.environ if process_env is None else process_env
    proc_val = env_source.get(env_key)
    if proc_val is not None and proc_val.strip() != "":
        return proc_val.strip()
    dotenv_val = dotenv_values.get(env_key)
    if dotenv_val is not None and dotenv_val.strip() != "":
        return dotenv_val.strip()
    return None


def load_config(
    config_path: str | Path = "configs/default.yaml",
    project_root: Path = PROJECT_ROOT,
    cli_overrides: dict[str, Any] | None = None,
    process_env: dict[str, str] | None = None,
) -> SmokeTestConfig:
    """Đọc YAML an toàn và áp dụng thứ tự ưu tiên: CLI > Process > .env > YAML > Mặc định."""
    resolved_cfg = resolve_project_path(config_path, project_root)
    if not resolved_cfg.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình YAML tại: {resolved_cfg}")

    raw_data = yaml.safe_load(resolved_cfg.read_text(encoding="utf-8")) or {}
    if not isinstance(raw_data, dict):
        raise ValueError(
            f"Nội dung tệp cấu hình YAML không hợp lệ (phải là mapping): {resolved_cfg}"
        )

    model_cfg = raw_data.get("model", {}) or {}
    vis_cfg = raw_data.get("visualization", {}) or {}
    runtime_cfg = raw_data.get("runtime", {}) or {}

    dotenv_values = parse_dotenv_file(project_root / ".env")
    overrides = cli_overrides or {}

    # 1. Đường dẫn model
    raw_model_path = (
        overrides.get("model_path")
        or _get_override("YOLO_POSE_MODEL_PATH", dotenv_values, process_env)
        or model_cfg.get("path")
        or "models/yolov8n-pose.pt"
    )
    resolved_model_path = resolve_project_path(raw_model_path, project_root)

    # 2. Thiết bị suy luận (Phase 1.2 chỉ cho phép chạy CPU)
    device = str(
        overrides.get("device")
        or _get_override("AI_DEVICE", dotenv_values, process_env)
        or model_cfg.get("device")
        or "cpu"
    ).lower()
    if device != "cpu":
        raise ValueError(
            f"Phase 1.2 chỉ cho phép chạy trên CPU (device='cpu'), nhận được device='{device}'."
        )

    # 3. Kích thước ảnh và ngưỡng confidence nhận diện đối tượng (không phải xác suất té ngã)
    imgsz = int(overrides.get("imgsz") or model_cfg.get("imgsz") or 640)
    env_conf = _get_override("POSE_CONFIDENCE_THRESHOLD", dotenv_values, process_env)
    confidence = float(
        overrides.get("confidence")
        if overrides.get("confidence") is not None
        else (env_conf if env_conf is not None else model_cfg.get("confidence", 0.25))
    )
    expected_keypoints = int(model_cfg.get("expected_keypoints", 17))

    # 4. Cấu hình hiển thị khung bao & khung xương
    env_kpt_conf = _get_override("KEYPOINT_CONFIDENCE_THRESHOLD", dotenv_values, process_env)
    kpt_conf_threshold = float(
        env_kpt_conf
        if env_kpt_conf is not None
        else vis_cfg.get("keypoint_confidence_threshold", 0.25)
    )
    show_bbox = bool(vis_cfg.get("show_bbox", True))
    show_skeleton = bool(vis_cfg.get("show_skeleton", True))
    save_outputs = bool(runtime_cfg.get("save_outputs", False))

    if imgsz <= 0:
        raise ValueError(f"Kích thước ảnh imgsz phải > 0, nhận được: {imgsz}")
    if not (0.0 <= confidence <= 1.0):
        raise ValueError(f"Ngưỡng confidence phải nằm trong [0.0, 1.0], nhận được: {confidence}")
    if expected_keypoints <= 0:
        raise ValueError(f"expected_keypoints phải > 0, nhận được: {expected_keypoints}")

    return SmokeTestConfig(
        model=PoseModelConfig(
            path=resolved_model_path,
            device=device,
            imgsz=imgsz,
            confidence=confidence,
            expected_keypoints=expected_keypoints,
        ),
        visualization=VisualizationConfig(
            show_bbox=show_bbox,
            show_skeleton=show_skeleton,
            keypoint_confidence_threshold=kpt_conf_threshold,
        ),
        save_outputs=save_outputs,
    )


def load_pose_model(
    model_config: PoseModelConfig,
    project_root: Path = PROJECT_ROOT,
) -> Any:
    """Kiểm tra biến môi trường, đường dẫn phê duyệt và tệp cục bộ rồi mới nạp YOLOv8n-Pose."""
    if model_config.device != "cpu":
        raise ValueError(
            f"Chỉ hỗ trợ nạp mô hình trên CPU ở Phase 1.2, nhận được: {model_config.device}"
        )

    configure_process_environment(project_root=project_root)
    approved_path = validate_approved_model_path(model_config.path, project_root=project_root)

    if not approved_path.is_file():
        raise FileNotFoundError(
            "Không tìm thấy tệp trọng số mô hình tại "
            f"'{approved_path}'. Hệ thống không tự động tải model ngoài quy trình phê duyệt."
        )

    from ultralytics import YOLO

    model = YOLO(str(approved_path))
    task = getattr(model, "task", None)
    if task != "pose":
        raise ValueError(
            f"Mô hình nạp từ '{approved_path}' có nhiệm vụ '{task}', không phải 'pose'."
        )
    return model


def run_single_inference(
    model: Any,
    image_bgr: np.ndarray,
    model_config: PoseModelConfig,
) -> tuple[Any, float]:
    """Chạy đúng một lượt suy luận CPU trên một ảnh tĩnh và đo thời gian bằng perf_counter()."""
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Ảnh đầu vào phải là mảng NumPy 3 kênh màu (H, W, 3).")

    start_sec = time.perf_counter()
    results = model.predict(
        source=image_bgr,
        device="cpu",
        imgsz=model_config.imgsz,
        conf=model_config.confidence,
        save=False,
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - start_sec) * 1000.0
    if not results:
        raise RuntimeError("Ultralytics trả về danh sách kết quả rỗng cho ảnh đầu vào.")
    return results[0], elapsed_ms


def _to_numpy(value: Any) -> np.ndarray | None:
    """Chuyển đổi an toàn tensor PyTorch hoặc mảng sang NumPy array."""
    if value is None:
        return None
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def inspect_pose_result(
    result: Any,
    image_shape: tuple[int, int, int],
    inference_time_ms: float,
    test_name: str,
    expected_keypoints: int = 17,
    keypoint_conf_threshold: float = 0.25,
) -> PoseInspectionReport:
    """Kiểm tra chặt shape, tính hữu hạn và khoảng [0, 1] trước khi truy cập dữ liệu Pose."""
    errors: list[str] = []

    boxes_obj = getattr(result, "boxes", None)
    kpts_obj = getattr(result, "keypoints", None)

    boxes_xyxy = _to_numpy(getattr(boxes_obj, "xyxy", None)) if boxes_obj is not None else None
    boxes_conf = _to_numpy(getattr(boxes_obj, "conf", None)) if boxes_obj is not None else None

    kpts_xy = _to_numpy(getattr(kpts_obj, "xy", None)) if kpts_obj is not None else None
    kpts_conf = _to_numpy(getattr(kpts_obj, "conf", None)) if kpts_obj is not None else None

    # 1. Kiểm tra shape bounding box TRƯỚC mọi truy cập phần tử (chặn vô hướng/sai chiều).
    if boxes_xyxy is None:
        person_count = 0
        all_bbox_finite = True
    elif boxes_xyxy.ndim != 2 or boxes_xyxy.shape[1] != 4:
        errors.append(
            f"Shape bounding box không hợp lệ: {boxes_xyxy.shape} (ndim={boxes_xyxy.ndim}), "
            "kỳ vọng (N, 4)."
        )
        return PoseInspectionReport(
            test_name=test_name,
            image_shape=image_shape,
            inference_time_ms=inference_time_ms,
            person_count=0,
            expected_keypoints=expected_keypoints,
            keypoints_present=kpts_xy is not None and kpts_xy.size > 0,
            keypoint_conf_present=kpts_conf is not None and kpts_conf.size > 0,
            keypoints_match_boxes=False,
            all_bbox_finite=False,
            all_keypoints_finite=False,
            all_confidence_valid=False,
            valid_keypoint_counts=False,
            detections=[],
            errors=errors,
        )
    else:
        person_count = int(boxes_xyxy.shape[0])
        all_bbox_finite = bool(np.all(np.isfinite(boxes_xyxy)))
        if not all_bbox_finite:
            errors.append("Phát hiện giá trị không hữu hạn (NaN/Inf) trong tọa độ bounding box.")

    # 2. Nhánh 0 người: xác minh các mảng liên quan đều rỗng hợp lệ, không truy cập ngoài biên.
    if person_count == 0:
        all_conf_valid = True
        if boxes_conf is not None and boxes_conf.size > 0:
            all_conf_valid = False
            errors.append(
                f"Shape object confidence ({boxes_conf.shape}) không khớp số bounding box (0)."
            )
        kpts_empty = kpts_xy is None or (kpts_xy.ndim == 3 and kpts_xy.shape[0] == 0)
        if not kpts_empty:
            errors.append(
                f"Dữ liệu keypoints có shape {kpts_xy.shape} không khớp số bounding box (0)."
            )
        if kpts_conf is not None and kpts_conf.size > 0:
            all_conf_valid = False
            errors.append(
                f"Dữ liệu confidence keypoints có shape {kpts_conf.shape} không khớp 0 đối tượng."
            )
        return PoseInspectionReport(
            test_name=test_name,
            image_shape=image_shape,
            inference_time_ms=inference_time_ms,
            person_count=0,
            expected_keypoints=expected_keypoints,
            keypoints_present=not kpts_empty,
            keypoint_conf_present=kpts_conf is not None and kpts_conf.size > 0,
            keypoints_match_boxes=kpts_empty,
            all_bbox_finite=all_bbox_finite,
            all_keypoints_finite=kpts_empty,
            all_confidence_valid=all_conf_valid,
            valid_keypoint_counts=kpts_empty,
            detections=[],
            errors=errors,
        )

    # 3. Kiểm tra shape, tính hữu hạn và khoảng [0, 1] của object confidence (nếu tồn tại).
    all_confidence_valid = True
    structural_valid = True
    if boxes_conf is not None:
        if boxes_conf.ndim != 1 or boxes_conf.shape != (person_count,):
            structural_valid = False
            all_confidence_valid = False
            errors.append(
                f"Shape object confidence không hợp lệ: {boxes_conf.shape}, "
                f"kỳ vọng ({person_count},)."
            )
        elif not bool(np.all(np.isfinite(boxes_conf))):
            all_confidence_valid = False
            errors.append("Phát hiện giá trị không hữu hạn (NaN/Inf) trong object confidence.")
        elif not bool(np.all((boxes_conf >= 0.0) & (boxes_conf <= 1.0))):
            all_confidence_valid = False
            errors.append("Object confidence nằm ngoài khoảng hợp lệ [0.0, 1.0].")

    # 4. Kiểm tra shape và tính hữu hạn của tọa độ keypoints: bắt buộc (N, expected_keypoints, 2).
    keypoints_present = kpts_xy is not None and kpts_xy.size > 0
    keypoint_conf_present = kpts_conf is not None and kpts_conf.size > 0
    keypoints_match_boxes = False
    all_keypoints_finite = False
    valid_keypoint_counts = False

    if not keypoints_present:
        structural_valid = False
        errors.append("Có đối tượng được nhận diện nhưng thiếu dữ liệu keypoints.")
    elif kpts_xy.ndim != 3 or kpts_xy.shape[2] != 2:
        structural_valid = False
        errors.append(
            f"Shape tọa độ keypoints không hợp lệ: {kpts_xy.shape}, "
            f"kỳ vọng ({person_count}, {expected_keypoints}, 2)."
        )
    else:
        keypoints_match_boxes = int(kpts_xy.shape[0]) == person_count
        valid_keypoint_counts = int(kpts_xy.shape[1]) == expected_keypoints
        if not keypoints_match_boxes:
            structural_valid = False
            errors.append(
                f"Số bộ keypoints ({kpts_xy.shape[0]}) không khớp số bbox ({person_count})."
            )
        if not valid_keypoint_counts:
            structural_valid = False
            errors.append(
                f"Số điểm khớp mỗi người là {kpts_xy.shape[1]}, kỳ vọng {expected_keypoints}."
            )
        all_keypoints_finite = bool(np.all(np.isfinite(kpts_xy)))
        if not all_keypoints_finite:
            errors.append("Phát hiện giá trị không hữu hạn (NaN/Inf) trong tọa độ keypoints.")

    # 5. Kiểm tra shape, tính hữu hạn và khoảng [0, 1] của keypoints confidence (nếu tồn tại).
    if kpts_conf is not None:
        if kpts_conf.ndim != 2 or kpts_conf.shape != (person_count, expected_keypoints):
            structural_valid = False
            all_confidence_valid = False
            errors.append(
                f"Shape keypoints confidence không hợp lệ: {kpts_conf.shape}, "
                f"kỳ vọng ({person_count}, {expected_keypoints})."
            )
        elif not bool(np.all(np.isfinite(kpts_conf))):
            all_confidence_valid = False
            errors.append("Phát hiện giá trị không hữu hạn (NaN/Inf) trong confidence keypoints.")
        elif not bool(np.all((kpts_conf >= 0.0) & (kpts_conf <= 1.0))):
            all_confidence_valid = False
            errors.append("Keypoints confidence nằm ngoài khoảng hợp lệ [0.0, 1.0].")

    # Không tiếp tục truy cập phần tử hoặc tạo dữ liệu giả nếu cấu trúc shape không hợp lệ.
    if not structural_valid:
        return PoseInspectionReport(
            test_name=test_name,
            image_shape=image_shape,
            inference_time_ms=inference_time_ms,
            person_count=person_count,
            expected_keypoints=expected_keypoints,
            keypoints_present=keypoints_present,
            keypoint_conf_present=keypoint_conf_present,
            keypoints_match_boxes=keypoints_match_boxes,
            all_bbox_finite=all_bbox_finite,
            all_keypoints_finite=all_keypoints_finite,
            all_confidence_valid=all_confidence_valid,
            valid_keypoint_counts=valid_keypoint_counts,
            detections=[],
            errors=errors,
        )

    # 6. Chỉ trích xuất chi tiết khi toàn bộ shape đã được xác minh an toàn.
    detections: list[DetectedPose] = []
    for idx in range(person_count):
        bbox = tuple(float(v) for v in boxes_xyxy[idx])
        obj_conf = float(boxes_conf[idx]) if boxes_conf is not None else None
        person_kpts = kpts_xy[idx]
        person_kpts_conf = kpts_conf[idx] if kpts_conf is not None else None

        # Phân biệt rõ số tọa độ hữu hạn hợp lệ và số điểm đạt ngưỡng confidence.
        valid_coord_count = int(
            np.sum(
                np.isfinite(person_kpts[:, 0])
                & np.isfinite(person_kpts[:, 1])
                & ((person_kpts[:, 0] > 0) | (person_kpts[:, 1] > 0))
            )
        )
        confident_count = (
            int(
                np.sum(
                    np.isfinite(person_kpts_conf) & (person_kpts_conf >= keypoint_conf_threshold)
                )
            )
            if person_kpts_conf is not None
            else None
        )

        detections.append(
            DetectedPose(
                index=idx,
                bbox_xyxy=bbox,
                object_confidence=obj_conf,
                keypoints_xy=person_kpts,
                keypoints_conf=person_kpts_conf,
                keypoint_count=int(person_kpts.shape[0]),
                valid_coordinate_keypoints_count=valid_coord_count,
                confident_keypoints_count=confident_count,
            )
        )

    return PoseInspectionReport(
        test_name=test_name,
        image_shape=image_shape,
        inference_time_ms=inference_time_ms,
        person_count=person_count,
        expected_keypoints=expected_keypoints,
        keypoints_present=keypoints_present,
        keypoint_conf_present=keypoint_conf_present,
        keypoints_match_boxes=keypoints_match_boxes,
        all_bbox_finite=all_bbox_finite,
        all_keypoints_finite=all_keypoints_finite,
        all_confidence_valid=all_confidence_valid,
        valid_keypoint_counts=valid_keypoint_counts,
        detections=detections,
        errors=errors,
    )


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


def _is_keypoint_drawable(
    pts: np.ndarray,
    confs: np.ndarray | None,
    point_idx: int,
    kpt_thresh: float,
) -> bool:
    """Kiểm tra điểm khớp tại chỉ số `point_idx` có hợp lệ và đạt ngưỡng hiển thị hay không."""
    if point_idx >= pts.shape[0]:
        return False
    px, py = float(pts[point_idx, 0]), float(pts[point_idx, 1])
    if not (np.isfinite(px) and np.isfinite(py)) or (px <= 0 and py <= 0):
        return False
    if confs is not None:
        return float(confs[point_idx]) >= kpt_thresh
    return True


def render_annotated_image(
    image_bgr: np.ndarray,
    report: PoseInspectionReport,
    vis_config: VisualizationConfig,
) -> np.ndarray:
    """Vẽ bounding box và skeleton 17 điểm khớp COCO lên bản sao ảnh để minh họa trực quan."""
    canvas = image_bgr.copy()
    kpt_thresh = vis_config.keypoint_confidence_threshold

    for det in report.detections:
        if vis_config.show_bbox:
            x1, y1, x2, y2 = (int(round(v)) for v in det.bbox_xyxy)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)
            label = f"Person #{det.index + 1}"
            if det.object_confidence is not None:
                label += f" ({det.object_confidence:.2f})"
            cv2.putText(
                canvas,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 0),
                2,
                cv2.LINE_AA,
            )

        if vis_config.show_skeleton and det.keypoints_xy is not None:
            pts = det.keypoints_xy
            confs = det.keypoints_conf
            num_pts = pts.shape[0]

            # Vẽ các đoạn nối khung xương
            for i_start, i_end in COCO_SKELETON_EDGES:
                if _is_keypoint_drawable(pts, confs, i_start, kpt_thresh) and _is_keypoint_drawable(
                    pts, confs, i_end, kpt_thresh
                ):
                    p1 = (int(round(float(pts[i_start, 0]))), int(round(float(pts[i_start, 1]))))
                    p2 = (int(round(float(pts[i_end, 0]))), int(round(float(pts[i_end, 1]))))
                    cv2.line(canvas, p1, p2, (255, 180, 0), 2, cv2.LINE_AA)

            # Vẽ các điểm khớp đạt ngưỡng hiển thị
            for k_idx in range(num_pts):
                if _is_keypoint_drawable(pts, confs, k_idx, kpt_thresh):
                    center = (int(round(float(pts[k_idx, 0]))), int(round(float(pts[k_idx, 1]))))
                    cv2.circle(canvas, center, 4, (0, 80, 255), -1, cv2.LINE_AA)

    return canvas


def build_synthetic_empty_image(height: int = 480, width: int = 640) -> np.ndarray:
    """Tạo ảnh tĩnh giả lập nền trơn trong bộ nhớ cho Test A (không có người)."""
    image = np.full((height, width, 3), 128, dtype=np.uint8)
    # Thêm dải màu nhẹ để tránh ảnh hoàn toàn đồng nhất nhưng không có hình dạng người.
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
        f"- Số lượng đối tượng phát hiện: {report.person_count}",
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
        f"- Kết luận bài kiểm thử: {status_label}",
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
            f"  * Đối tượng #{det.index + 1}: conf={conf_text}, bbox=[{bbox_text}], "
            f"keypoints={det.keypoint_count}, "
            f"tọa_độ_hợp_lệ={det.valid_coordinate_keypoints_count}, "
            f"khớp>=ngưỡng_conf={kpt_conf_text}"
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
        help="Ghi đè kích thước cạnh ảnh đầu vào khi suy luận (ví dụ 640).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Ghi đè ngưỡng confidence phát hiện đối tượng trong [0.0, 1.0].",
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

    config = load_config(
        config_path=args.config,
        project_root=project_root,
        cli_overrides=cli_overrides,
    )
    model = load_pose_model(config.model, project_root=project_root)

    print(
        f"[FallGuard AI] Đã nạp mô hình Pose: {config.model.path.name} | "
        f"task={getattr(model, 'task', None)} | device={config.model.device} | "
        f"imgsz={config.model.imgsz} | conf={config.model.confidence}"
    )

    status_a = "SKIPPED"
    status_b = "SKIPPED"

    # --- Test A: Ảnh giả lập không có người trong bộ nhớ ---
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
        )
        status_a = evaluate_test_a_status(report_a)
        print(format_report(report_a, task_status=status_a))

    # --- Test B: Ảnh tĩnh có người (ưu tiên ảnh chính thức có sẵn trong Ultralytics) ---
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
                raise ValueError(f"OpenCV không đọc được tệp ảnh kiểm thử: {image_b_path}")

            res_b, time_b_ms = run_single_inference(model, img_b, config.model)
            report_b = inspect_pose_result(
                result=res_b,
                image_shape=img_b.shape,
                inference_time_ms=time_b_ms,
                test_name=f"Test B — Ảnh tĩnh có người ({image_b_path.name})",
                expected_keypoints=config.model.expected_keypoints,
                keypoint_conf_threshold=config.visualization.keypoint_confidence_threshold,
            )
            status_b = evaluate_test_b_status(report_b)
            print(format_report(report_b, task_status=status_b))

            # Đồng bộ giữa `--save-output` (CLI ưu tiên cao nhất) và `runtime.save_outputs` (YAML).
            raw_save_target: str | Path | None = args.save_output
            if raw_save_target is None and config.save_outputs:
                raw_save_target = ALLOWED_OUTPUT_SUBDIR / "smoke_test_pose_output.jpg"

            if raw_save_target is not None and status_b == "PASS":
                safe_out_path = validate_save_output_path(
                    raw_save_target,
                    project_root=project_root,
                    input_image_path=image_b_path,
                )
                safe_out_path.parent.mkdir(parents=True, exist_ok=True)
                annotated = render_annotated_image(img_b, report_b, config.visualization)
                if not cv2.imwrite(str(safe_out_path), annotated):
                    raise RuntimeError(f"Không thể ghi ảnh minh họa tới: {safe_out_path}")
                print(f"[Test B] Đã lưu ảnh minh họa bbox + skeleton tại: {safe_out_path}")

    executed_statuses = [st for st in (status_a, status_b) if st != "SKIPPED"]
    overall_pass = bool(executed_statuses) and all(st == "PASS" for st in executed_statuses)
    print(
        f"[TỔNG KẾT PHASE 1.2] Test A: {status_a} | Test B: {status_b} | "
        f"Tổng thể: {'PASS' if overall_pass else 'NOT PASS'}"
    )
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
