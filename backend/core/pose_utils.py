"""Các tiện ích dùng chung cho cấu hình, bảo vệ đường dẫn và suy luận YOLOv8n-Pose trên CPU.

Tách tối thiểu từ `scripts/smoke_test_pose.py` tại Phase 1.3 để tái sử dụng nhất quán giữa
smoke test ảnh tĩnh (Phase 1.2/1.2A) và pipeline xử lý video MP4 (Phase 1.3), giữ nguyên
100% tính tương thích và toàn bộ quy tắc kiểm tra tình huống biên.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import yaml

# Xác định thư mục gốc dự án (PROJECT_ROOT) độc lập với thư mục làm việc hiện hành (CWD).
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Danh sách trọng số được phê duyệt và thư mục/định dạng xuất đầu ra hợp lệ.
APPROVED_MODEL_FILENAMES: tuple[str, ...] = ("yolov8n-pose.pt",)
ALLOWED_OUTPUT_SUBDIR = Path("results") / "tmp"
ALLOWED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4"})

# Giá trị mặc định đồng bộ với `configs/default.yaml` (Phase 1.3B.1 — 768 tạm thời cho MP4).
DEFAULT_MODEL_IMGSZ = 768
DEFAULT_PERSON_CONFIDENCE = 0.40
DEFAULT_KEYPOINT_CONFIDENCE = 0.40
COCO_EXPECTED_KEYPOINTS = 17

# Các chỉ số điểm khớp cốt lõi (mũi, vai trái/phải, hông trái/phải, gối trái/phải) chuẩn COCO.
CORE_BODY_KEYPOINT_INDICES: tuple[int, ...] = (0, 5, 6, 11, 12, 13, 14)

PoseQualityStatus = Literal["sufficient", "low_quality", "invalid_geometry"]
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


def _require_strict_bool(value: Any, field_name: str) -> bool:
    """Xác thực kiểu Boolean chuẩn (chỉ nhận True/False; từ chối chuỗi, số, None)."""
    if not isinstance(value, bool):
        raise ValueError(
            f"Tham số '{field_name}' phải là kiểu boolean (true/false), nhận được: "
            f"{value!r} ({type(value).__name__})."
        )
    return value


def _require_strict_int(value: Any, field_name: str) -> int:
    """Xác thực kiểu số nguyên chuẩn (từ chối bool, float, chuỗi sai định dạng)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Tham số '{field_name}' phải là số nguyên (int), nhận được: "
            f"{value!r} ({type(value).__name__})."
        )
    return value


def _require_finite_float(value: Any, field_name: str) -> float:
    """Xác thực kiểu số thực hữu hạn (từ chối bool, NaN, Inf, chuỗi sai định dạng)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"Tham số '{field_name}' phải là số thực (float/int), nhận được: "
            f"{value!r} ({type(value).__name__})."
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Tham số '{field_name}' phải hữu hạn (không nhận NaN/Inf): {value!r}.")
    return fval


@dataclass(frozen=True)
class PoseModelConfig:
    """Cấu hình nạp và suy luận mô hình YOLOv8n-Pose trên CPU."""

    path: Path
    device: str = "cpu"
    imgsz: int = DEFAULT_MODEL_IMGSZ
    confidence: float = DEFAULT_PERSON_CONFIDENCE
    expected_keypoints: int = COCO_EXPECTED_KEYPOINTS


@dataclass(frozen=True)
class PoseQualityConfig:
    """Cấu hình đánh giá chất lượng dữ liệu Pose (không loại người nằm ngang hay đứng yên)."""

    min_bbox_width_px: float = 12.0
    min_bbox_height_px: float = 12.0
    min_bbox_area_px: float = 200.0
    min_confident_keypoints: int = 4
    min_core_keypoints: int = 2

    def __post_init__(self) -> None:
        w = _require_finite_float(self.min_bbox_width_px, "min_bbox_width_px")
        h = _require_finite_float(self.min_bbox_height_px, "min_bbox_height_px")
        area = _require_finite_float(self.min_bbox_area_px, "min_bbox_area_px")
        min_kpts = _require_strict_int(self.min_confident_keypoints, "min_confident_keypoints")
        min_core = _require_strict_int(self.min_core_keypoints, "min_core_keypoints")

        if w <= 0.0 or h <= 0.0 or area <= 0.0:
            raise ValueError(
                "Các ngưỡng kích thước và diện tích bounding box phải là số dương (> 0)."
            )
        if not (0 <= min_kpts <= COCO_EXPECTED_KEYPOINTS):
            raise ValueError(
                f"min_confident_keypoints phải nằm trong [0, {COCO_EXPECTED_KEYPOINTS}], "
                f"nhận được: {min_kpts}."
            )
        max_core = len(CORE_BODY_KEYPOINT_INDICES)
        if not (0 <= min_core <= max_core):
            raise ValueError(
                f"min_core_keypoints phải nằm trong [0, {max_core}], nhận được: {min_core}."
            )
        if min_core > min_kpts:
            raise ValueError(
                f"min_core_keypoints ({min_core}) không được lớn hơn "
                f"min_confident_keypoints ({min_kpts})."
            )


@dataclass(frozen=True)
class VisualizationConfig:
    """Cấu hình vẽ minh họa bounding box và skeleton."""

    show_bbox: bool = True
    show_skeleton: bool = True
    keypoint_confidence_threshold: float = DEFAULT_KEYPOINT_CONFIDENCE


@dataclass(frozen=True)
class SmokeTestConfig:
    """Cấu hình tổng hợp đọc từ YAML/.env/CLI cho mô hình Pose, chất lượng và hiển thị."""

    model: PoseModelConfig
    visualization: VisualizationConfig
    pose_quality: PoseQualityConfig = field(default_factory=PoseQualityConfig)
    save_outputs: bool = False


@dataclass(frozen=True)
class DetectedPose:
    """Thông tin một lượt phát hiện người thô kèm đánh giá chất lượng Pose (không phải Track ID)."""

    index: int
    bbox_xyxy: tuple[float, float, float, float]
    object_confidence: float | None
    keypoints_xy: np.ndarray | None
    keypoints_conf: np.ndarray | None
    keypoint_count: int
    valid_coordinate_keypoints_count: int
    confident_keypoints_count: int | None
    in_bounds_keypoints_count: int = 0
    out_of_bounds_keypoints_count: int = 0
    core_confident_keypoints_count: int | None = None
    bbox_geometry_valid: bool = True
    quality_status: PoseQualityStatus = "sufficient"
    quality_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class PoseInspectionReport:
    """Báo cáo kết quả kiểm tra đầu ra suy luận Pose Estimation cho 1 khung hình."""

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

    @property
    def qualified_person_count(self) -> int:
        """Số lượt phát hiện đạt đầy đủ tiêu chí chất lượng Pose đã cấu hình."""
        return sum(1 for det in self.detections if det.quality_status == "sufficient")

    @property
    def low_quality_person_count(self) -> int:
        """Số lượt phát hiện có hình học hợp lệ nhưng thiếu khớp tin cậy (cần lưu ý sau này)."""
        return sum(1 for det in self.detections if det.quality_status == "low_quality")

    @property
    def invalid_geometry_person_count(self) -> int:
        """Số lượt phát hiện có hình học bounding box không hợp lệ."""
        return sum(1 for det in self.detections if det.quality_status == "invalid_geometry")


def _validate_safe_cache_dir(
    raw_dir: Path,
    project_root: Path,
    cache_root_resolved: Path,
    root_resolved: Path,
) -> Path:
    """Kiểm tra chặt chuỗi thư mục cache (không symlink/junction) trước và sau resolve."""
    _assert_no_link_within_root(raw_dir, project_root)
    if _is_symlink_or_junction(raw_dir):
        raise ValueError(f"Thư mục cache không được là symlink/junction: {raw_dir}")
    resolved = raw_dir.resolve(strict=False)
    if not resolved.is_relative_to(cache_root_resolved) or not resolved.is_relative_to(
        root_resolved
    ):
        raise ValueError(
            f"Thư mục cache '{raw_dir}' giải quyết tới '{resolved}' nằm ngoài phạm vi "
            f"cho phép '{cache_root_resolved}'."
        )
    return resolved


def configure_process_environment(
    project_root: Path = PROJECT_ROOT,
    env: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Bảo đảm YOLO_AUTOINSTALL=False và mọi thư mục cache nằm an toàn trong `.cache/`.

    - Dừng với RuntimeError nếu `YOLO_AUTOINSTALL` đã đặt giá trị khác `False`/`0`.
    - Kiểm tra symlink/Windows junction cho `.cache/`, `.cache/ultralytics/`, `.cache/torch/`
      và toàn bộ chuỗi thư mục override TRƯỚC khi gọi `.resolve()`.
    - Không bao giờ trả về hoặc fallback sang thư mục cache không an toàn.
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

    root_resolved = project_root.resolve(strict=False)
    cache_subpath = _assert_safe_subdir_chain(project_root, Path(".cache"))
    cache_root = cache_subpath.resolve(strict=False)
    if not cache_root.is_relative_to(root_resolved):
        raise ValueError(
            f"Thư mục cache '{cache_subpath}' giải quyết ra ngoài workspace '{root_resolved}'."
        )

    default_specs = (
        ("YOLO_CONFIG_DIR", Path(".cache") / "ultralytics"),
        ("TORCH_HOME", Path(".cache") / "torch"),
    )
    applied: dict[str, str] = {"YOLO_AUTOINSTALL": "False"}
    for key, rel_subdir in default_specs:
        # Luôn kiểm tra an toàn thư mục mặc định TRƯỚC khi dùng hoặc làm fallback.
        raw_default_dir = _assert_safe_subdir_chain(project_root, rel_subdir)
        safe_default_dir = _validate_safe_cache_dir(
            raw_dir=raw_default_dir,
            project_root=project_root,
            cache_root_resolved=cache_root,
            root_resolved=root_resolved,
        )

        use_dir = safe_default_dir
        current = target_env.get(key)
        if current is not None and current.strip() != "":
            cand = Path(current.strip())
            if not cand.is_absolute():
                cand = project_root / cand

            # Nếu biến môi trường override chứa symlink/junction -> chặn ngay, không bỏ qua.
            if _is_symlink_or_junction(cand):
                raise ValueError(
                    f"Biến môi trường {key}='{current}' trỏ tới symlink/junction không được phép."
                )
            _assert_no_link_within_root(cand, project_root)

            resolved_current = cand.resolve(strict=False)
            if resolved_current.is_relative_to(cache_root) and resolved_current.is_relative_to(
                root_resolved
            ):
                use_dir = resolved_current
            # Nếu là thư mục thông thường từ shell bên ngoài workspace -> ép về safe_default_dir
            # đã xác minh an toàn.

        target_env[key] = str(use_dir)
        applied[key] = str(use_dir)
    return applied


def _is_symlink_or_junction(path: Path) -> bool:
    """Kiểm tra một đường dẫn có phải là symlink hoặc Windows junction hay không."""
    is_junc = getattr(os.path, "isjunction", None)
    return path.is_symlink() or (callable(is_junc) and bool(is_junc(path)))


def _assert_safe_subdir_chain(project_root: Path, relative_subdir: Path) -> Path:
    """Kiểm tra từng thư mục con từ `project_root` xuống TRƯỚC khi gọi `.resolve()`.

    Ngăn chặn lỗ hổng nếu chính `results/`, `results/tmp/`, `models/` hoặc `.cache/`
    là symlink hoặc Windows junction trỏ ra ngoài workspace.
    """
    current = project_root
    for part in relative_subdir.parts:
        current = current / part
        if _is_symlink_or_junction(current):
            raise ValueError(
                f"Phát hiện liên kết (symlink/junction) không được phép tại thư mục: {current}"
            )
    return current


def _assert_no_link_within_root(target_path: Path, project_root: Path) -> None:
    """Kiểm tra không có thành phần symlink/junction từ `target_path` đi lên tới `project_root`."""
    root_resolved = project_root.resolve(strict=False)
    for candidate in (target_path, *target_path.parents):
        if candidate == project_root or candidate == root_resolved:
            break
        if _is_symlink_or_junction(candidate):
            raise ValueError(
                f"Phát hiện liên kết (symlink/junction) không được phép trong đường dẫn: "
                f"{candidate}"
            )


def assert_no_symlink_escape(
    target_path: Path,
    allowed_dir: Path,
    project_root: Path | None = None,
) -> None:
    """Chặn symlink hoặc Windows junction trên thư mục cha, đích và đường dẫn mục tiêu."""
    if project_root is not None:
        _assert_no_link_within_root(allowed_dir, project_root)
        _assert_no_link_within_root(target_path, project_root)
    if _is_symlink_or_junction(allowed_dir):
        raise ValueError(f"Thư mục đích được phép không được là symlink/junction: {allowed_dir}")
    resolved_allowed = allowed_dir.resolve(strict=False)
    for candidate in (target_path, *target_path.parents):
        if _is_symlink_or_junction(candidate):
            resolved_link = candidate.resolve(strict=False)
            if not resolved_link.is_relative_to(resolved_allowed):
                raise ValueError(
                    f"Phát hiện liên kết (symlink/junction) vượt khỏi thư mục được phép "
                    f"'{allowed_dir}': {candidate}"
                )
        if candidate == allowed_dir or candidate == resolved_allowed:
            break


def validate_approved_model_path(
    model_path: Path,
    project_root: Path = PROJECT_ROOT,
    approved_filenames: tuple[str, ...] = APPROVED_MODEL_FILENAMES,
) -> Path:
    """Xác minh đường dẫn gốc và đường dẫn sau resolve của trọng số trong `<PROJECT_ROOT>/models/`.

    Kiểm tra symlink/junction và tên tệp gốc TRƯỚC khi resolve để chặn alias bên trong `models/`
    hoặc liên kết trỏ tới tệp trọng số ngoài phạm vi phê duyệt.
    """
    root_resolved = project_root.resolve(strict=False)
    raw_models_dir = _assert_safe_subdir_chain(project_root, Path("models"))
    models_dir = raw_models_dir.resolve(strict=False)
    if not models_dir.is_relative_to(root_resolved):
        raise ValueError(f"Thư mục models '{raw_models_dir}' vượt khỏi workspace.")

    candidate = model_path if model_path.is_absolute() else (project_root / model_path)

    # Kiểm tra symlink/junction trên chính đường dẫn gốc trước khi resolve (chặn cả alias nội bộ).
    if _is_symlink_or_junction(candidate):
        raise ValueError(
            f"Đường dẫn trọng số '{candidate}' là symlink/junction không được phép "
            "(chặn alias hoặc chuyển hướng trọng số)."
        )
    assert_no_symlink_escape(candidate, raw_models_dir, project_root=project_root)

    # Kiểm tra tên tệp và thư mục cha của đường dẫn gốc chưa resolve:
    # Chỉ cho phép tệp nằm trực tiếp trong `<PROJECT_ROOT>/models/` (chặn thư mục con như
    # `models/other/yolov8n-pose.pt`, chặn traversal `..` và chặn alias tên lạ).
    if candidate.name not in approved_filenames:
        raise ValueError(
            f"Trọng số '{candidate.name}' chưa được phê duyệt "
            f"(chỉ cho phép: {', '.join(approved_filenames)})."
        )
    if candidate.parent not in {raw_models_dir, models_dir}:
        raise ValueError(
            f"Đường dẫn trọng số '{model_path}' nằm ngoài thư mục được phép '{models_dir}' "
            "(chỉ cho phép tệp trực tiếp trong thư mục models/)."
        )

    resolved_model = candidate.resolve(strict=False)
    approved_targets = {models_dir / name for name in approved_filenames}
    if (
        not resolved_model.is_relative_to(root_resolved)
        or resolved_model.parent != models_dir
        or resolved_model not in approved_targets
    ):
        raise ValueError(
            f"Đường dẫn trọng số '{model_path}' sau chuẩn hóa ('{resolved_model}') nằm ngoài "
            f"phạm vi được phê duyệt trực tiếp trong '{models_dir}'."
        )
    return resolved_model


def _paths_point_to_same_file(path_a: Path, path_b: Path) -> bool:
    """Kiểm tra hai đường dẫn có trỏ cùng một tệp (kể cả hardlink/alias nếu HĐH hỗ trợ)."""
    if path_a == path_b:
        return True
    try:
        if path_a.exists() and path_b.exists():
            return os.path.samefile(path_a, path_b)
    except OSError:
        return False
    return False


def _validate_output_in_allowed_tmp(
    raw_output_path: str | Path,
    allowed_extensions: frozenset[str],
    project_root: Path = PROJECT_ROOT,
    input_path: Path | None = None,
    protected_paths: Sequence[Path] | None = None,
    allow_overwrite: bool = False,
    media_label: str = "tệp",
) -> Path:
    """Kiểm tra đích lưu an toàn trong `<PROJECT_ROOT>/results/tmp/` và chống ghi đè."""
    root_resolved = project_root.resolve(strict=False)

    # 1. Kiểm tra symlink/junction trên `results` và `results/tmp` TRƯỚC khi resolve.
    raw_allowed_dir = _assert_safe_subdir_chain(project_root, ALLOWED_OUTPUT_SUBDIR)
    allowed_dir = raw_allowed_dir.resolve(strict=False)
    if not allowed_dir.is_relative_to(root_resolved):
        raise ValueError(
            f"Thư mục đầu ra được phép '{raw_allowed_dir}' giải quyết ra ngoài workspace."
        )

    # 2. Xây dựng đường dẫn chưa resolve và kiểm tra mọi thành phần symlink/junction.
    candidate = Path(raw_output_path)
    if not candidate.is_absolute():
        candidate = project_root / candidate

    assert_no_symlink_escape(candidate, raw_allowed_dir, project_root=project_root)

    # 3. Resolve đích cuối cùng và xác minh nằm chặt trong cả workspace lẫn `results/tmp/`.
    resolved_target = candidate.resolve(strict=False)
    if (
        not resolved_target.is_relative_to(root_resolved)
        or not resolved_target.is_relative_to(allowed_dir)
        or resolved_target == allowed_dir
    ):
        raise ValueError(
            f"Đường dẫn lưu {media_label} '{raw_output_path}' không hợp lệ: chỉ cho phép ghi tệp "
            f"bên trong '{allowed_dir}'."
        )

    if resolved_target.suffix.lower() not in allowed_extensions:
        raise ValueError(
            f"Định dạng tệp lưu {media_label} '{resolved_target.suffix}' không được hỗ trợ "
            f"(chỉ cho phép: {', '.join(sorted(allowed_extensions))})."
        )

    # 4. Chống ghi đè tệp đầu vào hiện tại (kể cả qua alias/hardlink).
    if input_path is not None:
        resolved_input = input_path.resolve(strict=False)
        if _paths_point_to_same_file(resolved_target, resolved_input):
            raise ValueError(f"Không được phép ghi đè trực tiếp lên tệp {media_label} đầu vào.")

    # 5. Chống ghi đè các tệp nguồn được bảo vệ khác (nếu chỉ định).
    if protected_paths:
        for p in protected_paths:
            if _paths_point_to_same_file(resolved_target, p.resolve(strict=False)):
                raise ValueError(f"Không được phép ghi đè lên tệp nguồn được bảo vệ: '{p.name}'.")

    # 6. Mặc định KHÔNG cho phép ghi đè tệp đã tồn tại (bảo vệ mọi video nguồn khác & output cũ).
    if not allow_overwrite and (
        resolved_target.exists() or _is_symlink_or_junction(resolved_target)
    ):
        raise FileExistsError(
            f"Tệp đầu ra đã tồn tại và mặc định không được ghi đè để bảo vệ video nguồn/kết quả "
            f"cũ: '{resolved_target}'. Vui lòng chọn tên tệp đầu ra mới."
        )

    return resolved_target


def validate_save_output_path(
    raw_output_path: str | Path,
    project_root: Path = PROJECT_ROOT,
    input_image_path: Path | None = None,
    allow_overwrite: bool = False,
) -> Path:
    """Chỉ cho phép lưu ảnh minh họa bên trong `<PROJECT_ROOT>/results/tmp/`."""
    return _validate_output_in_allowed_tmp(
        raw_output_path=raw_output_path,
        allowed_extensions=ALLOWED_IMAGE_EXTENSIONS,
        project_root=project_root,
        input_path=input_image_path,
        allow_overwrite=allow_overwrite,
        media_label="ảnh",
    )


def validate_video_output_path(
    raw_output_path: str | Path,
    project_root: Path = PROJECT_ROOT,
    input_video_path: Path | None = None,
    protected_paths: Sequence[Path] | None = None,
    allow_overwrite: bool = False,
) -> Path:
    """Chỉ cho phép lưu video MP4 chú thích trong `results/tmp/` và chống ghi đè tệp có sẵn."""
    return _validate_output_in_allowed_tmp(
        raw_output_path=raw_output_path,
        allowed_extensions=ALLOWED_VIDEO_EXTENSIONS,
        project_root=project_root,
        input_path=input_video_path,
        protected_paths=protected_paths,
        allow_overwrite=allow_overwrite,
        media_label="video",
    )


def join_project_path(raw_path: str | Path, project_root: Path = PROJECT_ROOT) -> Path:
    """Ghép đường dẫn tương đối vào `project_root` MÀ KHÔNG gọi `.resolve()` trên đường dẫn con.

    Giữ nguyên thông tin symlink/junction/alias để các hàm bảo mật kiểm tra trước khi resolve.
    """
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return project_root.resolve(strict=False) / candidate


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
    quality_cfg = raw_data.get("pose_quality", {}) or {}
    vis_cfg = raw_data.get("visualization", {}) or {}
    runtime_cfg = raw_data.get("runtime", {}) or {}

    dotenv_values = parse_dotenv_file(project_root / ".env")
    overrides = cli_overrides or {}

    # 1. Đường dẫn model (GIỮ nguyên đường dẫn chưa resolve để bảo toàn kiểm tra symlink/alias)
    raw_model_path = (
        overrides.get("model_path")
        or _get_override("YOLO_POSE_MODEL_PATH", dotenv_values, process_env)
        or model_cfg.get("path")
        or "models/yolov8n-pose.pt"
    )
    model_path_candidate = join_project_path(raw_model_path, project_root)

    # 2. Thiết bị suy luận (chỉ cho phép chạy CPU-first)
    device = str(
        overrides.get("device")
        or _get_override("AI_DEVICE", dotenv_values, process_env)
        or model_cfg.get("device")
        or "cpu"
    ).lower()
    if device != "cpu":
        raise ValueError(
            f"Cấu hình hiện tại chỉ cho phép chạy trên CPU (device='cpu'), "
            f"nhận được device='{device}'."
        )

    # 3. Kích thước ảnh và ngưỡng confidence nhận diện đối tượng (không phải xác suất té ngã)
    raw_imgsz = (
        overrides.get("imgsz")
        if overrides.get("imgsz") is not None
        else model_cfg.get("imgsz", DEFAULT_MODEL_IMGSZ)
    )
    imgsz = _require_strict_int(raw_imgsz, "model.imgsz")

    env_conf = _get_override("POSE_CONFIDENCE_THRESHOLD", dotenv_values, process_env)
    if overrides.get("confidence") is not None:
        confidence = _require_finite_float(overrides["confidence"], "model.confidence")
    elif env_conf is not None:
        try:
            confidence = _require_finite_float(float(env_conf), "POSE_CONFIDENCE_THRESHOLD")
        except ValueError as exc:
            raise ValueError(
                f"Giá trị POSE_CONFIDENCE_THRESHOLD='{env_conf}' không hợp lệ."
            ) from exc
    else:
        confidence = _require_finite_float(
            model_cfg.get("confidence", DEFAULT_PERSON_CONFIDENCE),
            "model.confidence",
        )

    raw_expected_kpts = model_cfg.get("expected_keypoints", COCO_EXPECTED_KEYPOINTS)
    expected_keypoints = _require_strict_int(raw_expected_kpts, "model.expected_keypoints")

    # 4. Cấu hình hiển thị khung bao & khung xương và đánh giá chất lượng Pose
    env_kpt_conf = _get_override("KEYPOINT_CONFIDENCE_THRESHOLD", dotenv_values, process_env)
    if overrides.get("keypoint_confidence_threshold") is not None:
        kpt_conf_threshold = _require_finite_float(
            overrides["keypoint_confidence_threshold"],
            "visualization.keypoint_confidence_threshold",
        )
    elif env_kpt_conf is not None:
        try:
            kpt_conf_threshold = _require_finite_float(
                float(env_kpt_conf), "KEYPOINT_CONFIDENCE_THRESHOLD"
            )
        except ValueError as exc:
            raise ValueError(
                f"Giá trị KEYPOINT_CONFIDENCE_THRESHOLD='{env_kpt_conf}' không hợp lệ."
            ) from exc
    else:
        kpt_conf_threshold = _require_finite_float(
            vis_cfg.get("keypoint_confidence_threshold", DEFAULT_KEYPOINT_CONFIDENCE),
            "visualization.keypoint_confidence_threshold",
        )

    show_bbox = (
        _require_strict_bool(vis_cfg["show_bbox"], "visualization.show_bbox")
        if "show_bbox" in vis_cfg
        else True
    )
    show_skeleton = (
        _require_strict_bool(vis_cfg["show_skeleton"], "visualization.show_skeleton")
        if "show_skeleton" in vis_cfg
        else True
    )
    save_outputs = (
        _require_strict_bool(runtime_cfg["save_outputs"], "runtime.save_outputs")
        if "save_outputs" in runtime_cfg
        else False
    )

    if imgsz <= 0:
        raise ValueError(f"Kích thước ảnh imgsz phải > 0, nhận được: {imgsz}")
    if not (0.0 <= confidence <= 1.0):
        raise ValueError(f"Ngưỡng confidence phải nằm trong [0.0, 1.0], nhận được: {confidence}")
    if not (0.0 <= kpt_conf_threshold <= 1.0):
        raise ValueError(
            f"Ngưỡng keypoint_confidence_threshold phải nằm trong [0.0, 1.0], "
            f"nhận được: {kpt_conf_threshold}"
        )
    if expected_keypoints != COCO_EXPECTED_KEYPOINTS:
        raise ValueError(
            f"expected_keypoints={expected_keypoints} không tương thích với mô hình COCO Pose "
            f"{COCO_EXPECTED_KEYPOINTS} điểm khớp."
        )

    pose_quality_cfg = PoseQualityConfig(
        min_bbox_width_px=_require_finite_float(
            quality_cfg.get("min_bbox_width_px", 12.0), "pose_quality.min_bbox_width_px"
        ),
        min_bbox_height_px=_require_finite_float(
            quality_cfg.get("min_bbox_height_px", 12.0), "pose_quality.min_bbox_height_px"
        ),
        min_bbox_area_px=_require_finite_float(
            quality_cfg.get("min_bbox_area_px", 200.0), "pose_quality.min_bbox_area_px"
        ),
        min_confident_keypoints=_require_strict_int(
            quality_cfg.get("min_confident_keypoints", 4),
            "pose_quality.min_confident_keypoints",
        ),
        min_core_keypoints=_require_strict_int(
            quality_cfg.get("min_core_keypoints", 2),
            "pose_quality.min_core_keypoints",
        ),
    )

    return SmokeTestConfig(
        model=PoseModelConfig(
            path=model_path_candidate,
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
        pose_quality=pose_quality_cfg,
        save_outputs=save_outputs,
    )


def load_pose_model(
    model_config: PoseModelConfig,
    project_root: Path = PROJECT_ROOT,
) -> Any:
    """Kiểm tra biến môi trường, đường dẫn phê duyệt và tệp cục bộ rồi mới nạp YOLOv8n-Pose."""
    if model_config.device != "cpu":
        raise ValueError(f"Chỉ hỗ trợ nạp mô hình trên CPU, nhận được: {model_config.device}")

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
    """Chạy đúng một lượt suy luận CPU trên một khung hình và đo thời gian bằng perf_counter()."""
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
        raise RuntimeError("Ultralytics trả về danh sách kết quả rỗng cho khung hình đầu vào.")
    return results[0], elapsed_ms


def _to_numpy(value: Any) -> np.ndarray | None:
    """Chuyển đổi an toàn tensor PyTorch hoặc mảng sang NumPy array."""
    if value is None:
        return None
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _is_keypoint_coord_valid_and_in_bounds(
    px: float,
    py: float,
    img_w: int,
    img_h: int,
) -> bool:
    """Quy tắc biên thống nhất giữa đếm keypoints và hiển thị: `0 <= x < W` và `0 <= y < H`.

    Quy ước `(0.0, 0.0)` là điểm khớp khuyết theo chuẩn COCO/Ultralytics.
    """
    if not (math.isfinite(px) and math.isfinite(py)):
        return False
    if px == 0.0 and py == 0.0:
        return False
    return 0.0 <= px < float(img_w) and 0.0 <= py < float(img_h)


def _evaluate_detection_quality(
    bbox: tuple[float, float, float, float],
    person_kpts: np.ndarray,
    person_kpts_conf: np.ndarray | None,
    image_shape: tuple[int, int, int],
    keypoint_conf_threshold: float,
    quality_config: PoseQualityConfig,
) -> tuple[int, int, int | None, int | None, bool, PoseQualityStatus, tuple[str, ...]]:
    """Đánh giá chất lượng kỹ thuật của 1 detection (KHÔNG phải xác nhận đối tượng là người).

    - Không loại bỏ người nằm ngang, đang ngồi, cúi thấp, bất động hoặc che khuất một phần.
    - Không đánh dấu `sufficient` nếu thiếu `keypoints.conf` (không tạo confidence giả).
    - Sử dụng thống nhất quy tắc biên `0 <= x < image_width` và `0 <= y < image_height`.
    """
    img_h, img_w = int(image_shape[0]), int(image_shape[1])
    x1, y1, x2, y2 = bbox
    reasons: list[str] = []

    finite_bbox = all(np.isfinite(v) for v in bbox)
    bbox_w = x2 - x1
    bbox_h = y2 - y1
    bbox_area = bbox_w * bbox_h

    clipped_x1 = max(0.0, min(x1, float(img_w)))
    clipped_y1 = max(0.0, min(y1, float(img_h)))
    clipped_x2 = max(0.0, min(x2, float(img_w)))
    clipped_y2 = max(0.0, min(y2, float(img_h)))
    visible_w = clipped_x2 - clipped_x1
    visible_h = clipped_y2 - clipped_y1

    bbox_geometry_valid = True
    if not finite_bbox or bbox_w <= 0.0 or bbox_h <= 0.0:
        bbox_geometry_valid = False
        reasons.append("Hộp bao có tọa độ hoặc chiều rộng/cao <= 0 không hợp lệ.")
    elif visible_w <= 0.0 or visible_h <= 0.0:
        bbox_geometry_valid = False
        reasons.append("Hộp bao nằm hoàn toàn ngoài phạm vi khung hình.")
    elif (
        bbox_w < quality_config.min_bbox_width_px
        or bbox_h < quality_config.min_bbox_height_px
        or bbox_area < quality_config.min_bbox_area_px
    ):
        bbox_geometry_valid = False
        reasons.append("Hộp bao nhỏ hơn ngưỡng kích thước/diện tích tối thiểu hợp lệ.")

    # Đếm tọa độ hữu hạn trong phạm vi [0, W) x [0, H) và ngoài phạm vi (thống nhất với hàm vẽ).
    xs = person_kpts[:, 0]
    ys = person_kpts[:, 1]
    finite_mask = np.isfinite(xs) & np.isfinite(ys)
    nonzero_mask = finite_mask & ~((xs == 0.0) & (ys == 0.0))
    in_bounds_mask = (
        nonzero_mask & (xs >= 0.0) & (xs < float(img_w)) & (ys >= 0.0) & (ys < float(img_h))
    )
    oob_mask = nonzero_mask & ~in_bounds_mask

    in_bounds_count = int(np.sum(in_bounds_mask))
    oob_count = int(np.sum(oob_mask))
    if oob_count > 0:
        reasons.append(f"Có {oob_count} điểm khớp nằm ngoài phạm vi khung hình ({img_w}x{img_h}).")

    confident_count: int | None = None
    core_confident_count: int | None = None
    if person_kpts_conf is not None:
        conf_in_bounds_mask = (
            in_bounds_mask
            & np.isfinite(person_kpts_conf)
            & (person_kpts_conf >= keypoint_conf_threshold)
        )
        confident_count = int(np.sum(conf_in_bounds_mask))
        valid_core_indices = [i for i in CORE_BODY_KEYPOINT_INDICES if i < person_kpts.shape[0]]
        core_confident_count = int(
            sum(1 for i in valid_core_indices if bool(conf_in_bounds_mask[i]))
        )

    if not bbox_geometry_valid:
        return (
            in_bounds_count,
            oob_count,
            confident_count,
            core_confident_count,
            False,
            "invalid_geometry",
            tuple(reasons),
        )

    # Phân loại chất lượng kỹ thuật (chỉ đánh dấu, luôn bảo toàn dữ liệu phát hiện thô).
    low_quality = False
    if person_kpts_conf is None:
        low_quality = True
        reasons.append(
            "Thiếu dữ liệu độ tin cậy keypoints (keypoints.conf=None); không đánh giá "
            "đủ tin cậy khi chỉ có tọa độ."
        )
    else:
        assert confident_count is not None
        if confident_count < quality_config.min_confident_keypoints:
            low_quality = True
            reasons.append(
                f"Số điểm khớp đạt ngưỡng ({confident_count}) < tối thiểu "
                f"({quality_config.min_confident_keypoints})."
            )
        if (
            core_confident_count is not None
            and core_confident_count < quality_config.min_core_keypoints
        ):
            low_quality = True
            reasons.append(
                f"Số điểm khớp cốt lõi đạt ngưỡng ({core_confident_count}) < tối thiểu "
                f"({quality_config.min_core_keypoints})."
            )

    status: PoseQualityStatus = "low_quality" if low_quality else "sufficient"
    return (
        in_bounds_count,
        oob_count,
        confident_count,
        core_confident_count,
        True,
        status,
        tuple(reasons),
    )


def inspect_pose_result(
    result: Any,
    image_shape: tuple[int, int, int],
    inference_time_ms: float,
    test_name: str,
    expected_keypoints: int = COCO_EXPECTED_KEYPOINTS,
    keypoint_conf_threshold: float = DEFAULT_KEYPOINT_CONFIDENCE,
    quality_config: PoseQualityConfig | None = None,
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
    active_quality_cfg = quality_config or PoseQualityConfig()
    detections: list[DetectedPose] = []
    for idx in range(person_count):
        bbox = tuple(float(v) for v in boxes_xyxy[idx])
        obj_conf = float(boxes_conf[idx]) if boxes_conf is not None else None
        person_kpts = kpts_xy[idx]
        person_kpts_conf = kpts_conf[idx] if kpts_conf is not None else None

        valid_coord_count = int(
            np.sum(
                np.isfinite(person_kpts[:, 0])
                & np.isfinite(person_kpts[:, 1])
                & ~((person_kpts[:, 0] == 0.0) & (person_kpts[:, 1] == 0.0))
            )
        )
        (
            in_bounds_count,
            oob_count,
            confident_count,
            core_confident_count,
            bbox_geom_valid,
            quality_status,
            quality_reasons,
        ) = _evaluate_detection_quality(
            bbox=bbox,
            person_kpts=person_kpts,
            person_kpts_conf=person_kpts_conf,
            image_shape=image_shape,
            keypoint_conf_threshold=keypoint_conf_threshold,
            quality_config=active_quality_cfg,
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
                in_bounds_keypoints_count=in_bounds_count,
                out_of_bounds_keypoints_count=oob_count,
                core_confident_keypoints_count=core_confident_count,
                bbox_geometry_valid=bbox_geom_valid,
                quality_status=quality_status,
                quality_reasons=quality_reasons,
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


def _is_keypoint_drawable(
    pts: np.ndarray,
    confs: np.ndarray | None,
    point_idx: int,
    kpt_thresh: float,
    image_shape: tuple[int, int, int] | None = None,
) -> bool:
    """Kiểm tra điểm khớp hữu hạn, nằm trong `[0, W) x [0, H)` và đạt ngưỡng hiển thị."""
    if point_idx >= pts.shape[0]:
        return False
    px, py = float(pts[point_idx, 0]), float(pts[point_idx, 1])
    if image_shape is not None:
        img_h, img_w = int(image_shape[0]), int(image_shape[1])
        if not _is_keypoint_coord_valid_and_in_bounds(px, py, img_w, img_h):
            return False
    else:
        if not (math.isfinite(px) and math.isfinite(py)) or (px == 0.0 and py == 0.0):
            return False
    if confs is not None:
        cval = float(confs[point_idx])
        return math.isfinite(cval) and cval >= kpt_thresh
    return True


def _round_point_clamped(px: float, py: float, img_w: int, img_h: int) -> tuple[int, int]:
    """Làm tròn tọa độ điểm khớp để vẽ và giữ chặt trong `[0, W-1] x [0, H-1]`."""
    cx = max(0, min(int(round(px)), img_w - 1))
    cy = max(0, min(int(round(py)), img_h - 1))
    return cx, cy


def _rects_overlap(rect_a: tuple[int, int, int, int], rect_b: tuple[int, int, int, int]) -> bool:
    """Kiểm tra hai hình chữ nhật nhãn (x1, y1, x2, y2) có chồng chéo nhau không."""
    ax1, ay1, ax2, ay2 = rect_a
    bx1, by1, bx2, by2 = rect_b
    return not (ax2 <= bx1 or ax1 >= bx2 or ay2 <= by1 or ay1 >= by2)


def _compute_safe_label_rect(
    anchor_x: int,
    anchor_y: int,
    pill_w: int,
    pill_h: int,
    img_w: int,
    img_h: int,
    placed_rects: list[tuple[int, int, int, int]],
    reserved_top_rects: Sequence[tuple[int, int, int, int]] = (),
) -> tuple[int, int, int, int]:
    """Đặt nhãn nằm gọn trong khung ảnh và dịch vị trí để giảm chồng chéo ở vùng đông người."""
    margin = 2
    max_x = max(margin, img_w - pill_w - margin)
    x1 = max(margin, min(anchor_x, max_x))

    preferred_y = anchor_y - pill_h - 3
    if preferred_y < margin:
        preferred_y = anchor_y + 3
    max_y = max(margin, img_h - pill_h - margin)
    base_y = max(margin, min(preferred_y, max_y))

    all_occupied = list(reserved_top_rects) + placed_rects
    step = pill_h + 3
    candidate_ys = [base_y]
    for k in range(1, 7):
        candidate_ys.append(max(margin, min(base_y + k * step, max_y)))
        candidate_ys.append(max(margin, min(base_y - k * step, max_y)))

    for cy in candidate_ys:
        rect = (x1, cy, min(img_w - 1, x1 + pill_w), min(img_h - 1, cy + pill_h))
        if not any(_rects_overlap(rect, occ) for occ in all_occupied):
            return rect

    return (x1, base_y, min(img_w - 1, x1 + pill_w), min(img_h - 1, base_y + pill_h))


def _style_for_bbox(bbox_w: float, bbox_h: float) -> tuple[int, int, int, float]:
    """Chọn độ dày khung bao, độ dày xương, bán kính điểm khớp và cỡ chữ theo kích thước người."""
    min_dim = min(bbox_w, bbox_h)
    if min_dim < 70.0:
        return 1, 1, 2, 0.42
    if min_dim < 130.0:
        return 2, 2, 3, 0.48
    return 2, 2, 4, 0.54


def render_annotated_image(
    image_bgr: np.ndarray,
    report: PoseInspectionReport,
    vis_config: VisualizationConfig,
    reserved_rects: Sequence[tuple[int, int, int, int]] = (),
    diagnostic_raw: bool = False,
) -> np.ndarray:
    """Vẽ bounding box, skeleton và nhãn `Phat hien #N` trên bản sao khung hình.

    - Giữ nguyên ảnh đầu vào (chỉ thao tác trên `image_bgr.copy()`).
    - Không vẽ dữ liệu có cấu trúc không hợp lệ; mặc định bỏ qua `invalid_geometry` trừ khi
      bật chế độ chẩn đoán `diagnostic_raw=True`.
    - Nhãn sử dụng `Phat hien #N` để làm rõ đây là thứ tự phát hiện trong từng frame,
      KHÔNG phải Track ID xuyên suốt video (Tracking thuộc Phase 1.4).
    """
    canvas = image_bgr.copy()
    if not report.is_valid:
        return canvas

    img_h, img_w = canvas.shape[:2]
    kpt_thresh = vis_config.keypoint_confidence_threshold
    placed_label_rects: list[tuple[int, int, int, int]] = []

    for det in report.detections:
        is_invalid_geom = (not det.bbox_geometry_valid) or (
            det.quality_status == "invalid_geometry"
        )
        if is_invalid_geom and not diagnostic_raw:
            continue

        raw_x1, raw_y1, raw_x2, raw_y2 = det.bbox_xyxy
        x1 = max(0, min(int(round(raw_x1)), img_w - 1))
        y1 = max(0, min(int(round(raw_y1)), img_h - 1))
        x2 = max(0, min(int(round(raw_x2)), img_w - 1))
        y2 = max(0, min(int(round(raw_y2)), img_h - 1))
        if x2 <= x1 or y2 <= y1:
            continue

        box_thick, line_thick, kpt_radius, font_scale = _style_for_bbox(
            raw_x2 - raw_x1, raw_y2 - raw_y1
        )
        is_low_q = det.quality_status == "low_quality"
        if is_invalid_geom:
            box_color = (0, 60, 230)
            bone_color = (0, 80, 210)
            joint_color = (0, 50, 240)
        elif is_low_q:
            box_color = (0, 180, 255)
            bone_color = (0, 165, 230)
            joint_color = (0, 120, 255)
        else:
            box_color = (0, 210, 90)
            bone_color = (255, 190, 40)
            joint_color = (0, 80, 255)

        if vis_config.show_bbox:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, box_thick)

            label = f"Phat hien #{det.index + 1}"
            if det.object_confidence is not None:
                label += f" ({det.object_confidence:.2f})"
            if is_invalid_geom:
                label += " [Hinh hoc loi]"
            elif det.keypoints_conf is None:
                label += " [Chua co conf khop | Can xac minh]"
            elif is_low_q:
                label += " [Can xac minh]"
            if diagnostic_raw:
                kpt_info = (
                    f"{det.confident_keypoints_count}/17"
                    if det.confident_keypoints_count is not None
                    else f"xy:{det.in_bounds_keypoints_count}/17"
                )
                label += f" [{kpt_info}]"

            text_thick = 1
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thick
            )
            pad_x, pad_y = 5, 4
            pill_w = tw + 2 * pad_x
            pill_h = th + baseline + 2 * pad_y

            lx1, ly1, lx2, ly2 = _compute_safe_label_rect(
                anchor_x=x1,
                anchor_y=y1,
                pill_w=pill_w,
                pill_h=pill_h,
                img_w=img_w,
                img_h=img_h,
                placed_rects=placed_label_rects,
                reserved_top_rects=reserved_rects,
            )
            placed_label_rects.append((lx1, ly1, lx2, ly2))

            # Nền tối tương phản cao + viền màu theo hộp bao để dễ đọc ở khu vực đông người.
            cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), (18, 22, 26), -1)
            cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), box_color, 1)
            cv2.putText(
                canvas,
                label,
                (lx1 + pad_x, ly1 + pad_y + th),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                text_thick,
                cv2.LINE_AA,
            )

        if vis_config.show_skeleton and det.keypoints_xy is not None:
            pts = det.keypoints_xy
            confs = det.keypoints_conf
            num_pts = pts.shape[0]

            for i_start, i_end in COCO_SKELETON_EDGES:
                if _is_keypoint_drawable(
                    pts, confs, i_start, kpt_thresh, image_shape=canvas.shape
                ) and _is_keypoint_drawable(
                    pts, confs, i_end, kpt_thresh, image_shape=canvas.shape
                ):
                    p1 = _round_point_clamped(
                        float(pts[i_start, 0]), float(pts[i_start, 1]), img_w, img_h
                    )
                    p2 = _round_point_clamped(
                        float(pts[i_end, 0]), float(pts[i_end, 1]), img_w, img_h
                    )
                    cv2.line(canvas, p1, p2, bone_color, line_thick, cv2.LINE_AA)

            # Phân biệt rõ khi hiển thị điểm khớp chưa có confidence (vòng tròn rỗng) vs có conf.
            circle_thickness = 1 if confs is None else -1
            for k_idx in range(num_pts):
                if _is_keypoint_drawable(pts, confs, k_idx, kpt_thresh, image_shape=canvas.shape):
                    center = _round_point_clamped(
                        float(pts[k_idx, 0]), float(pts[k_idx, 1]), img_w, img_h
                    )
                    cv2.circle(
                        canvas, center, kpt_radius, joint_color, circle_thickness, cv2.LINE_AA
                    )

    return canvas
