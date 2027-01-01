"""Pipeline xử lý video MP4 bằng YOLOv8n-Pose trên CPU (Phase 1.3 — FallGuard AI).

Phạm vi Phase 1.3:
- Đọc video MP4 tuần tự từng khung hình qua `MP4VideoSource` (không nạp toàn bộ video vào RAM).
- Nạp mô hình `yolov8n-pose.pt` đúng một lần cho mỗi phiên xử lý video trên CPU.
- Mỗi khung hình chỉ suy luận đúng một lần qua `run_single_inference` và kiểm tra chặt cấu trúc
  dữ liệu (shape, NaN/Inf, khoảng confidence [0, 1], 17 keypoints COCO) qua `inspect_pose_result`.
- Vẽ overlay tùy chọn (bounding box, skeleton, person confidence, frame index, số người)
  KHÔNG gán nhãn hành vi NORMAL/FALL.
- Lưu video kết quả tùy chọn chỉ trong `results/tmp/` (không ghi đè nguồn) và luôn giải phóng
  `VideoCapture` + `VideoWriter` trong mọi nhánh kết thúc hoặc ngoại lệ.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from backend.core.pose_utils import (
    PROJECT_ROOT,
    PoseInspectionReport,
    PoseQualityStatus,
    SmokeTestConfig,
    VisualizationConfig,
    configure_process_environment,
    inspect_pose_result,
    load_pose_model,
    render_annotated_image,
    run_single_inference,
    validate_video_output_path,
)
from backend.core.video_source import (
    EmptyVideoError,
    MP4VideoSource,
    TimestampSource,
    VideoFrame,
    VideoMetadata,
    validate_mp4_source_path,
)

StoppedReason = Literal["eof", "max_frames", "user_quit", "keyboard_interrupt", "error"]

# FPS dự phòng khi cần ghi VideoWriter nhưng video nguồn không cung cấp FPS metadata hợp lệ.
FALLBACK_WRITER_FPS = 25.0


@dataclass(frozen=True)
class PersonPoseFrameData:
    """Dữ liệu tư thế trích xuất cho một người trong một khung hình video."""

    person_index: int
    object_confidence: float | None
    bbox_xyxy: tuple[float, float, float, float]
    keypoints_xy: np.ndarray | None
    keypoints_conf: np.ndarray | None
    keypoint_count: int
    valid_coordinate_keypoints_count: int
    confident_keypoints_count: int | None
    frame_index: int
    source_timestamp_sec: float | None
    timestamp_is_estimated: bool
    in_bounds_keypoints_count: int = 0
    out_of_bounds_keypoints_count: int = 0
    core_confident_keypoints_count: int | None = None
    bbox_geometry_valid: bool = True
    quality_status: PoseQualityStatus = "sufficient"


@dataclass(frozen=True)
class FramePoseRecord:
    """Bản ghi kết quả Pose Estimation cho 1 khung hình (không giữ lại ảnh gốc trong RAM)."""

    frame_index: int
    source_timestamp_sec: float | None
    timestamp_source: TimestampSource
    timestamp_is_estimated: bool
    inference_time_ms: float
    is_valid: bool
    person_count: int
    persons: list[PersonPoseFrameData] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class VideoPipelineReport:
    """Báo cáo tổng hợp sau khi chạy pipeline YOLOv8n-Pose trên một tệp video MP4."""

    video_path: Path
    metadata: VideoMetadata
    output_video_path: Path | None
    max_frames_limit: int | None
    stopped_reason: StoppedReason
    preview_requested: bool
    preview_executed: bool
    frames_read: int
    frames_inferred: int
    frames_valid_structure: int
    frames_with_persons: int
    frames_without_persons: int
    max_persons_in_frame: int
    total_person_detections: int
    qualified_person_detections: int
    low_quality_person_detections: int
    invalid_geometry_person_detections: int
    detections_with_expected_keypoints: int
    all_expected_keypoints_valid: bool
    total_valid_coord_keypoints: int
    total_confident_keypoints: int
    detections_with_keypoint_conf: int
    timestamps_from_container: int
    timestamps_estimated: int
    timestamps_unavailable: int
    total_inference_time_ms: float
    total_processing_time_sec: float
    errors: list[str] = field(default_factory=list)

    @property
    def mean_inference_time_ms(self) -> float | None:
        """Thời gian suy luận trung bình mỗi khung hình (ms) trong phiên chạy."""
        if self.frames_inferred == 0:
            return None
        return self.total_inference_time_ms / self.frames_inferred

    @property
    def mean_valid_coord_keypoints_per_detection(self) -> float | None:
        """Số keypoints có tọa độ hữu hạn trung bình trên mỗi lượt phát hiện người."""
        if self.total_person_detections == 0:
            return None
        return self.total_valid_coord_keypoints / self.total_person_detections

    @property
    def mean_confident_keypoints_per_detection(self) -> float | None:
        """Số keypoints đạt ngưỡng confidence trung bình (chỉ tính trên lượt có kpt conf)."""
        if self.detections_with_keypoint_conf == 0:
            return None
        return self.total_confident_keypoints / self.detections_with_keypoint_conf

    @property
    def is_successful(self) -> bool:
        """Đạt khi đọc/suy luận ít nhất 1 frame, không phát sinh lỗi nghiêm trọng."""
        return (
            self.frames_read > 0
            and self.frames_inferred == self.frames_read
            and self.frames_valid_structure == self.frames_inferred
            and self.stopped_reason != "error"
            and len(self.errors) == 0
        )


def render_video_frame_overlay(
    video_frame: VideoFrame,
    report: PoseInspectionReport,
    vis_config: VisualizationConfig,
    diagnostic_raw: bool = False,
) -> np.ndarray:
    """Vẽ bbox, skeleton, confidence, frame index và số lượt phát hiện (KHÔNG vẽ NORMAL/FALL)."""
    img_h, img_w = video_frame.image_bgr.shape[:2]

    if video_frame.source_timestamp_sec is None:
        ts_text = "t=N/A"
    elif video_frame.timestamp_is_estimated:
        ts_text = f"t~{video_frame.source_timestamp_sec:.2f}s (est)"
    else:
        ts_text = f"t={video_frame.source_timestamp_sec:.2f}s"

    hud_line = (
        f"Frame: {video_frame.frame_index} | {ts_text} | "
        f"Phat hien tho: {report.person_count} | "
        f"Pose du du lieu: {report.qualified_person_count} | "
        "Chua co Track ID"
    )
    if diagnostic_raw:
        hud_line += " | [DIAG]"
    font_scale = 0.50 if img_w >= 640 else 0.38
    (tw, th), baseline = cv2.getTextSize(hud_line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    hud_x2 = min(img_w - 4, 16 + tw + 12)
    hud_y2 = min(img_h - 4, 14 + th + baseline + 10)
    hud_rect = (6, 6, hud_x2, hud_y2)

    canvas = render_annotated_image(
        video_frame.image_bgr,
        report,
        vis_config,
        reserved_rects=(hud_rect,),
        diagnostic_raw=diagnostic_raw,
    )

    cv2.rectangle(canvas, (hud_rect[0], hud_rect[1]), (hud_rect[2], hud_rect[3]), (18, 22, 26), -1)
    cv2.rectangle(canvas, (hud_rect[0], hud_rect[1]), (hud_rect[2], hud_rect[3]), (90, 140, 180), 1)
    cv2.putText(
        canvas,
        hud_line,
        (14, 12 + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _build_frame_pose_record(
    video_frame: VideoFrame,
    report: PoseInspectionReport,
) -> FramePoseRecord:
    """Chuyển báo cáo Pose của 1 frame thành bản ghi có gắn frame_index và timestamp nguồn."""
    persons = [
        PersonPoseFrameData(
            person_index=det.index,
            object_confidence=det.object_confidence,
            bbox_xyxy=det.bbox_xyxy,
            keypoints_xy=det.keypoints_xy,
            keypoints_conf=det.keypoints_conf,
            keypoint_count=det.keypoint_count,
            valid_coordinate_keypoints_count=det.valid_coordinate_keypoints_count,
            confident_keypoints_count=det.confident_keypoints_count,
            frame_index=video_frame.frame_index,
            source_timestamp_sec=video_frame.source_timestamp_sec,
            timestamp_is_estimated=video_frame.timestamp_is_estimated,
            in_bounds_keypoints_count=det.in_bounds_keypoints_count,
            out_of_bounds_keypoints_count=det.out_of_bounds_keypoints_count,
            core_confident_keypoints_count=det.core_confident_keypoints_count,
            bbox_geometry_valid=det.bbox_geometry_valid,
            quality_status=det.quality_status,
        )
        for det in report.detections
    ]
    return FramePoseRecord(
        frame_index=video_frame.frame_index,
        source_timestamp_sec=video_frame.source_timestamp_sec,
        timestamp_source=video_frame.timestamp_source,
        timestamp_is_estimated=video_frame.timestamp_is_estimated,
        inference_time_ms=report.inference_time_ms,
        is_valid=report.is_valid,
        person_count=report.person_count,
        persons=persons,
        errors=list(report.errors),
    )


class VideoPosePipeline:
    """Điều phối luồng xử lý MP4 -> YOLOv8n-Pose (CPU) -> kiểm tra chất lượng -> overlay/lưu."""

    def __init__(
        self,
        config: SmokeTestConfig,
        project_root: Path = PROJECT_ROOT,
        model: Any | None = None,
    ) -> None:
        if config.model.device != "cpu":
            raise ValueError(
                f"Phase 1.3 chỉ cho phép suy luận trên CPU, nhận được: {config.model.device}"
            )
        self._config = config
        self._project_root = project_root
        self._model = model
        self._model_load_count = 0

    @property
    def model_load_count(self) -> int:
        """Số lần pipeline đã gọi `load_pose_model` (phục vụ kiểm thử nạp model đúng 1 lần)."""
        return self._model_load_count

    def _get_or_load_model(self) -> Any:
        """Đảm bảo mô hình chỉ được nạp một lần trong phiên xử lý."""
        if self._model is None:
            self._model = load_pose_model(self._config.model, project_root=self._project_root)
            self._model_load_count += 1
        return self._model

    def run(
        self,
        video_path: str | Path,
        max_frames: int | None = None,
        preview: bool = False,
        save_output: str | Path | None = None,
        on_frame: Callable[[FramePoseRecord], None] | None = None,
        diagnostic_raw: bool = False,
    ) -> VideoPipelineReport:
        """Chạy pipeline xử lý tuần tự video MP4 và luôn giải phóng tài nguyên khi kết thúc."""
        if max_frames is not None and max_frames <= 0:
            raise ValueError(f"max_frames phải > 0 nếu được chỉ định, nhận được: {max_frames}")

        configure_process_environment(project_root=self._project_root)
        resolved_video = validate_mp4_source_path(video_path, project_root=self._project_root)

        safe_output_path: Path | None = None
        if save_output is not None:
            safe_output_path = validate_video_output_path(
                raw_output_path=save_output,
                project_root=self._project_root,
                input_video_path=resolved_video,
            )

        active_model = self._get_or_load_model()

        writer: cv2.VideoWriter | None = None
        preview_active = False
        window_name = "FallGuard AI — Video Pose Preview (Nhan Q de thoat)"

        frames_read = 0
        frames_inferred = 0
        frames_valid_structure = 0
        frames_with_persons = 0
        frames_without_persons = 0
        max_persons_in_frame = 0
        total_person_detections = 0
        qualified_person_detections = 0
        low_quality_person_detections = 0
        invalid_geometry_person_detections = 0
        detections_with_expected_keypoints = 0
        total_valid_coord_keypoints = 0
        total_confident_keypoints = 0
        detections_with_keypoint_conf = 0
        timestamps_from_container = 0
        timestamps_estimated = 0
        timestamps_unavailable = 0
        total_inference_time_ms = 0.0
        errors: list[str] = []
        stopped_reason: StoppedReason = "eof"

        process_start = time.perf_counter()

        source = MP4VideoSource(resolved_video, project_root=self._project_root)
        metadata = source.open()

        try:
            for video_frame in source.iter_frames(max_frames=max_frames):
                frames_read += 1

                if video_frame.timestamp_source == "container_pos_msec":
                    timestamps_from_container += 1
                elif video_frame.timestamp_source == "estimated_from_fps":
                    timestamps_estimated += 1
                else:
                    timestamps_unavailable += 1

                try:
                    raw_result, inf_ms = run_single_inference(
                        model=active_model,
                        image_bgr=video_frame.image_bgr,
                        model_config=self._config.model,
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"Lỗi suy luận tại frame #{video_frame.frame_index}: {exc}")
                    stopped_reason = "error"
                    break

                frames_inferred += 1
                total_inference_time_ms += inf_ms

                report = inspect_pose_result(
                    result=raw_result,
                    image_shape=video_frame.image_bgr.shape,
                    inference_time_ms=inf_ms,
                    test_name=f"Video frame #{video_frame.frame_index}",
                    expected_keypoints=self._config.model.expected_keypoints,
                    keypoint_conf_threshold=self._config.visualization.keypoint_confidence_threshold,
                    quality_config=self._config.pose_quality,
                )

                if report.is_valid:
                    frames_valid_structure += 1
                else:
                    for err in report.errors:
                        errors.append(f"Frame #{video_frame.frame_index}: {err}")

                if report.person_count > 0:
                    frames_with_persons += 1
                    max_persons_in_frame = max(max_persons_in_frame, report.person_count)
                else:
                    frames_without_persons += 1

                total_person_detections += len(report.detections)
                qualified_person_detections += report.qualified_person_count
                low_quality_person_detections += report.low_quality_person_count
                invalid_geometry_person_detections += report.invalid_geometry_person_count
                for det in report.detections:
                    if det.keypoint_count == self._config.model.expected_keypoints:
                        detections_with_expected_keypoints += 1
                    total_valid_coord_keypoints += det.valid_coordinate_keypoints_count
                    if det.confident_keypoints_count is not None:
                        detections_with_keypoint_conf += 1
                        total_confident_keypoints += det.confident_keypoints_count

                if on_frame is not None:
                    on_frame(_build_frame_pose_record(video_frame, report))

                # Chỉ vẽ overlay khi bật preview hoặc yêu cầu lưu video chú thích.
                if preview or safe_output_path is not None:
                    annotated = render_video_frame_overlay(
                        video_frame=video_frame,
                        report=report,
                        vis_config=self._config.visualization,
                        diagnostic_raw=diagnostic_raw,
                    )

                    if safe_output_path is not None:
                        if writer is None:
                            safe_output_path.parent.mkdir(parents=True, exist_ok=True)
                            frame_h, frame_w = annotated.shape[:2]
                            out_fps = (
                                metadata.fps
                                if (metadata.fps_valid and metadata.fps is not None)
                                else FALLBACK_WRITER_FPS
                            )
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(
                                str(safe_output_path),
                                fourcc,
                                out_fps,
                                (frame_w, frame_h),
                            )
                            if not writer.isOpened():
                                writer.release()
                                writer = None
                                raise RuntimeError(
                                    f"Không thể mở OpenCV VideoWriter tại: {safe_output_path}"
                                )
                        writer.write(annotated)

                    if preview:
                        try:
                            cv2.imshow(window_name, annotated)
                            preview_active = True
                            key = cv2.waitKey(1) & 0xFF
                            if key in (ord("q"), ord("Q")):
                                stopped_reason = "user_quit"
                                break
                        except cv2.error as exc:
                            errors.append(
                                f"Không thể hiển thị cửa sổ preview GUI (headless): {exc}"
                            )
                            stopped_reason = "error"
                            break

            if (
                stopped_reason == "eof"
                and max_frames is not None
                and frames_read >= max_frames
                and not source.is_exhausted
            ):
                stopped_reason = "max_frames"

            if frames_read == 0 and stopped_reason != "error":
                raise EmptyVideoError(
                    f"Không đọc được khung hình hợp lệ nào từ tệp video MP4: {resolved_video}"
                )

        except KeyboardInterrupt:
            stopped_reason = "keyboard_interrupt"
        finally:
            source.close()
            if writer is not None:
                writer.release()
            if preview_active:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass

        total_processing_time_sec = time.perf_counter() - process_start
        all_expected_kpts_valid = (
            detections_with_expected_keypoints == total_person_detections
            and frames_valid_structure == frames_inferred
        )

        return VideoPipelineReport(
            video_path=resolved_video,
            metadata=metadata,
            output_video_path=safe_output_path if (safe_output_path and frames_read > 0) else None,
            max_frames_limit=max_frames,
            stopped_reason=stopped_reason,
            preview_requested=preview,
            preview_executed=preview_active,
            frames_read=frames_read,
            frames_inferred=frames_inferred,
            frames_valid_structure=frames_valid_structure,
            frames_with_persons=frames_with_persons,
            frames_without_persons=frames_without_persons,
            max_persons_in_frame=max_persons_in_frame,
            total_person_detections=total_person_detections,
            qualified_person_detections=qualified_person_detections,
            low_quality_person_detections=low_quality_person_detections,
            invalid_geometry_person_detections=invalid_geometry_person_detections,
            detections_with_expected_keypoints=detections_with_expected_keypoints,
            all_expected_keypoints_valid=all_expected_kpts_valid,
            total_valid_coord_keypoints=total_valid_coord_keypoints,
            total_confident_keypoints=total_confident_keypoints,
            detections_with_keypoint_conf=detections_with_keypoint_conf,
            timestamps_from_container=timestamps_from_container,
            timestamps_estimated=timestamps_estimated,
            timestamps_unavailable=timestamps_unavailable,
            total_inference_time_ms=total_inference_time_ms,
            total_processing_time_sec=total_processing_time_sec,
            errors=errors,
        )


def format_video_pipeline_report(report: VideoPipelineReport) -> str:
    """Định dạng báo cáo xử lý video MP4 chi tiết bằng tiếng Việt."""
    meta = report.metadata
    fps_text = f"{meta.fps:.3f} FPS" if (meta.fps_valid and meta.fps is not None) else "N/A"
    dur_text = (
        f"{meta.estimated_duration_sec:.2f} giây (ước tính từ metadata)"
        if meta.estimated_duration_sec is not None
        else "N/A"
    )
    mean_inf_text = (
        f"{report.mean_inference_time_ms:.2f} ms/frame"
        if report.mean_inference_time_ms is not None
        else "N/A"
    )
    mean_valid_kpt_text = (
        f"{report.mean_valid_coord_keypoints_per_detection:.2f}/17"
        if report.mean_valid_coord_keypoints_per_detection is not None
        else "N/A"
    )
    mean_conf_kpt_text = (
        f"{report.mean_confident_keypoints_per_detection:.2f}/17"
        if report.mean_confident_keypoints_per_detection is not None
        else "N/A"
    )

    meta_frames_text = str(meta.frame_count_meta) if meta.frame_count_meta is not None else "N/A"
    max_frames_text = (
        str(report.max_frames_limit)
        if report.max_frames_limit is not None
        else "Không giới hạn (toàn bộ video)"
    )
    size_mb = meta.file_size_bytes / (1024 * 1024)

    lines = [
        f"=== BÁO CÁO XỬ LÝ VIDEO MP4 (PHASE 1.3): {report.video_path.name} ===",
        f"- Phiên đọc video: {meta.camera_session_id}",
        f"- Kích thước tệp: {meta.file_size_bytes:,} byte ({size_mb:.2f} MB)",
        f"- Độ phân giải: {meta.width}x{meta.height} | FOURCC: {meta.fourcc or 'N/A'}",
        f"- FPS nguồn (metadata): {fps_text} | Thời lượng dự kiến: {dur_text}",
        f"- Số frame theo metadata: {meta_frames_text}",
        f"- Giới hạn --max-frames: {max_frames_text}",
        (
            f"- Số frame đọc thành công: {report.frames_read} | "
            f"Suy luận thành công: {report.frames_inferred} | "
            f"Cấu trúc hợp lệ: {report.frames_valid_structure}"
        ),
        (
            f"- Frame có người: {report.frames_with_persons} | "
            f"Frame không có người: {report.frames_without_persons}"
        ),
        f"- Số người tối đa trong 1 frame: {report.max_persons_in_frame}",
        (
            f"- Tổng số lượt phát hiện thô qua các frame: {report.total_person_detections} "
            f"(Pose đủ dữ liệu kỹ thuật: {report.qualified_person_detections} | "
            f"Pose chất lượng thấp/cần xác minh: {report.low_quality_person_detections} | "
            f"hình học lỗi: {report.invalid_geometry_person_detections}) "
            "(LƯU Ý: KHÔNG phải số người duy nhất và Pose đủ dữ liệu KHÔNG đồng nghĩa "
            "chắc chắn là người thật)"
        ),
        (
            f"- Cấu trúc 17 keypoints hợp lệ: {report.detections_with_expected_keypoints}/"
            f"{report.total_person_detections} lượt "
            f"(all_valid={report.all_expected_keypoints_valid})"
        ),
        (
            f"- Trung bình keypoints/lượt phát hiện: tọa độ hợp lệ={mean_valid_kpt_text} | "
            f"đạt ngưỡng confidence={mean_conf_kpt_text}"
        ),
        (
            f"- Nguồn timestamp frame: container={report.timestamps_from_container}, "
            f"ước tính FPS={report.timestamps_estimated}, "
            f"không khả dụng={report.timestamps_unavailable}"
        ),
        (
            f"- Thời gian suy luận CPU trung bình: {mean_inf_text} | "
            f"Tổng thời gian xử lý: {report.total_processing_time_sec:.2f} giây "
            "(KHÔNG phải benchmark FPS chính thức)"
        ),
        f"- Lý do kết thúc: {report.stopped_reason}",
        (
            f"- Video kết quả chú thích: {report.output_video_path}"
            if report.output_video_path is not None
            else "- Video kết quả chú thích: Không lưu (mặc định)"
        ),
        f"- Trạng thái phiên xử lý: {'PASS' if report.is_successful else 'FAIL'}",
    ]
    if report.errors:
        lines.append(f"- Lỗi phát sinh ({len(report.errors)}):")
        for err in report.errors[:10]:
            lines.append(f"  ! {err}")
    return "\n".join(lines)
