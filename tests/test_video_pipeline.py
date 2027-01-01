"""Bộ kiểm thử tự động cho Video Pose Pipeline và CLI `scripts/demo_video.py` (Phase 1.3).

Bao phủ toàn bộ Nhóm B (Kiểm thử YOLO Pose Pipeline), Nhóm C (Kiểm thử bảo mật) và
kiểm thử tích hợp trên video MP4 giả lập bằng OpenCV (tách biệt với hai video thực tế).
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from backend.core.pose_utils import (
    PROJECT_ROOT,
    PoseModelConfig,
    PoseQualityConfig,
    SmokeTestConfig,
    VisualizationConfig,
    _compute_safe_label_rect,
    _is_keypoint_drawable,
    _rects_overlap,
    configure_process_environment,
    inspect_pose_result,
    load_config,
    render_annotated_image,
    validate_approved_model_path,
    validate_video_output_path,
)
from backend.core.video_pipeline import VideoPosePipeline, render_video_frame_overlay
from backend.core.video_source import EmptyVideoError, MP4VideoSource, VideoFrame
from scripts.demo_video import main as demo_video_main
from scripts.demo_video import parse_args as demo_video_parse_args
from tests.test_video_source import FakeVideoCapture, create_synthetic_mp4


def _make_pose_result(
    person_count: int,
    kpt_conf_value: float = 0.85,
    visible_kpts: int = 17,
) -> SimpleNamespace:
    """Tạo đối tượng kết quả Ultralytics giả lập hợp lệ cho unit test pipeline."""
    if person_count == 0:
        return SimpleNamespace(boxes=None, keypoints=None)

    xyxy = np.array(
        [[10.0 + i * 30.0, 15.0, 40.0 + i * 30.0, 110.0] for i in range(person_count)],
        dtype=np.float32,
    )
    obj_conf = np.full((person_count,), 0.88, dtype=np.float32)
    kpt_xy = np.ones((person_count, 17, 2), dtype=np.float32) * 35.0
    kpt_conf = np.full((person_count, 17), 0.05, dtype=np.float32)
    kpt_conf[:, :visible_kpts] = kpt_conf_value
    return SimpleNamespace(
        boxes=SimpleNamespace(xyxy=xyxy, conf=obj_conf),
        keypoints=SimpleNamespace(xy=kpt_xy, conf=kpt_conf),
    )


class CountingFakeModel:
    """Mô hình giả lập đếm chính xác số lượt gọi `predict()` và kiểm tra tham số CPU."""

    def __init__(self, responses: list[Any], raise_on_call: int | None = None) -> None:
        self.task = "pose"
        self._responses = responses
        self._raise_on_call = raise_on_call
        self.call_count = 0
        self.last_kwargs: dict[str, Any] = {}

    def predict(self, **kwargs: Any) -> list[Any]:
        self.call_count += 1
        self.last_kwargs = kwargs
        if self._raise_on_call is not None and self.call_count == self._raise_on_call:
            raise RuntimeError("Lỗi suy luận giả lập")
        idx = min(self.call_count - 1, len(self._responses) - 1)
        return [self._responses[idx]]


def _make_test_config(tmp_path: Path) -> SmokeTestConfig:
    return SmokeTestConfig(
        model=PoseModelConfig(
            path=tmp_path / "models" / "yolov8n-pose.pt",
            device="cpu",
            imgsz=640,
            confidence=0.25,
            expected_keypoints=17,
        ),
        visualization=VisualizationConfig(
            show_bbox=True,
            show_skeleton=True,
            keypoint_confidence_threshold=0.25,
        ),
        save_outputs=False,
    )


# ==============================================================================
# NHÓM B — KIỂM THỬ YOLO POSE VIDEO PIPELINE
# ==============================================================================


class TestVideoPosePipeline:
    """Kiểm thử 0 người, 1 người, nhiều người, che khuất, lỗi conf, single-load và release."""

    def test_zero_one_multi_person_and_partial_visibility_frames(self, tmp_path: Path) -> None:
        """Nhóm B.1, B.2, B.3, B.4: 0 người, 1 người, nhiều người và che khuất 1 phần cơ thể."""
        mp4 = create_synthetic_mp4(tmp_path / "results" / "tmp" / "clip.mp4", frame_count=4)
        fake_model = CountingFakeModel(
            responses=[
                _make_pose_result(0),  # Frame 0: không có người
                _make_pose_result(1, visible_kpts=17),  # Frame 1: 1 người rõ toàn thân
                _make_pose_result(3, visible_kpts=12),  # Frame 2: 3 người trong khung hình
                _make_pose_result(1, visible_kpts=6),  # Frame 3: 1 người bị che khuất một phần
            ]
        )
        records = []
        pipeline = VideoPosePipeline(
            _make_test_config(tmp_path), project_root=tmp_path, model=fake_model
        )
        report = pipeline.run(mp4, on_frame=records.append)

        assert report.is_successful is True
        assert report.frames_read == 4
        assert report.frames_inferred == 4
        assert report.frames_valid_structure == 4
        assert report.frames_without_persons == 1
        assert report.frames_with_persons == 3
        assert report.max_persons_in_frame == 3
        assert report.total_person_detections == 5  # 0 + 1 + 3 + 1
        assert report.detections_with_expected_keypoints == 5
        assert report.all_expected_keypoints_valid is True

        # Kiểm tra khung hình bị che khuất (Frame 3): 17 tọa độ hợp lệ nhưng chỉ 6 khớp >= ngưỡng.
        partial_person = records[3].persons[0]
        assert partial_person.keypoint_count == 17
        assert partial_person.valid_coordinate_keypoints_count == 17
        assert partial_person.confident_keypoints_count == 6
        assert partial_person.frame_index == 3

    def test_invalid_keypoint_confidence_flagged_without_fake_data(self, tmp_path: Path) -> None:
        """Nhóm B.5: Keypoints confidence sai shape hoặc ngoài [0, 1] bị ghi nhận lỗi rõ ràng."""
        mp4 = create_synthetic_mp4(tmp_path / "results" / "tmp" / "bad_kpt.mp4", frame_count=2)
        bad_shape_res = SimpleNamespace(
            boxes=SimpleNamespace(
                xyxy=np.array([[10.0, 10.0, 50.0, 80.0]], dtype=np.float32),
                conf=np.array([0.9], dtype=np.float32),
            ),
            keypoints=SimpleNamespace(
                xy=np.ones((1, 17, 2), dtype=np.float32) * 20.0,
                conf=np.full((1, 10), 0.5, dtype=np.float32),
            ),
        )
        out_of_range_res = SimpleNamespace(
            boxes=SimpleNamespace(
                xyxy=np.array([[10.0, 10.0, 50.0, 80.0]], dtype=np.float32),
                conf=np.array([0.9], dtype=np.float32),
            ),
            keypoints=SimpleNamespace(
                xy=np.ones((1, 17, 2), dtype=np.float32) * 20.0,
                conf=np.full((1, 17), 1.4, dtype=np.float32),
            ),
        )
        fake_model = CountingFakeModel(responses=[bad_shape_res, out_of_range_res])
        pipeline = VideoPosePipeline(
            _make_test_config(tmp_path), project_root=tmp_path, model=fake_model
        )
        report = pipeline.run(mp4)

        assert report.is_successful is False
        assert report.frames_valid_structure == 0
        assert len(report.errors) >= 2

    def test_model_loaded_once_and_single_inference_per_frame(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nhóm B.6 & B.7: Model nạp đúng 1 lần và suy luận 1 lần/frame trên CPU."""
        mp4 = create_synthetic_mp4(tmp_path / "results" / "tmp" / "five.mp4", frame_count=5)
        fake_model = CountingFakeModel(responses=[_make_pose_result(1)])
        load_calls = 0

        def fake_loader(_cfg: PoseModelConfig, project_root: Path = PROJECT_ROOT) -> Any:
            nonlocal load_calls
            load_calls += 1
            return fake_model

        monkeypatch.setattr("backend.core.video_pipeline.load_pose_model", fake_loader)
        pipeline = VideoPosePipeline(_make_test_config(tmp_path), project_root=tmp_path)
        report = pipeline.run(mp4)

        assert report.is_successful is True
        assert load_calls == 1
        assert pipeline.model_load_count == 1
        assert fake_model.call_count == 5
        assert fake_model.last_kwargs["device"] == "cpu"
        assert fake_model.last_kwargs["save"] is False

    def test_inference_exception_handled_and_resources_released(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nhóm B.8 & B.9: Ngoại lệ inference dừng an toàn, giải phóng VideoCapture/Writer."""
        stub_mp4 = tmp_path / "results" / "tmp" / "err.mp4"
        stub_mp4.parent.mkdir(parents=True, exist_ok=True)
        stub_mp4.write_bytes(b"stub")
        out_mp4 = tmp_path / "results" / "tmp" / "err_annotated.mp4"

        frames = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(4)]
        fake_cap = FakeVideoCapture(
            opened=True,
            frames=frames,
            props={
                cv2.CAP_PROP_FRAME_WIDTH: 160,
                cv2.CAP_PROP_FRAME_HEIGHT: 120,
                cv2.CAP_PROP_FPS: 20.0,
                cv2.CAP_PROP_FRAME_COUNT: 4,
            },
            pos_msec_sequence=[0.0, 50.0, 100.0, 150.0],
        )

        class TrackingWriter:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                self.written = 0
                self.released = False

            def isOpened(self) -> bool:  # noqa: N802
                return True

            def write(self, _img: np.ndarray) -> None:
                self.written += 1

            def release(self) -> None:
                self.released = True

        writer_holder: list[TrackingWriter] = []

        def fake_writer_ctor(*args: Any, **kwargs: Any) -> TrackingWriter:
            w = TrackingWriter(*args, **kwargs)
            writer_holder.append(w)
            return w

        monkeypatch.setattr(cv2, "VideoCapture", lambda _arg: fake_cap)
        monkeypatch.setattr(cv2, "VideoWriter", fake_writer_ctor)

        fake_model = CountingFakeModel(responses=[_make_pose_result(1)], raise_on_call=2)
        pipeline = VideoPosePipeline(
            _make_test_config(tmp_path), project_root=tmp_path, model=fake_model
        )
        report = pipeline.run(stub_mp4, save_output=out_mp4)

        assert report.is_successful is False
        assert report.stopped_reason == "error"
        assert report.frames_inferred == 1
        assert any("Lỗi suy luận" in e for e in report.errors)
        assert fake_cap.released is True
        assert len(writer_holder) == 1 and writer_holder[0].released is True

    def test_save_annotated_video_writes_valid_mp4_without_behavior_labels(
        self, tmp_path: Path
    ) -> None:
        """Ghi video chú thích hợp lệ trong results/tmp/ và không ghi đè video nguồn."""
        in_mp4 = create_synthetic_mp4(tmp_path / "results" / "tmp" / "in.mp4", frame_count=4)
        out_mp4 = tmp_path / "results" / "tmp" / "in_annotated.mp4"
        fake_model = CountingFakeModel(responses=[_make_pose_result(1)])

        pipeline = VideoPosePipeline(
            _make_test_config(tmp_path), project_root=tmp_path, model=fake_model
        )
        report = pipeline.run(in_mp4, save_output=out_mp4)

        assert report.is_successful is True
        assert report.output_video_path == out_mp4.resolve()
        assert out_mp4.is_file() and out_mp4.stat().st_size > 0

        # Kiểm tra video đầu ra đọc lại được đủ 4 frame.
        with MP4VideoSource(out_mp4, project_root=tmp_path) as out_src:
            assert len(list(out_src.iter_frames())) == 4

        # Đảm bảo hàm vẽ overlay trả về khung hình cùng kích thước, không sửa ảnh gốc in-place.
        orig = np.zeros((120, 160, 3), dtype=np.uint8)
        vf = VideoFrame(0, orig, 0.0, "container_pos_msec", False)
        from backend.core.pose_utils import inspect_pose_result

        rep = inspect_pose_result(_make_pose_result(1), orig.shape, 10.0, "overlay")
        drawn = render_video_frame_overlay(vf, rep, VisualizationConfig())
        assert drawn.shape == orig.shape
        assert not np.array_equal(drawn, orig)

    def test_empty_video_raises_empty_video_error_and_releases(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Video mở được nhưng 0 frame đọc được -> EmptyVideoError và vẫn release."""
        stub = tmp_path / "results" / "tmp" / "empty_stream.mp4"
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_bytes(b"stub")
        fake_cap = FakeVideoCapture(opened=True, frames=[])
        monkeypatch.setattr(cv2, "VideoCapture", lambda _arg: fake_cap)

        pipeline = VideoPosePipeline(
            _make_test_config(tmp_path),
            project_root=tmp_path,
            model=CountingFakeModel(responses=[]),
        )
        with pytest.raises(EmptyVideoError):
            pipeline.run(stub)
        assert fake_cap.released is True

    def test_preview_quit_key_and_keyboard_interrupt_release_resources(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nhấn Q khi preview và Ctrl+C đều thoát an toàn và giải phóng tài nguyên."""
        mp4 = create_synthetic_mp4(tmp_path / "results" / "tmp" / "quit_clip.mp4", frame_count=4)
        destroyed: list[bool] = []
        monkeypatch.setattr(cv2, "imshow", lambda _w, _img: None)
        monkeypatch.setattr(cv2, "waitKey", lambda _ms: ord("q"))
        monkeypatch.setattr(cv2, "destroyAllWindows", lambda: destroyed.append(True))

        pipeline = VideoPosePipeline(
            _make_test_config(tmp_path),
            project_root=tmp_path,
            model=CountingFakeModel(responses=[_make_pose_result(1)]),
        )
        rep_q = pipeline.run(mp4, preview=True)
        assert rep_q.stopped_reason == "user_quit"
        assert rep_q.frames_read == 1
        assert rep_q.preview_executed is True
        assert destroyed == [True]

        class InterruptModel:
            task = "pose"

            def predict(self, **_kwargs: Any) -> list[Any]:
                raise KeyboardInterrupt

        rep_int = VideoPosePipeline(
            _make_test_config(tmp_path),
            project_root=tmp_path,
            model=InterruptModel(),
        ).run(mp4)
        assert rep_int.stopped_reason == "keyboard_interrupt"


# ==============================================================================
# NHÓM C — KIỂM THỬ BẢO MẬT, CLI VÀ QUYỀN RIÊNG TƯ
# ==============================================================================


class TestVideoPipelineSecurityAndCLI:
    """Kiểm tra bảo vệ đường dẫn output, symlink/junction, `.gitignore`, cache và CPU-first."""

    def test_video_output_path_security_guards(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nhóm C.3, C.4, C.5: Chặn ghi ngoài results/tmp/, ghi đè nguồn, traversal & symlink."""
        src = tmp_path / "results" / "tmp" / "video_test_1.mp4"
        valid = validate_video_output_path(
            "results/tmp/video_test_1_annotated.mp4",
            project_root=tmp_path,
            input_video_path=src,
        )
        assert valid == (tmp_path / "results" / "tmp" / "video_test_1_annotated.mp4").resolve()

        # Cấm ghi ngoài results/tmp/
        with pytest.raises(ValueError, match="chỉ cho phép ghi tệp bên trong"):
            validate_video_output_path("results/other/out.mp4", project_root=tmp_path)

        # Cấm path traversal
        with pytest.raises(ValueError, match="chỉ cho phép ghi tệp bên trong"):
            validate_video_output_path("results/tmp/../../escape.mp4", project_root=tmp_path)

        # Cấm ghi đè video gốc
        with pytest.raises(ValueError, match="ghi đè trực tiếp"):
            validate_video_output_path(
                "results/tmp/video_test_1.mp4",
                project_root=tmp_path,
                input_video_path=src,
            )

        # Cấm phần mở rộng khác .mp4
        with pytest.raises(ValueError, match="không được hỗ trợ"):
            validate_video_output_path("results/tmp/out.avi", project_root=tmp_path)

        # Cấm symlink/junction thoát khỏi thư mục cho phép (giả lập an toàn không cần Admin).
        escaped_link = tmp_path / "results" / "tmp" / "link_out.mp4"
        outside_target = tmp_path.parent / "outside.mp4"
        orig_is_symlink = Path.is_symlink
        orig_resolve = Path.resolve

        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self == escaped_link else orig_is_symlink(self),
        )
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: (
                outside_target if self == escaped_link else orig_resolve(self, strict=strict)
            ),
        )
        with pytest.raises(ValueError, match="symlink/junction"):
            validate_video_output_path(escaped_link, project_root=tmp_path)

    def test_gitignore_and_cache_and_cpu_first_enforced(self, tmp_path: Path) -> None:
        """Nhóm C.2, C.6, C.7, C.8: `.gitignore` bảo vệ mp4/pt/tmp, cache cục bộ và CPU-first."""
        gitignore_text = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
        for required_rule in ("*.mp4", "results/tmp/", "*.pt", ".venv/", ".cache/", ".env"):
            assert required_rule in gitignore_text

        env: dict[str, str] = {}
        applied = configure_process_environment(project_root=tmp_path, env=env)
        assert applied["YOLO_AUTOINSTALL"] == "False"
        assert Path(applied["YOLO_CONFIG_DIR"]).is_relative_to((tmp_path / ".cache").resolve())
        assert Path(applied["TORCH_HOME"]).is_relative_to((tmp_path / ".cache").resolve())

        with pytest.raises(ValueError, match="CPU"):
            load_config(
                "configs/default.yaml",
                project_root=PROJECT_ROOT,
                cli_overrides={"device": "cuda"},
                process_env={},
            )

    def test_cli_defaults_and_error_exit_code(self, tmp_path: Path) -> None:
        """CLI mặc định không preview, không lưu output và trả mã thoát 1 khi video lỗi."""
        args = demo_video_parse_args(["--video", "results/tmp/video_test_1.mp4"])
        assert args.preview is False
        assert args.save_output is None
        assert args.max_frames is None

        rc = demo_video_main(["--video", "0"], project_root=tmp_path)
        assert rc == 1

        rc_bad_max = demo_video_main(
            ["--video", "results/tmp/video_test_1.mp4", "--max-frames", "0"],
            project_root=tmp_path,
        )
        assert rc_bad_max == 1


# ==============================================================================
# PHASE 1.3A — KIỂM THỬ BẢO MẬT SYMLINK/JUNCTION, CHỐNG GHI ĐÈ, CHẤT LƯỢNG & OVERLAY
# ==============================================================================


class TestPhase13ASecurityQualityAndOverlay:
    """Bổ sung kiểm thử hồi quy Phase 1.3A cho toàn bộ các vấn đề đã xác minh."""

    def test_symlink_at_allowed_output_dir_and_parent_dir_blocked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Chặn khi chính `results/tmp/` hoặc thư mục cha `results/` là symlink ra ngoài."""
        results_dir = tmp_path / "results"
        tmp_dir = results_dir / "tmp"
        outside_dir = tmp_path.parent / "outside_escape_dir"
        orig_is_symlink = Path.is_symlink
        orig_resolve = Path.resolve

        # Trường hợp 1: Chính `results/tmp/` là symlink trỏ ra ngoài workspace (Vấn đề 4).
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self == tmp_dir else orig_is_symlink(self),
        )
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: (
                outside_dir if self == tmp_dir else orig_resolve(self, strict=strict)
            ),
        )
        with pytest.raises(ValueError, match="symlink/junction"):
            validate_video_output_path("results/tmp/out.mp4", project_root=tmp_path)

        # Trường hợp 2: Thư mục cha `results/` là symlink trỏ ra ngoài workspace.
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self == results_dir else orig_is_symlink(self),
        )
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: (
                outside_dir if self == results_dir else orig_resolve(self, strict=strict)
            ),
        )
        with pytest.raises(ValueError, match="symlink/junction"):
            validate_video_output_path("results/tmp/out.mp4", project_root=tmp_path)

    def test_windows_junction_escape_and_model_cache_symlink_blocked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Chặn Windows junction ở thư mục đầu ra và chặn symlink trên `models/` / `.cache/`."""
        tmp_dir = tmp_path / "results" / "tmp"
        orig_isjunction = getattr(os.path, "isjunction", None)

        monkeypatch.setattr(
            os.path,
            "isjunction",
            lambda p: (
                True if Path(p) == tmp_dir else (orig_isjunction(p) if orig_isjunction else False)
            ),
            raising=False,
        )
        with pytest.raises(ValueError, match="symlink/junction"):
            validate_video_output_path("results/tmp/out.mp4", project_root=tmp_path)

        # Kiểm tra cùng cơ chế chặn symlink trên `models/` và `.cache/`.
        monkeypatch.setattr(os.path, "isjunction", lambda _p: False, raising=False)
        models_dir = tmp_path / "models"
        cache_dir = tmp_path / ".cache"
        orig_is_symlink = Path.is_symlink

        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self == models_dir else orig_is_symlink(self),
        )
        with pytest.raises(ValueError, match="symlink/junction"):
            validate_approved_model_path(models_dir / "yolov8n-pose.pt", project_root=tmp_path)

        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self == cache_dir else orig_is_symlink(self),
        )
        with pytest.raises(ValueError, match="symlink/junction"):
            configure_process_environment(project_root=tmp_path, env={})

    def test_prevent_overwriting_other_source_video_and_existing_output(
        self, tmp_path: Path
    ) -> None:
        """Chặn ghi đè video đầu vào, video nguồn khác (Vấn đề 5) và tệp output đã tồn tại."""
        vid1 = create_synthetic_mp4(
            tmp_path / "results" / "tmp" / "video_test_1.mp4", frame_count=2
        )
        create_synthetic_mp4(tmp_path / "results" / "tmp" / "video_test_2.mp4", frame_count=2)
        old_out = create_synthetic_mp4(
            tmp_path / "results" / "tmp" / "video_test_1_annotated.mp4", frame_count=2
        )

        # Ghi đè chính video đầu vào
        with pytest.raises(ValueError, match="ghi đè trực tiếp"):
            validate_video_output_path(
                "results/tmp/video_test_1.mp4",
                project_root=tmp_path,
                input_video_path=vid1,
            )

        # Đang chạy video_test_1.mp4 nhưng chỉ định lưu đè sang video_test_2.mp4 -> CHẶN!
        with pytest.raises(FileExistsError, match="đã tồn tại"):
            validate_video_output_path(
                "results/tmp/video_test_2.mp4",
                project_root=tmp_path,
                input_video_path=vid1,
            )

        # Ghi đè tệp output baseline đã tồn tại -> CHẶN mặc định!
        with pytest.raises(FileExistsError, match="đã tồn tại"):
            validate_video_output_path(
                old_out,
                project_root=tmp_path,
                input_video_path=vid1,
            )

        # Tên output mới chưa tồn tại -> HỢP LỆ
        fresh = validate_video_output_path(
            "results/tmp/video_test_1_phase_1_3a.mp4",
            project_root=tmp_path,
            input_video_path=vid1,
        )
        assert fresh == (tmp_path / "results" / "tmp" / "video_test_1_phase_1_3a.mp4").resolve()

    def test_out_of_bounds_keypoints_and_invalid_bbox_geometry_and_invalid_conf(self) -> None:
        """Phát hiện keypoint ngoài ảnh, hình học bbox không hợp lệ và cấu hình conf sai."""
        # 1. Keypoints vượt phạm vi ảnh (640x480)
        xyxy = np.array([[50.0, 50.0, 150.0, 250.0]], dtype=np.float32)
        kpt_xy = np.ones((1, 17, 2), dtype=np.float32) * 100.0
        kpt_xy[0, 0] = [-20.0, 100.0]  # x < 0
        kpt_xy[0, 1] = [900.0, 100.0]  # x > width
        kpt_xy[0, 2] = [100.0, 600.0]  # y > height
        kpt_conf = np.full((1, 17), 0.90, dtype=np.float32)
        res = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=xyxy, conf=np.array([0.85], dtype=np.float32)),
            keypoints=SimpleNamespace(xy=kpt_xy, conf=kpt_conf),
        )
        rep = inspect_pose_result(res, (480, 640, 3), 15.0, "OOB", keypoint_conf_threshold=0.40)
        assert rep.is_valid is True
        assert rep.detections[0].out_of_bounds_keypoints_count == 3
        assert rep.detections[0].in_bounds_keypoints_count == 14
        assert rep.detections[0].confident_keypoints_count == 14

        # 2. Bounding box hình học không hợp lệ (chiều rộng <= 0 và quá nhỏ)
        bad_geom_xyxy = np.array(
            [[100.0, 50.0, 90.0, 200.0], [10.0, 10.0, 15.0, 15.0]], dtype=np.float32
        )
        bad_res = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=bad_geom_xyxy, conf=np.array([0.8, 0.8], dtype=np.float32)),
            keypoints=SimpleNamespace(
                xy=np.ones((2, 17, 2), dtype=np.float32) * 100.0,
                conf=np.full((2, 17), 0.8, dtype=np.float32),
            ),
        )
        bad_rep = inspect_pose_result(bad_res, (480, 640, 3), 10.0, "BadGeom")
        assert bad_rep.invalid_geometry_person_count == 2
        assert bad_rep.qualified_person_count == 0
        # Render không vẽ các bbox hình học không hợp lệ
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        rendered = render_annotated_image(blank, bad_rep, VisualizationConfig())
        assert np.array_equal(rendered, blank)

        # 3. Ngưỡng keypoint_confidence_threshold ngoài [0, 1] bị từ chối
        with pytest.raises(ValueError, match="keypoint_confidence_threshold"):
            load_config(
                "configs/default.yaml",
                project_root=PROJECT_ROOT,
                cli_overrides={"keypoint_confidence_threshold": 1.5},
                process_env={},
            )

    def test_partial_occlusion_and_horizontal_lying_person_never_rejected(self) -> None:
        """Giữ nguyên người nằm ngang (width > height) và đánh dấu rõ người che khuất nặng."""
        # Người nằm ngang (bbox 240x60 — mô phỏng người nằm trên sàn, KHÔNG loại vì aspect ratio)
        lying_xyxy = np.array([[100.0, 340.0, 340.0, 400.0]], dtype=np.float32)
        lying_kpts = np.ones((1, 17, 2), dtype=np.float32) * 200.0
        lying_kpts[0, :, 1] = 370.0
        lying_conf = np.full((1, 17), 0.10, dtype=np.float32)
        lying_conf[0, [0, 5, 6, 11, 12, 13]] = 0.82  # 6 khớp tin cậy gồm các khớp cốt lõi

        lying_res = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=lying_xyxy, conf=np.array([0.78], dtype=np.float32)),
            keypoints=SimpleNamespace(xy=lying_kpts, conf=lying_conf),
        )
        rep_lying = inspect_pose_result(
            lying_res,
            (480, 640, 3),
            12.0,
            "HorizontalPerson",
            keypoint_conf_threshold=0.40,
            quality_config=PoseQualityConfig(),
        )
        assert rep_lying.is_valid is True
        assert rep_lying.qualified_person_count == 1
        assert rep_lying.detections[0].bbox_geometry_valid is True
        assert rep_lying.detections[0].quality_status == "sufficient"

        # Người che khuất nặng (chỉ 2 khớp đạt ngưỡng) -> giữ trong raw, đánh dấu low_quality
        occ_conf = np.full((1, 17), 0.10, dtype=np.float32)
        occ_conf[0, [5, 6]] = 0.70
        occ_res = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=lying_xyxy, conf=np.array([0.55], dtype=np.float32)),
            keypoints=SimpleNamespace(xy=lying_kpts, conf=occ_conf),
        )
        rep_occ = inspect_pose_result(
            occ_res, (480, 640, 3), 12.0, "OccludedPerson", keypoint_conf_threshold=0.40
        )
        assert rep_occ.person_count == 1
        assert rep_occ.low_quality_person_count == 1
        assert rep_occ.detections[0].quality_status == "low_quality"

    def test_edge_label_clamped_anti_overlap_and_input_image_unmodified(
        self, tmp_path: Path
    ) -> None:
        """Nhãn sát mép không bị cắt, 2 nhãn gần nhau không chồng chéo và ảnh gốc không đổi."""
        placed: list[tuple[int, int, int, int]] = []
        r1 = _compute_safe_label_rect(
            anchor_x=1240,
            anchor_y=5,
            pill_w=170,
            pill_h=24,
            img_w=1280,
            img_h=720,
            placed_rects=placed,
        )
        assert 0 <= r1[0] < r1[2] < 1280
        assert 0 <= r1[1] < r1[3] < 720
        placed.append(r1)

        # Nhãn thứ 2 đặt cùng vị trí sát mép phải -> tự dịch tránh chồng chéo với nhãn 1
        r2 = _compute_safe_label_rect(
            anchor_x=1240,
            anchor_y=5,
            pill_w=170,
            pill_h=24,
            img_w=1280,
            img_h=720,
            placed_rects=placed,
        )
        assert 0 <= r2[0] < r2[2] < 1280
        assert 0 <= r2[1] < r2[3] < 720
        assert not _rects_overlap(r1, r2)

        # Render không sửa đổi ảnh đầu vào in-place và không tăng số lần inference
        orig = np.full((240, 320, 3), 50, dtype=np.uint8)
        backup = orig.copy()
        res = _make_pose_result(2, kpt_conf_value=0.85, visible_kpts=12)
        rep = inspect_pose_result(res, orig.shape, 8.0, "EdgeOverlay", keypoint_conf_threshold=0.40)
        vf = VideoFrame(0, orig, 0.0, "container_pos_msec", False)
        drawn = render_video_frame_overlay(vf, rep, VisualizationConfig())
        assert np.array_equal(orig, backup)
        assert not np.array_equal(drawn, orig)

        # Khẳng định không tăng số lần inference trên cùng frame khi bật quality + overlay
        mp4 = create_synthetic_mp4(tmp_path / "results" / "tmp" / "once.mp4", frame_count=4)
        out_mp4 = tmp_path / "results" / "tmp" / "once_out.mp4"
        spy = CountingFakeModel(responses=[_make_pose_result(2, kpt_conf_value=0.85)])
        pipeline = VideoPosePipeline(_make_test_config(tmp_path), project_root=tmp_path, model=spy)
        run_rep = pipeline.run(mp4, save_output=out_mp4)
        assert run_rep.is_successful is True
        assert spy.call_count == 4


# ==============================================================================
# PHASE 1.3A.1 — KIỂM THỬ BẢO MẬT CACHE CON/MODEL ALIAS, BIÊN TỌA ĐỘ & CẤU HÌNH
# ==============================================================================


class TestPhase13A1HardeningAndQuality:
    """Bao phủ toàn bộ yêu cầu kiểm thử bổ sung của Phase 1.3A.1 (Task 03, 04, 06, 08)."""

    def test_cache_subdirectories_symlink_junction_and_override_blocked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Chặn khi `.cache/ultralytics`, `.cache/torch` hoặc override chứa symlink/junction."""
        ultra_cache = tmp_path / ".cache" / "ultralytics"
        torch_cache = tmp_path / ".cache" / "torch"
        override_link = tmp_path / ".cache" / "custom_link"
        orig_is_symlink = Path.is_symlink

        # 1. `.cache/` bình thường nhưng `.cache/ultralytics/` là symlink -> CHẶN (kể cả fallback!)
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self == ultra_cache else orig_is_symlink(self),
        )
        with pytest.raises(ValueError, match="symlink/junction"):
            configure_process_environment(project_root=tmp_path, env={})
        with pytest.raises(ValueError, match="symlink/junction"):
            configure_process_environment(
                project_root=tmp_path,
                env={"YOLO_CONFIG_DIR": str(tmp_path.parent / "host_cache")},
            )

        # 2. `.cache/torch/` là Windows junction -> CHẶN!
        monkeypatch.setattr(Path, "is_symlink", orig_is_symlink)
        monkeypatch.setattr(
            os.path,
            "isjunction",
            lambda p: True if Path(p) == torch_cache else False,
            raising=False,
        )
        with pytest.raises(ValueError, match="symlink/junction"):
            configure_process_environment(project_root=tmp_path, env={})

        # 3. Biến môi trường override trỏ tới symlink -> CHẶN!
        monkeypatch.setattr(os.path, "isjunction", lambda _p: False, raising=False)
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self == override_link else orig_is_symlink(self),
        )
        with pytest.raises(ValueError, match="symlink/junction"):
            configure_process_environment(
                project_root=tmp_path,
                env={"YOLO_CONFIG_DIR": str(override_link)},
            )

    def test_model_alias_and_unresolved_load_config_path_blocked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Giữ nguyên đường dẫn model chưa resolve trong load_config và chặn alias symlink."""
        cfg_dir = tmp_path / "configs"
        cfg_dir.mkdir()
        (cfg_dir / "default.yaml").write_text(
            "model:\n  path: models/alias_pose.pt\n  device: cpu\n",
            encoding="utf-8",
        )
        alias_path = tmp_path.resolve() / "models" / "alias_pose.pt"
        real_approved = tmp_path.resolve() / "models" / "yolov8n-pose.pt"
        orig_is_symlink = Path.is_symlink
        orig_resolve = Path.resolve

        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self == alias_path else orig_is_symlink(self),
        )
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: (
                real_approved if self == alias_path else orig_resolve(self, strict=strict)
            ),
        )

        # load_config KHÔNG được làm mất đường dẫn gốc `alias_pose.pt` trước khi kiểm tra!
        cfg = load_config("configs/default.yaml", project_root=tmp_path, process_env={})
        assert cfg.model.path == alias_path
        with pytest.raises(ValueError, match="symlink/junction"):
            validate_approved_model_path(cfg.model.path, project_root=tmp_path)

        # Nếu chính `models/yolov8n-pose.pt` là symlink ra ngoài -> cũng bị chặn!
        outside_pt = tmp_path.parent / "evil_pose.pt"
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self == real_approved else orig_is_symlink(self),
        )
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: (
                outside_pt if self == real_approved else orig_resolve(self, strict=strict)
            ),
        )
        with pytest.raises(ValueError, match="symlink/junction"):
            validate_approved_model_path(real_approved, project_root=tmp_path)

    def test_unified_keypoint_bounds_exact_edge_and_rounding(self) -> None:
        """Đồng nhất biên [0, W) x [0, H) giữa đếm keypoints và hàm vẽ (không lệch mép ảnh)."""
        img_shape = (480, 640, 3)
        kpt_xy = np.full((1, 17, 2), 100.0, dtype=np.float32)
        kpt_xy[0, 0] = [0.0, 10.0]  # Mép trái hợp lệ (0 <= x < 640)
        kpt_xy[0, 1] = [639.7, 479.7]  # Sát mép phải/dưới hợp lệ (< W, < H), làm tròn an toàn
        kpt_xy[0, 2] = [640.0, 100.0]  # Bằng W -> NGOÀI phạm vi
        kpt_xy[0, 3] = [100.0, 480.0]  # Bằng H -> NGOÀI phạm vi
        kpt_xy[0, 4] = [-0.5, 50.0]  # Âm -> NGOÀI phạm vi
        kpt_xy[0, 5] = [0.0, 0.0]  # Quy ước khuyết (0, 0) -> không tính trong/ngoài

        kpt_conf = np.full((1, 17), 0.90, dtype=np.float32)
        res = SimpleNamespace(
            boxes=SimpleNamespace(
                xyxy=np.array([[10.0, 10.0, 200.0, 300.0]], dtype=np.float32),
                conf=np.array([0.85], dtype=np.float32),
            ),
            keypoints=SimpleNamespace(xy=kpt_xy, conf=kpt_conf),
        )
        rep = inspect_pose_result(
            res, img_shape, 10.0, "UnifiedBounds", keypoint_conf_threshold=0.4
        )
        det = rep.detections[0]
        assert det.valid_coordinate_keypoints_count == 16  # Trừ duy nhất (0, 0)
        assert det.in_bounds_keypoints_count == 13  # 16 - 3 điểm ngoài biên (2, 3, 4)
        assert det.out_of_bounds_keypoints_count == 3
        assert det.confident_keypoints_count == 13

        # Khẳng định 100% đồng nhất với `_is_keypoint_drawable`!
        drawable_count = sum(
            1
            for i in range(17)
            if _is_keypoint_drawable(kpt_xy[0], kpt_conf[0], i, 0.4, image_shape=img_shape)
        )
        assert drawable_count == det.in_bounds_keypoints_count == 13
        assert _is_keypoint_drawable(kpt_xy[0], kpt_conf[0], 0, 0.4, image_shape=img_shape) is True
        assert _is_keypoint_drawable(kpt_xy[0], kpt_conf[0], 1, 0.4, image_shape=img_shape) is True
        assert _is_keypoint_drawable(kpt_xy[0], kpt_conf[0], 2, 0.4, image_shape=img_shape) is False
        assert _is_keypoint_drawable(kpt_xy[0], kpt_conf[0], 3, 0.4, image_shape=img_shape) is False
        assert _is_keypoint_drawable(kpt_xy[0], kpt_conf[0], 4, 0.4, image_shape=img_shape) is False
        assert _is_keypoint_drawable(kpt_xy[0], kpt_conf[0], 5, 0.4, image_shape=img_shape) is False

        # Vẽ điểm sát mép (639.7, 479.7) không gây lỗi ngoài biên và không sửa ảnh gốc
        blank = np.zeros(img_shape, dtype=np.uint8)
        backup = blank.copy()
        drawn = render_annotated_image(blank, rep, VisualizationConfig())
        assert np.array_equal(blank, backup)
        assert not np.array_equal(drawn, blank)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"min_bbox_width_px": float("nan")},
            {"min_bbox_height_px": float("inf")},
            {"min_bbox_area_px": -10.0},
            {"min_confident_keypoints": 18},
            {"min_confident_keypoints": -1},
            {"min_core_keypoints": 8},
            {"min_confident_keypoints": 2, "min_core_keypoints": 3},
            {"min_confident_keypoints": True},
            {"min_bbox_width_px": "12"},
        ],
    )
    def test_pose_quality_config_rejects_nan_inf_bounds_and_wrong_types(
        self, kwargs: dict[str, Any]
    ) -> None:
        """Kiểm tra từ chối NaN/Inf, số khớp vượt biên và sai kiểu dữ liệu trong PoseQuality."""
        with pytest.raises(ValueError):
            PoseQualityConfig(**kwargs)

    def test_load_config_rejects_incompatible_expected_keypoints_and_nan_conf(
        self, tmp_path: Path
    ) -> None:
        """Từ chối expected_keypoints != 17 hoặc confidence NaN/Inf trong YAML/CLI."""
        cfg_dir = tmp_path / "configs"
        cfg_dir.mkdir()
        (cfg_dir / "bad_kpt.yaml").write_text(
            "model:\n  path: models/yolov8n-pose.pt\n  device: cpu\n  expected_keypoints: 15\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="COCO Pose"):
            load_config("configs/bad_kpt.yaml", project_root=tmp_path, process_env={})

        with pytest.raises(ValueError, match="hữu hạn"):
            load_config(
                "configs/default.yaml",
                project_root=PROJECT_ROOT,
                cli_overrides={"confidence": float("nan")},
                process_env={},
            )

    def test_stationary_person_preserved_and_diagnostic_raw_mode(self, tmp_path: Path) -> None:
        """Người đứng/nằm bất động qua nhiều frame KHÔNG bị loại; diagnostic_raw vẽ an toàn."""
        mp4 = create_synthetic_mp4(tmp_path / "results" / "tmp" / "static.mp4", frame_count=3)
        # Người nằm bất động hoàn toàn giống nhau cả 3 frame (bbox ngang 220x65)
        static_res = SimpleNamespace(
            boxes=SimpleNamespace(
                xyxy=np.array([[20.0, 50.0, 240.0, 115.0]], dtype=np.float32),
                conf=np.array([0.82], dtype=np.float32),
            ),
            keypoints=SimpleNamespace(
                xy=np.full((1, 17, 2), 80.0, dtype=np.float32),
                conf=np.full((1, 17), 0.78, dtype=np.float32),
            ),
        )
        spy = CountingFakeModel(responses=[static_res])
        out_mp4 = tmp_path / "results" / "tmp" / "static_diag.mp4"
        report = VideoPosePipeline(
            _make_test_config(tmp_path), project_root=tmp_path, model=spy
        ).run(mp4, save_output=out_mp4, diagnostic_raw=True)

        assert report.is_successful is True
        assert report.frames_with_persons == 3
        assert report.qualified_person_detections == 3
        assert spy.call_count == 3
        assert out_mp4.is_file() and out_mp4.stat().st_size > 0

    def test_demo_video_cli_default_768_and_override_640(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Phase 1.3B.1: CLI dùng mặc định 768 từ YAML và hỗ trợ ghi đè --imgsz 640."""
        args_640 = demo_video_parse_args(["--video", "results/tmp/v.mp4", "--imgsz", "640"])
        assert args_640.imgsz == 640

        mp4 = create_synthetic_mp4(tmp_path / "results" / "tmp" / "v_cli.mp4", frame_count=2)
        cfg_dir = tmp_path / "configs"
        cfg_dir.mkdir()
        (cfg_dir / "default.yaml").write_text(
            "model:\n  path: models/yolov8n-pose.pt\n  device: cpu\n  imgsz: 768\n",
            encoding="utf-8",
        )
        spy = CountingFakeModel(responses=[_make_pose_result(0)])
        monkeypatch.setattr("backend.core.video_pipeline.load_pose_model", lambda *_a, **_kw: spy)

        # Không truyền --imgsz -> dùng mặc định 768
        rc_default = demo_video_main(["--video", str(mp4)], project_root=tmp_path)
        assert rc_default == 0
        assert spy.last_kwargs["imgsz"] == 768

        # Truyền --imgsz 640 -> ghi đè đúng về 640
        rc_640 = demo_video_main(["--video", str(mp4), "--imgsz", "640"], project_root=tmp_path)
        assert rc_640 == 0
        assert spy.last_kwargs["imgsz"] == 640


# ==============================================================================
# KIỂM THỬ TÍCH HỢP MODEL THẬT TRÊN VIDEO MP4 GIẢ LẬP (PHÂN BIỆT VỚI VIDEO THẬT)
# ==============================================================================


@pytest.mark.integration
class TestVideoPipelineSyntheticIntegration:
    """Chạy `yolov8n-pose.pt` thật trên CPU với video MP4 giả lập nhỏ."""

    def test_real_model_on_synthetic_mp4_zero_persons(self, tmp_path: Path) -> None:
        """Xác minh chuỗi MP4VideoSource -> YOLOv8n-Pose CPU trên clip MP4 giả lập."""
        cfg = load_config("configs/default.yaml", project_root=PROJECT_ROOT, process_env={})
        if not cfg.model.path.is_file():
            pytest.skip(f"Chưa có tệp model cục bộ tại {cfg.model.path}")

        syn_in = create_synthetic_mp4(tmp_path / "results" / "tmp" / "syn.mp4", frame_count=3)
        syn_out = tmp_path / "results" / "tmp" / "syn_annotated.mp4"

        # Copy cấu hình với đường dẫn model thật nhưng dùng project_root=PROJECT_ROOT cho model
        pipeline = VideoPosePipeline(config=cfg, project_root=PROJECT_ROOT)
        # Lưu đầu ra vào tmp_path không hợp lệ theo PROJECT_ROOT -> kiểm chứng bằng chế độ không lưu
        report = pipeline.run(syn_in, max_frames=3, preview=False, save_output=None)

        assert report.is_successful is True
        assert report.frames_read == 3
        assert report.frames_inferred == 3
        assert report.frames_valid_structure == 3
        assert report.frames_without_persons == 3
        assert report.total_person_detections == 0
        assert not syn_out.exists()
