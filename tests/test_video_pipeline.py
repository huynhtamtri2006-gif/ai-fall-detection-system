"""Bộ kiểm thử tự động cho Video Pose Pipeline và CLI `scripts/demo_video.py` (Phase 1.3).

Bao phủ toàn bộ Nhóm B (Kiểm thử YOLO Pose Pipeline), Nhóm C (Kiểm thử bảo mật) và
kiểm thử tích hợp trên video MP4 giả lập bằng OpenCV (tách biệt với hai video thực tế).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from backend.core.pose_utils import (
    PROJECT_ROOT,
    PoseModelConfig,
    SmokeTestConfig,
    VisualizationConfig,
    configure_process_environment,
    load_config,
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
