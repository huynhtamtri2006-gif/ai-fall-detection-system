"""Bộ kiểm thử cấu hình, đơn vị (kèm đầy đủ tình huống biên Phase 1.2A) và tích hợp model.

Phân tách rõ 3 nhóm kiểm thử:
1. Test cấu hình & bảo mật đường dẫn (Config & Security tests): YAML, ưu tiên CLI/env,
   chặn YOLO_AUTOINSTALL=True, chặn đường dẫn lưu ảnh ngoài `results/tmp/`, chặn model chưa duyệt.
2. Test đơn vị (Unit tests — không cần trọng số thật): kiểm tra `inspect_pose_result`,
   `evaluate_test_a_status`, `evaluate_test_b_status`, `main` trong mọi tình huống biên.
3. Test tích hợp cần model (`@pytest.mark.integration`): chạy suy luận thật trên CPU
   bằng `models/yolov8n-pose.pt` (khẳng định Test A == 0 người và Test B >= 1 người).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.smoke_test_pose import (
    PROJECT_ROOT,
    PoseModelConfig,
    build_synthetic_empty_image,
    configure_process_environment,
    evaluate_test_a_status,
    evaluate_test_b_status,
    inspect_pose_result,
    load_config,
    load_pose_model,
    main,
    parse_args,
    resolve_bundled_ultralytics_asset,
    run_single_inference,
    validate_approved_model_path,
    validate_save_output_path,
)

# ==============================================================================
# NHÓM 1 — KIỂM THỬ CẤU HÌNH, CLI, MÔI TRƯỜNG VÀ BẢO MẬT ĐƯỜNG DẪN (CONFIG TESTS)
# ==============================================================================


class TestPoseConfigAndSecurity:
    """Kiểm tra YAML, CLI override, YOLO_AUTOINSTALL, model allowlist và `--save-output`."""

    def test_load_default_yaml(self) -> None:
        """Đọc đúng các thông số nền trong configs/default.yaml (đồng bộ Phase 1.3B.1)."""
        cfg = load_config("configs/default.yaml", project_root=PROJECT_ROOT, process_env={})
        assert cfg.model.path == (PROJECT_ROOT / "models" / "yolov8n-pose.pt").resolve()
        assert cfg.model.device == "cpu"
        assert cfg.model.imgsz == 768
        assert cfg.model.confidence == pytest.approx(0.40)
        assert cfg.model.expected_keypoints == 17
        assert cfg.visualization.show_bbox is True
        assert cfg.visualization.show_skeleton is True
        assert cfg.visualization.keypoint_confidence_threshold == pytest.approx(0.40)
        assert cfg.pose_quality.min_confident_keypoints == 4
        assert cfg.pose_quality.min_core_keypoints == 2
        assert cfg.save_outputs is False

    def test_default_imgsz_768_fallback_and_640_cli_override(self, tmp_path: Path) -> None:
        """Mặc định imgsz là 768 khi YAML bỏ trống và vẫn hỗ trợ --imgsz 640 qua CLI."""
        assert PoseModelConfig(path=tmp_path / "models" / "yolov8n-pose.pt").imgsz == 768

        cfg_dir = tmp_path / "configs"
        cfg_dir.mkdir()
        (cfg_dir / "minimal.yaml").write_text(
            "model:\n  path: models/yolov8n-pose.pt\n  device: cpu\n",
            encoding="utf-8",
        )
        cfg_default = load_config("configs/minimal.yaml", project_root=tmp_path, process_env={})
        assert cfg_default.model.imgsz == 768
        assert cfg_default.visualization.show_bbox is True
        assert cfg_default.visualization.show_skeleton is True
        assert cfg_default.save_outputs is False

        cfg_640 = load_config(
            "configs/default.yaml",
            project_root=PROJECT_ROOT,
            cli_overrides={"imgsz": 640},
            process_env={},
        )
        assert cfg_640.model.imgsz == 640

    @pytest.mark.parametrize(
        ("yaml_snippet", "expected_field"),
        [
            ('runtime:\n  save_outputs: "false"\n', "runtime.save_outputs"),
            ("runtime:\n  save_outputs: 0\n", "runtime.save_outputs"),
            ("runtime:\n  save_outputs: null\n", "runtime.save_outputs"),
            ('visualization:\n  show_bbox: "false"\n', "visualization.show_bbox"),
            ("visualization:\n  show_bbox: 1\n", "visualization.show_bbox"),
            ("visualization:\n  show_bbox: null\n", "visualization.show_bbox"),
            ('visualization:\n  show_skeleton: "true"\n', "visualization.show_skeleton"),
            ("visualization:\n  show_skeleton: 0\n", "visualization.show_skeleton"),
            ("visualization:\n  show_skeleton: null\n", "visualization.show_skeleton"),
        ],
    )
    def test_strict_boolean_config_validation_rejects_non_bool(
        self, tmp_path: Path, yaml_snippet: str, expected_field: str
    ) -> None:
        """Phase 1.3B.1: Từ chối chuỗi/số/null cho save_outputs, show_bbox, show_skeleton."""
        cfg_dir = tmp_path / "configs"
        cfg_dir.mkdir()
        (cfg_dir / "bad_bool.yaml").write_text(
            "model:\n  path: models/yolov8n-pose.pt\n  device: cpu\n" + yaml_snippet,
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=expected_field):
            load_config("configs/bad_bool.yaml", project_root=tmp_path, process_env={})

    def test_strict_boolean_config_accepts_explicit_yaml_booleans(self, tmp_path: Path) -> None:
        """Phase 1.3B.1: Chấp nhận đúng boolean YAML true/false và giữ mặc định an toàn."""
        cfg_dir = tmp_path / "configs"
        cfg_dir.mkdir()
        (cfg_dir / "valid_bool.yaml").write_text(
            "model:\n  path: models/yolov8n-pose.pt\n  device: cpu\n"
            "visualization:\n  show_bbox: false\n  show_skeleton: false\n"
            "runtime:\n  save_outputs: true\n",
            encoding="utf-8",
        )
        cfg = load_config("configs/valid_bool.yaml", project_root=tmp_path, process_env={})
        assert cfg.visualization.show_bbox is False
        assert cfg.visualization.show_skeleton is False
        assert cfg.save_outputs is True

    def test_config_override_priority(self, tmp_path: Path) -> None:
        """Xác minh thứ tự ưu tiên: CLI > Process env > .env > YAML."""
        cfg_dir = tmp_path / "configs"
        cfg_dir.mkdir()
        (cfg_dir / "default.yaml").write_text(
            "model:\n  path: models/yaml.pt\n  device: cpu\n  confidence: 0.25\n",
            encoding="utf-8",
        )
        (tmp_path / ".env").write_text(
            "POSE_CONFIDENCE_THRESHOLD=0.40\nYOLO_POSE_MODEL_PATH=models/dotenv.pt\n",
            encoding="utf-8",
        )

        cfg_env = load_config("configs/default.yaml", project_root=tmp_path, process_env={})
        assert cfg_env.model.confidence == pytest.approx(0.40)
        assert cfg_env.model.path == (tmp_path / "models" / "dotenv.pt").resolve()

        cfg_proc = load_config(
            "configs/default.yaml",
            project_root=tmp_path,
            process_env={"POSE_CONFIDENCE_THRESHOLD": "0.55"},
        )
        assert cfg_proc.model.confidence == pytest.approx(0.55)

        cfg_cli = load_config(
            "configs/default.yaml",
            project_root=tmp_path,
            cli_overrides={"confidence": 0.70, "imgsz": 480},
            process_env={"POSE_CONFIDENCE_THRESHOLD": "0.55"},
        )
        assert cfg_cli.model.confidence == pytest.approx(0.70)
        assert cfg_cli.model.imgsz == 480

    def test_cli_parser_supports_declared_override_flags(self) -> None:
        """Xác minh parser hỗ trợ thực sự các cờ --model-path, --device, --imgsz, --confidence."""
        args = parse_args(
            [
                "--config",
                "configs/default.yaml",
                "--model-path",
                "models/yolov8n-pose.pt",
                "--device",
                "cpu",
                "--imgsz",
                "480",
                "--confidence",
                "0.35",
            ]
        )
        assert args.model_path == "models/yolov8n-pose.pt"
        assert args.device == "cpu"
        assert args.imgsz == 480
        assert args.confidence == pytest.approx(0.35)

    def test_reject_non_cpu_device_in_phase_1_2(self) -> None:
        """Chặn chạy GPU/CUDA ngoài phạm vi CPU-first ở Phase 1.2."""
        with pytest.raises(ValueError, match="CPU"):
            load_config(
                "configs/default.yaml",
                project_root=PROJECT_ROOT,
                cli_overrides={"device": "cuda"},
                process_env={},
            )

    def test_missing_approved_model_raises_without_auto_download(self, tmp_path: Path) -> None:
        """Báo FileNotFoundError khi thiếu models/yolov8n-pose.pt và không tự động tải."""
        missing_path = tmp_path / "models" / "yolov8n-pose.pt"
        with pytest.raises(FileNotFoundError, match="Không tìm thấy tệp trọng số"):
            load_pose_model(
                PoseModelConfig(path=missing_path, device="cpu"),
                project_root=tmp_path,
            )
        assert not missing_path.exists()

    def test_reject_unapproved_model_filename_or_external_path(self, tmp_path: Path) -> None:
        """Chặn trọng số chưa duyệt, trùng tên ở thư mục con hoặc ngoài models/."""
        unapproved = tmp_path / "models" / "yolov8s-pose.pt"
        with pytest.raises(ValueError, match="chưa được phê duyệt"):
            validate_approved_model_path(unapproved, project_root=tmp_path)

        outside = tmp_path / "other" / "yolov8n-pose.pt"
        with pytest.raises(ValueError, match="ngoài thư mục được phép"):
            validate_approved_model_path(outside, project_root=tmp_path)

        # Phase 1.3B.1: Chặn model trùng tên trong thư mục con `models/other/yolov8n-pose.pt`!
        nested_same_name = tmp_path / "models" / "other" / "yolov8n-pose.pt"
        with pytest.raises(ValueError, match="ngoài thư mục được phép"):
            validate_approved_model_path(nested_same_name, project_root=tmp_path)
        with pytest.raises(ValueError, match="ngoài thư mục được phép"):
            validate_approved_model_path(
                Path("models/other/yolov8n-pose.pt"), project_root=tmp_path
            )

        # Chặn đường dẫn traversal kiểu `models/other/../yolov8n-pose.pt`
        with pytest.raises(ValueError, match="ngoài thư mục được phép"):
            validate_approved_model_path(
                Path("models/other/../yolov8n-pose.pt"), project_root=tmp_path
            )

        # Chặn đường dẫn ngoài workspace
        with pytest.raises(ValueError, match="ngoài thư mục được phép"):
            validate_approved_model_path(tmp_path.parent / "yolov8n-pose.pt", project_root=tmp_path)

        # Chấp nhận đường dẫn tương đối và tuyệt đối hợp lệ trực tiếp tại `models/yolov8n-pose.pt`
        expected = (tmp_path / "models" / "yolov8n-pose.pt").resolve()
        assert (
            validate_approved_model_path(Path("models/yolov8n-pose.pt"), project_root=tmp_path)
            == expected
        )
        assert (
            validate_approved_model_path(
                tmp_path / "models" / "yolov8n-pose.pt", project_root=tmp_path
            )
            == expected
        )
        assert validate_approved_model_path(expected, project_root=tmp_path) == expected

    def test_yolo_autoinstall_true_raises_and_cache_forced_in_workspace(
        self, tmp_path: Path
    ) -> None:
        """EDGE CASE 9: Dừng lỗi rõ ràng nếu YOLO_AUTOINSTALL=True tồn tại từ trước."""
        bad_env = {"YOLO_AUTOINSTALL": "True"}
        with pytest.raises(RuntimeError, match="YOLO_AUTOINSTALL"):
            configure_process_environment(project_root=tmp_path, env=bad_env)

        # Khi biến chưa đặt hoặc cache trỏ ra ngoài workspace, ép về `.cache/` cấp tiến trình.
        clean_env: dict[str, str] = {"YOLO_CONFIG_DIR": str(tmp_path.parent / "external_cache")}
        applied = configure_process_environment(project_root=tmp_path, env=clean_env)
        assert applied["YOLO_AUTOINSTALL"] == "False"
        assert clean_env["YOLO_AUTOINSTALL"] == "False"
        assert Path(clean_env["YOLO_CONFIG_DIR"]).is_relative_to((tmp_path / ".cache").resolve())
        assert Path(clean_env["TORCH_HOME"]).is_relative_to((tmp_path / ".cache").resolve())

    def test_save_output_path_guard_blocks_traversal_and_external_paths(
        self, tmp_path: Path
    ) -> None:
        """EDGE CASE 10: Chỉ cho phép ghi ảnh bên trong results/tmp/ và cấm ghi đè ảnh đầu vào."""
        # Đường dẫn hợp lệ
        valid_out = validate_save_output_path("results/tmp/demo.jpg", project_root=tmp_path)
        assert valid_out == (tmp_path / "results" / "tmp" / "demo.jpg").resolve()

        # Path traversal vượt ra ngoài results/tmp/
        with pytest.raises(ValueError, match="chỉ cho phép ghi tệp bên trong"):
            validate_save_output_path("results/tmp/../../outside.jpg", project_root=tmp_path)

        # Thư mục ngang hàng ngoài results/tmp/
        with pytest.raises(ValueError, match="chỉ cho phép ghi tệp bên trong"):
            validate_save_output_path("results/other/demo.jpg", project_root=tmp_path)

        # Đường dẫn tuyệt đối ngoài workspace
        with pytest.raises(ValueError, match="chỉ cho phép ghi tệp bên trong"):
            validate_save_output_path(tmp_path.parent / "escape.jpg", project_root=tmp_path)

        # Không được ghi đè ảnh nguồn đầu vào
        same_file = tmp_path / "results" / "tmp" / "input.jpg"
        with pytest.raises(ValueError, match="ghi đè trực tiếp"):
            validate_save_output_path(
                "results/tmp/input.jpg",
                project_root=tmp_path,
                input_image_path=same_file,
            )


# ==============================================================================
# NHÓM 2 — KIỂM THỬ ĐƠN VỊ TÌNH HUỐNG BIÊN (UNIT TESTS — KHÔNG CẦN MODEL THẬT)
# ==============================================================================


class TestPoseInspectionEdgeCases:
    """Kiểm tra chặt shape, phạm vi confidence, Test A/B và các trường hợp biên."""

    def test_zero_detections_handled_safely(self) -> None:
        """Ảnh không có người (boxes=None, keypoints=None) -> PASS cho Test A."""
        empty_res = SimpleNamespace(boxes=None, keypoints=None)
        report = inspect_pose_result(
            result=empty_res,
            image_shape=(480, 640, 3),
            inference_time_ms=12.5,
            test_name="Unit Empty",
        )
        assert report.is_valid is True
        assert report.person_count == 0
        assert report.detections == []
        assert evaluate_test_a_status(report) == "PASS"

    def test_valid_two_persons_with_partial_visibility(self) -> None:
        """Hai người đủ 17 keypoints với một phần khớp confidence thấp."""
        xyxy = np.array([[10.0, 20.0, 100.0, 250.0], [200.0, 30.0, 310.0, 260.0]], dtype=np.float32)
        obj_conf = np.array([0.88, 0.74], dtype=np.float32)
        kpt_xy = np.ones((2, 17, 2), dtype=np.float32) * 50.0
        kpt_conf = np.full((2, 17), 0.10, dtype=np.float32)
        kpt_conf[0, :10] = 0.90
        kpt_conf[1, :5] = 0.80

        res = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=xyxy, conf=obj_conf),
            keypoints=SimpleNamespace(xy=kpt_xy, conf=kpt_conf),
        )
        report = inspect_pose_result(
            result=res,
            image_shape=(480, 640, 3),
            inference_time_ms=45.0,
            test_name="Unit Partial",
            expected_keypoints=17,
            keypoint_conf_threshold=0.25,
        )
        assert report.is_valid is True
        assert report.all_confidence_valid is True
        assert report.person_count == 2
        assert report.detections[0].valid_coordinate_keypoints_count == 17
        assert report.detections[0].confident_keypoints_count == 10
        assert report.detections[1].confident_keypoints_count == 5
        assert evaluate_test_b_status(report) == "PASS"

    def test_edge_1_keypoint_confidence_count_mismatch(self) -> None:
        """EDGE CASE 1: Confidence keypoints có số phần tử (1, 10) không khớp 17 keypoints."""
        xyxy = np.array([[10.0, 20.0, 100.0, 250.0]], dtype=np.float32)
        kpt_xy = np.ones((1, 17, 2), dtype=np.float32) * 50.0
        bad_kpt_conf = np.full((1, 10), 0.8, dtype=np.float32)
        res = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=xyxy, conf=np.array([0.9], dtype=np.float32)),
            keypoints=SimpleNamespace(xy=kpt_xy, conf=bad_kpt_conf),
        )
        report = inspect_pose_result(res, (480, 640, 3), 20.0, "Edge 1")
        assert report.is_valid is False
        assert report.all_confidence_valid is False
        assert report.detections == []

    def test_edge_2_keypoints_wrong_shape(self) -> None:
        """EDGE CASE 2: Keypoints sai shape (2D hoặc sai số chiều tọa độ) không gây IndexError."""
        xyxy = np.array([[10.0, 20.0, 100.0, 250.0]], dtype=np.float32)
        for bad_kpts in (
            np.ones((17, 2), dtype=np.float32),
            np.ones((1, 15, 2), dtype=np.float32),
            np.ones((1, 17, 3), dtype=np.float32),
        ):
            res = SimpleNamespace(
                boxes=SimpleNamespace(xyxy=xyxy, conf=np.array([0.9], dtype=np.float32)),
                keypoints=SimpleNamespace(xy=bad_kpts, conf=None),
            )
            report = inspect_pose_result(res, (480, 640, 3), 20.0, "Edge 2")
            assert report.is_valid is False
            assert report.detections == []

    def test_edge_3_bbox_scalar_or_wrong_shape_no_fake_bbox(self) -> None:
        """EDGE CASE 3: BBox vô hướng/sai shape -> FAIL, không IndexError, không tạo bbox giả."""
        for bad_boxes in (
            np.array(1.0, dtype=np.float32),
            np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32),
            np.array([[10.0, 20.0, 30.0]], dtype=np.float32),
        ):
            res = SimpleNamespace(
                boxes=SimpleNamespace(xyxy=bad_boxes, conf=None),
                keypoints=None,
            )
            report = inspect_pose_result(res, (480, 640, 3), 10.0, "Edge 3")
            assert report.is_valid is False
            assert report.detections == []

    def test_edge_4_object_confidence_nan_or_inf(self) -> None:
        """EDGE CASE 4: Object confidence chứa NaN hoặc Inf phải bị báo FAIL."""
        xyxy = np.array([[10.0, 20.0, 100.0, 250.0]], dtype=np.float32)
        kpt_xy = np.ones((1, 17, 2), dtype=np.float32) * 50.0
        for bad_val in (np.nan, np.inf, -np.inf):
            res = SimpleNamespace(
                boxes=SimpleNamespace(xyxy=xyxy, conf=np.array([bad_val], dtype=np.float32)),
                keypoints=SimpleNamespace(xy=kpt_xy, conf=None),
            )
            report = inspect_pose_result(res, (480, 640, 3), 20.0, "Edge 4")
            assert report.is_valid is False
            assert report.all_confidence_valid is False

    def test_edge_5_confidence_out_of_range(self) -> None:
        """EDGE CASE 5: Confidence ngoài [0, 1] (object hoặc keypoint) phải bị báo FAIL."""
        xyxy = np.array([[10.0, 20.0, 100.0, 250.0]], dtype=np.float32)
        kpt_xy = np.ones((1, 17, 2), dtype=np.float32) * 50.0

        # Object confidence > 1.0
        res_obj = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=xyxy, conf=np.array([1.25], dtype=np.float32)),
            keypoints=SimpleNamespace(xy=kpt_xy, conf=np.full((1, 17), 0.5, dtype=np.float32)),
        )
        rep_obj = inspect_pose_result(res_obj, (480, 640, 3), 20.0, "Edge 5a")
        assert rep_obj.is_valid is False
        assert rep_obj.all_confidence_valid is False

        # Keypoint confidence < 0.0
        bad_kpt_conf = np.full((1, 17), 0.5, dtype=np.float32)
        bad_kpt_conf[0, 4] = -0.1
        res_kpt = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=xyxy, conf=np.array([0.85], dtype=np.float32)),
            keypoints=SimpleNamespace(xy=kpt_xy, conf=bad_kpt_conf),
        )
        rep_kpt = inspect_pose_result(res_kpt, (480, 640, 3), 20.0, "Edge 5b")
        assert rep_kpt.is_valid is False
        assert rep_kpt.all_confidence_valid is False

    def test_edge_6_missing_keypoint_confidence_distinguished_from_valid_coords(self) -> None:
        """EDGE CASE 6: Thiếu keypoints.conf -> tách biệt tọa độ hợp lệ (17) với conf (None)."""
        xyxy = np.array([[10.0, 20.0, 100.0, 250.0]], dtype=np.float32)
        kpt_xy = np.ones((1, 17, 2), dtype=np.float32) * 40.0
        res = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=xyxy, conf=None),
            keypoints=SimpleNamespace(xy=kpt_xy, conf=None),
        )
        report = inspect_pose_result(res, (480, 640, 3), 30.0, "Edge 6")
        assert report.is_valid is True
        assert report.keypoint_conf_present is False
        assert report.detections[0].valid_coordinate_keypoints_count == 17
        assert report.detections[0].confident_keypoints_count is None
        # Phase 1.3A.1: Thiếu keypoints.conf tuyệt đối không được đánh dấu `sufficient`.
        assert report.detections[0].quality_status == "low_quality"
        assert report.qualified_person_count == 0
        assert report.low_quality_person_count == 1
        assert any("keypoints.conf=None" in r for r in report.detections[0].quality_reasons)

    def test_edge_7_test_a_unexpected_detection_fails(self) -> None:
        """EDGE CASE 7: Test A phát hiện người ngoài dự kiến phải báo FAIL, không báo PASS."""
        xyxy = np.array([[10.0, 20.0, 100.0, 250.0]], dtype=np.float32)
        kpt_xy = np.ones((1, 17, 2), dtype=np.float32) * 40.0
        res = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=xyxy, conf=np.array([0.7], dtype=np.float32)),
            keypoints=SimpleNamespace(xy=kpt_xy, conf=np.full((1, 17), 0.7, dtype=np.float32)),
        )
        report = inspect_pose_result(res, (480, 640, 3), 25.0, "Edge 7 Test A False Positive")
        assert report.is_valid is True
        assert report.person_count == 1
        assert evaluate_test_a_status(report) == "FAIL"

    def test_edge_8_test_b_not_run_and_all_skipped_do_not_pass(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """EDGE CASE 8: Test B NOT RUN hoặc bỏ qua cả Test A & B đều KHÔNG trả về thành công."""
        assert evaluate_test_b_status(None) == "NOT RUN"

        # Bỏ qua cả Test A và Test B -> mã thoát khác 0
        rc_skipped = main(["--skip-test-a", "--skip-test-b"], project_root=tmp_path)
        assert rc_skipped != 0

        # Test B không có ảnh đầu vào -> Test B NOT RUN và tổng thể trả mã thoát khác 0
        cfg_dir = tmp_path / "configs"
        cfg_dir.mkdir()
        (cfg_dir / "default.yaml").write_text(
            "model:\n  path: models/yolov8n-pose.pt\n  device: cpu\n",
            encoding="utf-8",
        )
        monkeypatch.setattr("scripts.smoke_test_pose.load_pose_model", lambda *_a, **_kw: object())
        rc_missing_img = main(
            ["--skip-test-a", "--image", "results/tmp/nonexistent_img.jpg"],
            project_root=tmp_path,
        )
        assert rc_missing_img != 0

    def test_non_finite_keypoint_flagged_invalid(self) -> None:
        """Phát hiện tọa độ keypoint chứa NaN."""
        xyxy = np.array([[10.0, 20.0, 100.0, 250.0]], dtype=np.float32)
        kpt_xy = np.ones((1, 17, 2), dtype=np.float32) * 40.0
        kpt_xy[0, 3, 0] = np.nan
        res = SimpleNamespace(
            boxes=SimpleNamespace(xyxy=xyxy, conf=np.array([0.9], dtype=np.float32)),
            keypoints=SimpleNamespace(xy=kpt_xy, conf=None),
        )
        report = inspect_pose_result(res, (480, 640, 3), 25.0, "Unit NaN")
        assert report.is_valid is False
        assert report.all_keypoints_finite is False

    def test_smoke_cli_keypoint_confidence_pose_quality_sync_and_existing_output(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Phase 1.3A.1: Đồng bộ --keypoint-confidence, pose_quality và xử lý FileExistsError."""
        args = parse_args(["--keypoint-confidence", "0.55"])
        assert args.keypoint_confidence == pytest.approx(0.55)

        cfg_dir = tmp_path / "configs"
        cfg_dir.mkdir()
        (cfg_dir / "default.yaml").write_text(
            "model:\n"
            "  path: models/yolov8n-pose.pt\n"
            "  device: cpu\n"
            "  confidence: 0.40\n"
            "pose_quality:\n"
            "  min_confident_keypoints: 6\n"
            "  min_core_keypoints: 3\n"
            "visualization:\n"
            "  keypoint_confidence_threshold: 0.40\n",
            encoding="utf-8",
        )
        out_dir = tmp_path / "results" / "tmp"
        out_dir.mkdir(parents=True)
        in_img = out_dir / "in_bus.jpg"
        cv2.imwrite(str(in_img), build_synthetic_empty_image(120, 160))
        existing_out = out_dir / "already_exists.jpg"
        existing_out.write_bytes(b"original-bytes-must-stay")

        captured_quality_cfgs: list[object] = []
        orig_inspect = inspect_pose_result

        def spy_inspect(*a: object, **kw: object):
            captured_quality_cfgs.append(kw.get("quality_config"))
            return orig_inspect(*a, **kw)

        class FakeModel:
            task = "pose"

            def predict(self, **_kw: object) -> list[SimpleNamespace]:
                return [
                    SimpleNamespace(
                        boxes=SimpleNamespace(
                            xyxy=np.array([[10.0, 10.0, 100.0, 110.0]], dtype=np.float32),
                            conf=np.array([0.9], dtype=np.float32),
                        ),
                        keypoints=SimpleNamespace(
                            xy=np.ones((1, 17, 2), dtype=np.float32) * 50.0,
                            conf=np.full((1, 17), 0.85, dtype=np.float32),
                        ),
                    )
                ]

        monkeypatch.setattr(
            "scripts.smoke_test_pose.load_pose_model", lambda *_a, **_kw: FakeModel()
        )
        monkeypatch.setattr("scripts.smoke_test_pose.inspect_pose_result", spy_inspect)

        rc = main(
            [
                "--skip-test-a",
                "--image",
                str(in_img),
                "--keypoint-confidence",
                "0.50",
                "--save-output",
                "results/tmp/already_exists.jpg",
            ],
            project_root=tmp_path,
        )
        assert rc == 1
        assert existing_out.read_bytes() == b"original-bytes-must-stay"
        assert len(captured_quality_cfgs) == 1
        assert getattr(captured_quality_cfgs[0], "min_confident_keypoints", None) == 6
        assert getattr(captured_quality_cfgs[0], "min_core_keypoints", None) == 3


# ==============================================================================
# NHÓM 3 — KIỂM THỬ TÍCH HỢP CẦN MODEL THẬT (INTEGRATION TESTS)
# ==============================================================================


@pytest.mark.integration
class TestPoseModelIntegration:
    """Chạy suy luận thật trên CPU bằng models/yolov8n-pose.pt (không dùng kết quả giả lập)."""

    def test_real_model_test_a_and_test_b(self) -> None:
        """Xác minh nạp model thật, Test A == 0 người (PASS) và Test B >= 1 người (PASS)."""
        cfg = load_config("configs/default.yaml", project_root=PROJECT_ROOT, process_env={})
        if not cfg.model.path.is_file():
            pytest.skip(f"Chưa có tệp model cục bộ tại {cfg.model.path}")

        model = load_pose_model(cfg.model, project_root=PROJECT_ROOT)
        assert getattr(model, "task", None) == "pose"

        # Test A: ảnh giả lập không có người -> bắt buộc hợp lệ VÀ person_count == 0
        empty_img = build_synthetic_empty_image()
        res_a, time_a = run_single_inference(model, empty_img, cfg.model)
        rep_a = inspect_pose_result(res_a, empty_img.shape, time_a, "Integration Test A")
        assert rep_a.is_valid is True
        assert rep_a.person_count == 0
        assert evaluate_test_a_status(rep_a) == "PASS"

        # Test B: ảnh tĩnh chính thức có người đi kèm trong Ultralytics
        bus_path = resolve_bundled_ultralytics_asset("bus.jpg", project_root=PROJECT_ROOT)
        assert bus_path is not None and bus_path.is_file()
        bus_img = cv2.imread(str(bus_path))
        assert bus_img is not None

        res_b, time_b = run_single_inference(model, bus_img, cfg.model)
        rep_b = inspect_pose_result(res_b, bus_img.shape, time_b, "Integration Test B")
        assert rep_b.is_valid is True
        assert rep_b.person_count >= 1
        assert rep_b.keypoints_match_boxes is True
        assert rep_b.valid_keypoint_counts is True
        assert rep_b.all_bbox_finite is True
        assert rep_b.all_keypoints_finite is True
        assert rep_b.all_confidence_valid is True
        assert evaluate_test_b_status(rep_b) == "PASS"
