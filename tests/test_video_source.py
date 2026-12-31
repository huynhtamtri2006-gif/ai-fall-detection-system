"""Bộ kiểm thử tự động cho mô-đun đọc nguồn video MP4 (`backend/core/video_source.py`).

Bao phủ toàn bộ Nhóm A (Kiểm thử nguồn video) và các kiểm thử bảo mật nguồn đầu vào của Nhóm C:
- Video MP4 giả lập hợp lệ tạo bằng OpenCV trong `tmp_path` (KHÔNG thay thế kiểm thử video thật).
- Đường dẫn không tồn tại, phần mở rộng sai, video hỏng, không thể mở, video rỗng, EOF.
- Metadata FPS không hợp lệ, timestamp container vs ước tính FPS vs không khả dụng.
- Giới hạn `max_frames`, chặn camera index/URL/RTSP và không bao giờ mở webcam khi lỗi.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.core.video_source import (
    EmptyVideoError,
    MP4VideoSource,
    VideoSourceError,
    validate_mp4_source_path,
)


def create_synthetic_mp4(
    output_path: Path,
    frame_count: int = 6,
    fps: float = 20.0,
    width: int = 160,
    height: int = 120,
) -> Path:
    """Tạo tệp video MP4 giả lập nhỏ bằng OpenCV chỉ phục vụ unit test tự động."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Không thể tạo video MP4 giả lập cho test tại {output_path}"
    try:
        for idx in range(frame_count):
            frame = np.full((height, width, 3), 40 + (idx * 25) % 180, dtype=np.uint8)
            cv2.rectangle(frame, (10 + idx * 5, 20), (60 + idx * 5, 80), (200, 100, 50), -1)
            writer.write(frame)
    finally:
        writer.release()
    assert output_path.is_file() and output_path.stat().st_size > 0
    return output_path


class FakeVideoCapture:
    """Giả lập `cv2.VideoCapture` phục vụ kiểm thử các tình huống biên và giải phóng tài nguyên."""

    def __init__(
        self,
        opened: bool = True,
        frames: list[np.ndarray] | None = None,
        props: dict[int, float] | None = None,
        pos_msec_sequence: list[float] | None = None,
    ) -> None:
        self._opened = opened
        self._frames = list(frames or [])
        self._props = dict(props or {})
        self._pos_seq = list(pos_msec_sequence or [])
        self._read_idx = 0
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802
        return self._opened and not self.released

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_POS_MSEC and self._pos_seq:
            idx = max(0, min(self._read_idx - 1, len(self._pos_seq) - 1))
            return self._pos_seq[idx]
        return float(self._props.get(prop_id, 0.0))

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.isOpened() or self._read_idx >= len(self._frames):
            return False, None
        frame = self._frames[self._read_idx]
        self._read_idx += 1
        return True, frame

    def release(self) -> None:
        self.released = True
        self._opened = False


# ==============================================================================
# NHÓM A — KIỂM THỬ NGUỒN VIDEO MP4
# ==============================================================================


class TestMP4VideoSource:
    """Kiểm tra đọc video MP4 tuần tự, metadata, timestamp, EOF và xử lý lỗi."""

    def test_valid_synthetic_mp4_reads_sequentially_and_releases(self, tmp_path: Path) -> None:
        """Nhóm A.1 & A.7: Video MP4 hợp lệ đọc đủ frame tuần tự, chạm EOF và giải phóng."""
        mp4_path = create_synthetic_mp4(tmp_path / "sample.mp4", frame_count=5, fps=25.0)

        with MP4VideoSource(mp4_path, project_root=tmp_path) as source:
            meta = source.metadata
            assert meta.width == 160
            assert meta.height == 120
            assert meta.fps_valid is True
            assert meta.fps == pytest.approx(25.0, rel=0.05)
            assert meta.frame_count_meta == 5
            assert meta.estimated_duration_sec is not None and meta.estimated_duration_sec > 0
            assert meta.camera_session_id.startswith("mp4-")

            frames = list(source.iter_frames())
            assert len(frames) == 5
            assert [f.frame_index for f in frames] == [0, 1, 2, 3, 4]
            assert all(f.image_bgr.shape == (120, 160, 3) for f in frames)
            assert source.is_exhausted is True
            assert source.read_frame() is None

        assert source.is_open is False

    def test_nonexistent_path_raises_file_not_found(self, tmp_path: Path) -> None:
        """Nhóm A.2: Đường dẫn video không tồn tại báo FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="Không tìm thấy tệp video MP4"):
            validate_mp4_source_path(tmp_path / "missing.mp4", project_root=tmp_path)

    @pytest.mark.parametrize("filename", ["clip.avi", "clip.mov", "clip.mp", "clip.mp4.mp4", "x"])
    def test_invalid_extension_rejected(self, tmp_path: Path, filename: str) -> None:
        """Nhóm A.3: Phần mở rộng không phải `.mp4` hoặc lặp `.mp4.mp4` bị từ chối."""
        bad_file = tmp_path / filename
        bad_file.write_bytes(b"dummy")
        with pytest.raises(ValueError):
            validate_mp4_source_path(bad_file, project_root=tmp_path)

    def test_corrupted_mp4_raises_video_source_error(self, tmp_path: Path) -> None:
        """Nhóm A.4: Video `.mp4` hỏng nội dung báo VideoSourceError rõ ràng."""
        corrupted = tmp_path / "corrupted.mp4"
        corrupted.write_bytes(b"not a valid mp4 container header 1234567890")
        source = MP4VideoSource(corrupted, project_root=tmp_path)
        with pytest.raises(VideoSourceError, match="OpenCV không thể mở"):
            source.open()
        assert source.is_open is False

    def test_unopenable_video_releases_capture_and_never_opens_webcam(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nhóm A.5 & C.1: Video không thể mở vẫn gọi release() và không mở webcam (index 0)."""
        dummy = tmp_path / "unopenable.mp4"
        dummy.write_bytes(b"1234")
        called_args: list[Any] = []
        fake_cap = FakeVideoCapture(opened=False)

        def fake_ctor(arg: Any) -> FakeVideoCapture:
            called_args.append(arg)
            return fake_cap

        monkeypatch.setattr(cv2, "VideoCapture", fake_ctor)
        source = MP4VideoSource(dummy, project_root=tmp_path)
        with pytest.raises(VideoSourceError):
            source.open()

        assert fake_cap.released is True
        assert called_args == [str(dummy.resolve())]
        assert 0 not in called_args

    def test_empty_zero_byte_file_and_zero_readable_frame_video(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nhóm A.6: Xử lý cả tệp 0 byte (EmptyVideoError) và video 0 frame đọc được."""
        zero_file = tmp_path / "empty.mp4"
        zero_file.write_bytes(b"")
        with pytest.raises(EmptyVideoError, match="rỗng"):
            MP4VideoSource(zero_file, project_root=tmp_path).open()

        no_frame_file = tmp_path / "no_frames.mp4"
        no_frame_file.write_bytes(b"stub")
        fake_cap = FakeVideoCapture(
            opened=True,
            frames=[],
            props={cv2.CAP_PROP_FRAME_WIDTH: 320, cv2.CAP_PROP_FRAME_HEIGHT: 240},
        )
        monkeypatch.setattr(cv2, "VideoCapture", lambda _arg: fake_cap)
        with MP4VideoSource(no_frame_file, project_root=tmp_path) as source:
            assert source.read_frame() is None
            assert source.is_exhausted is True
            assert source.frames_read == 0
        assert fake_cap.released is True

    @pytest.mark.parametrize("bad_fps", [0.0, -30.0, float("nan"), float("inf"), 5000.0])
    def test_invalid_fps_metadata_and_unavailable_timestamp(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_fps: float
    ) -> None:
        """Nhóm A.8 & A.9: FPS metadata không hợp lệ + thiếu pos_msec -> timestamp unavailable."""
        stub = tmp_path / "bad_fps.mp4"
        stub.write_bytes(b"stub")
        frames = [
            np.zeros((60, 80, 3), dtype=np.uint8),
            np.zeros((60, 80, 3), dtype=np.uint8),
        ]
        fake_cap = FakeVideoCapture(
            opened=True,
            frames=frames,
            props={
                cv2.CAP_PROP_FRAME_WIDTH: 80,
                cv2.CAP_PROP_FRAME_HEIGHT: 60,
                cv2.CAP_PROP_FPS: bad_fps,
                cv2.CAP_PROP_FRAME_COUNT: 2,
            },
            pos_msec_sequence=[math.nan, math.nan],
        )
        monkeypatch.setattr(cv2, "VideoCapture", lambda _arg: fake_cap)

        with MP4VideoSource(stub, project_root=tmp_path) as source:
            assert source.metadata.fps is None
            assert source.metadata.fps_valid is False
            assert source.metadata.estimated_duration_sec is None

            read_frames = list(source.iter_frames())
            assert len(read_frames) == 2
            for vf in read_frames:
                assert vf.source_timestamp_sec is None
                assert vf.timestamp_source == "unavailable"
                assert vf.timestamp_is_estimated is False

    def test_estimated_timestamp_marked_when_pos_msec_invalid_but_fps_valid(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ước tính timestamp từ frame_index / FPS chỉ khi FPS hợp lệ và gắn cờ estimated=True."""
        stub = tmp_path / "est_ts.mp4"
        stub.write_bytes(b"stub")
        frames = [np.zeros((60, 80, 3), dtype=np.uint8) for _ in range(3)]
        fake_cap = FakeVideoCapture(
            opened=True,
            frames=frames,
            props={
                cv2.CAP_PROP_FRAME_WIDTH: 80,
                cv2.CAP_PROP_FRAME_HEIGHT: 60,
                cv2.CAP_PROP_FPS: 20.0,
                cv2.CAP_PROP_FRAME_COUNT: 3,
            },
            pos_msec_sequence=[-1.0, 0.0, 0.0],
        )
        monkeypatch.setattr(cv2, "VideoCapture", lambda _arg: fake_cap)

        with MP4VideoSource(stub, project_root=tmp_path) as source:
            read_frames = list(source.iter_frames())
            assert len(read_frames) == 3
            for idx, vf in enumerate(read_frames):
                assert vf.timestamp_source == "estimated_from_fps"
                assert vf.timestamp_is_estimated is True
                assert vf.source_timestamp_sec == pytest.approx(idx / 20.0)

    def test_max_frames_limit_and_invalid_max_frames(self, tmp_path: Path) -> None:
        """Nhóm A.10: Giới hạn số frame đọc đúng số lượng yêu cầu và chặn giá trị <= 0."""
        mp4_path = create_synthetic_mp4(tmp_path / "six_frames.mp4", frame_count=6, fps=20.0)

        with MP4VideoSource(mp4_path, project_root=tmp_path) as source:
            limited = list(source.iter_frames(max_frames=3))
            assert len(limited) == 3
            assert [f.frame_index for f in limited] == [0, 1, 2]

            with pytest.raises(ValueError, match="max_frames"):
                list(source.iter_frames(max_frames=0))

    @pytest.mark.parametrize(
        "forbidden_source",
        [
            0,
            1,
            "0",
            "rtsp://192.168.1.10:554/stream",
            "http://example.com/video.mp4",
            "https://example.com/video.mp4",
            "file:///tmp/video.mp4",
            "",
        ],
    )
    def test_reject_camera_index_url_and_rtsp(self, tmp_path: Path, forbidden_source: Any) -> None:
        """Nhóm C.1: Từ chối mọi camera index, URL, RTSP hoặc chuỗi rỗng."""
        with pytest.raises(ValueError):
            validate_mp4_source_path(forbidden_source, project_root=tmp_path)
