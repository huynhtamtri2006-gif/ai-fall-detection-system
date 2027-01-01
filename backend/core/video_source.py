"""Mô-đun đọc nguồn video MP4 cục bộ tuần tự từng khung hình (Phase 1.3 — FallGuard AI).

Đặc tính thiết kế:
- Chỉ chấp nhận tệp video `.mp4` cục bộ hợp lệ; từ chối camera index, URL và RTSP.
- Đọc từng khung hình bằng OpenCV `VideoCapture` (không tải toàn bộ video vào RAM).
- Tách bạch rõ timestamp theo timeline nguồn video với thời gian suy luận/xử lý CPU.
  Ưu tiên `CAP_PROP_POS_MSEC`; chỉ ước tính từ `frame_index / fps` khi FPS metadata hợp lệ
  và đánh dấu rõ `timestamp_is_estimated=True`; trả về `None` (`unavailable`) nếu không xác định
  được (không tạo giá trị giả).
- Bảo đảm giải phóng `VideoCapture` khi kết thúc video hoặc xảy ra ngoại lệ; không bao giờ
  tự động mở webcam.
"""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from backend.core.pose_utils import PROJECT_ROOT, resolve_project_path

TimestampSource = Literal["container_pos_msec", "estimated_from_fps", "unavailable"]

# Ngưỡng biên hợp lý để xác định FPS metadata hợp lệ.
MAX_VALID_SOURCE_FPS = 1000.0

# Nhận diện chuỗi URL/luồng mạng (http, https, rtsp, rtmp, udp, tcp, file, mms...).
_URI_SCHEME_PATTERN = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]{1,}://")


class VideoSourceError(RuntimeError):
    """Ngoại lệ khi mở hoặc đọc nguồn video MP4 không hợp lệ/hỏng."""


class EmptyVideoError(VideoSourceError):
    """Ngoại lệ khi nguồn video mở được nhưng không đọc được khung hình hợp lệ nào."""


@dataclass(frozen=True)
class VideoMetadata:
    """Thông tin metadata trích xuất từ tệp video MP4 cục bộ."""

    path: Path
    file_size_bytes: int
    width: int
    height: int
    fps: float | None
    fps_valid: bool
    frame_count_meta: int | None
    estimated_duration_sec: float | None
    fourcc: str
    camera_session_id: str


@dataclass(frozen=True)
class VideoFrame:
    """Một khung hình đọc tuần tự từ nguồn video MP4 kèm mốc thời gian nguồn."""

    frame_index: int
    image_bgr: np.ndarray
    source_timestamp_sec: float | None
    timestamp_source: TimestampSource
    timestamp_is_estimated: bool


def validate_mp4_source_path(
    video_source: str | Path,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Xác minh nguồn đầu vào là tệp `.mp4` cục bộ hợp lệ (chặn camera index, URL, RTSP)."""
    if isinstance(video_source, bool) or isinstance(video_source, int):
        raise ValueError(
            "Phase 1.3 chỉ chấp nhận đường dẫn tệp video MP4 cục bộ; "
            f"không chấp nhận camera index ({video_source!r})."
        )

    raw_text = str(video_source).strip()
    if not raw_text:
        raise ValueError("Đường dẫn video MP4 không được để trống.")

    if raw_text.isdigit():
        raise ValueError(
            f"Không chấp nhận camera index dạng chuỗi ('{raw_text}'); "
            "chỉ chấp nhận tệp video MP4 cục bộ."
        )

    if _URI_SCHEME_PATTERN.match(raw_text):
        raise ValueError(
            f"Không chấp nhận URL hoặc luồng mạng ('{raw_text}'); "
            "Phase 1.3 chỉ chấp nhận tệp video MP4 cục bộ."
        )

    resolved = resolve_project_path(raw_text, project_root=project_root)

    if not resolved.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp video MP4 tại: {resolved}")

    if not resolved.is_file():
        raise ValueError(f"Đường dẫn video không phải tệp hợp lệ: {resolved}")

    if resolved.suffix.lower() != ".mp4":
        raise ValueError(
            f"Phần mở rộng tệp '{resolved.suffix or '<không có>'}' không hợp lệ "
            "(chỉ chấp nhận tệp '.mp4')."
        )

    # Cảnh báo rõ trường hợp tên tệp lỗi phần mở rộng kép `.mp4.mp4`.
    if len(resolved.suffixes) >= 2 and resolved.suffixes[-2].lower() == ".mp4":
        raise ValueError(
            f"Tên tệp có phần mở rộng lặp không hợp lệ ('{resolved.name}'). "
            "Vui lòng xác nhận lại tên tệp với người dùng."
        )

    return resolved


def _decode_fourcc(fourcc_value: float) -> str:
    """Giải mã giá trị FOURCC từ OpenCV thành chuỗi 4 ký tự an toàn."""
    try:
        code = int(fourcc_value)
    except (TypeError, ValueError):
        return ""
    chars = []
    for shift in (0, 8, 16, 24):
        byte_val = (code >> shift) & 0xFF
        if 32 <= byte_val <= 126:
            chars.append(chr(byte_val))
    return "".join(chars)


def _is_valid_fps(raw_fps: float) -> bool:
    """Xác định giá trị FPS metadata từ OpenCV có hữu hạn và nằm trong khoảng hợp lý không."""
    return math.isfinite(raw_fps) and 0.0 < raw_fps <= MAX_VALID_SOURCE_FPS


class MP4VideoSource:
    """Trình đọc tuần tự từng khung hình cho tệp video MP4 cục bộ bằng OpenCV VideoCapture."""

    def __init__(
        self,
        video_path: str | Path,
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        self._path: Path = validate_mp4_source_path(video_path, project_root=project_root)
        self._capture: cv2.VideoCapture | None = None
        self._metadata: VideoMetadata | None = None
        self._frames_read: int = 0
        self._exhausted: bool = False
        self._last_pos_msec: float | None = None

    @property
    def path(self) -> Path:
        """Đường dẫn tuyệt đối tới tệp video MP4 đã xác minh."""
        return self._path

    @property
    def is_open(self) -> bool:
        """Trả về True nếu VideoCapture đang mở và sẵn sàng đọc."""
        return self._capture is not None and bool(self._capture.isOpened())

    @property
    def frames_read(self) -> int:
        """Số lượng khung hình đã đọc thành công trong phiên hiện tại."""
        return self._frames_read

    @property
    def is_exhausted(self) -> bool:
        """Trả về True nếu nguồn video đã đọc đến cuối luồng (EOF)."""
        return self._exhausted

    @property
    def metadata(self) -> VideoMetadata:
        """Trả về metadata của video (chỉ khả dụng sau khi gọi `open()`)."""
        if self._metadata is None:
            raise VideoSourceError("Chưa mở nguồn video; cần gọi `open()` trước khi đọc metadata.")
        return self._metadata

    def open(self) -> VideoMetadata:
        """Mở tệp video MP4 bằng OpenCV và trích xuất metadata ban đầu."""
        if self.is_open and self._metadata is not None:
            return self._metadata

        if self._path.stat().st_size == 0:
            raise EmptyVideoError(f"Tệp video MP4 rỗng (0 byte): {self._path}")

        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            cap.release()
            raise VideoSourceError(
                f"OpenCV không thể mở tệp video MP4 (tệp có thể bị hỏng hoặc codec không hỗ trợ): "
                f"{self._path}"
            )

        raw_width = int(round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)))
        raw_height = int(round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        raw_count = int(round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)))
        fourcc = _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))

        fps_valid = _is_valid_fps(raw_fps)
        fps = raw_fps if fps_valid else None
        frame_count_meta = raw_count if raw_count > 0 else None
        estimated_duration_sec = (
            round(frame_count_meta / fps, 6)
            if (fps is not None and frame_count_meta is not None)
            else None
        )

        self._capture = cap
        self._frames_read = 0
        self._exhausted = False
        self._last_pos_msec = None
        self._metadata = VideoMetadata(
            path=self._path,
            file_size_bytes=self._path.stat().st_size,
            width=max(0, raw_width),
            height=max(0, raw_height),
            fps=fps,
            fps_valid=fps_valid,
            frame_count_meta=frame_count_meta,
            estimated_duration_sec=estimated_duration_sec,
            fourcc=fourcc,
            camera_session_id=f"mp4-{uuid.uuid4().hex[:12]}",
        )
        return self._metadata

    def _resolve_frame_timestamp(
        self, frame_index: int
    ) -> tuple[float | None, TimestampSource, bool]:
        """Xác định timestamp nguồn cho khung hình hiện tại mà không tạo giá trị giả.

        Thứ tự ưu tiên:
        1. `CAP_PROP_POS_MSEC` khả dụng, hữu hạn và không giảm ngược.
        2. Ước tính từ `frame_index / fps` khi FPS metadata hợp lệ (đánh dấu `estimated=True`;
           lưu ý không bảo đảm chính xác tuyệt đối với video tốc độ khung hình biến thiên - VFR).
        3. `None` (`unavailable`) nếu không xác định được.
        """
        assert self._capture is not None
        assert self._metadata is not None

        raw_pos_msec = float(self._capture.get(cv2.CAP_PROP_POS_MSEC))
        pos_valid = math.isfinite(raw_pos_msec) and (
            (frame_index == 0 and raw_pos_msec >= 0.0)
            or (
                frame_index > 0
                and raw_pos_msec > 0.0
                and (self._last_pos_msec is None or raw_pos_msec >= self._last_pos_msec)
            )
        )
        if pos_valid:
            self._last_pos_msec = raw_pos_msec
            return raw_pos_msec / 1000.0, "container_pos_msec", False

        if self._metadata.fps_valid and self._metadata.fps is not None:
            return frame_index / self._metadata.fps, "estimated_from_fps", True

        return None, "unavailable", False

    def read_frame(self) -> VideoFrame | None:
        """Đọc đúng 1 khung hình tiếp theo; trả về None khi chạm cuối video (EOF)."""
        if not self.is_open or self._capture is None:
            raise VideoSourceError("Không thể đọc khung hình khi nguồn video chưa mở hoặc đã đóng.")

        if self._exhausted:
            return None

        ok, frame = self._capture.read()
        if not ok or frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            self._exhausted = True
            return None

        frame_idx = self._frames_read
        source_ts, ts_source, is_estimated = self._resolve_frame_timestamp(frame_idx)
        self._frames_read += 1

        return VideoFrame(
            frame_index=frame_idx,
            image_bgr=frame,
            source_timestamp_sec=source_ts,
            timestamp_source=ts_source,
            timestamp_is_estimated=is_estimated,
        )

    def iter_frames(self, max_frames: int | None = None) -> Iterator[VideoFrame]:
        """Lặp tuần tự qua từng khung hình video (tùy chọn giới hạn `max_frames`)."""
        if max_frames is not None and max_frames <= 0:
            raise ValueError(f"max_frames phải > 0 nếu được chỉ định, nhận được: {max_frames}")

        yielded = 0
        while max_frames is None or yielded < max_frames:
            frame = self.read_frame()
            if frame is None:
                break
            yielded += 1
            yield frame

    def close(self) -> None:
        """Giải phóng hoàn toàn đối tượng OpenCV VideoCapture (an toàn khi gọi nhiều lần)."""
        if self._capture is not None:
            try:
                self._capture.release()
            finally:
                self._capture = None

    def __enter__(self) -> MP4VideoSource:
        """Hỗ trợ context manager tự động mở và giải phóng tài nguyên video."""
        self.open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Đảm bảo giải phóng VideoCapture ngay cả khi xảy ra ngoại lệ."""
        self.close()
