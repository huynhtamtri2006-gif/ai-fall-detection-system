# LỘ TRÌNH PHÁT TRIỂN VÀ TIÊU CHÍ NGHIỆM THU — FALLGUARD AI

*(Cập nhật hoàn thiện tại Phase 0.1 — Chia nhỏ Phase 1 thành 7 bước 1.1–1.7; đồng bộ kỷ luật bảo vệ tập Test ở Phase 3–4 và phương án dự phòng cho Phase 4)*

Tài liệu này hoạch định chi tiết toàn bộ vòng đời dự án từ **Phase 0 đến Phase 7**, tuân thủ chặt chẽ chu trình:
`ANALYZE -> PLAN -> IMPLEMENT -> TEST -> REVIEW -> DOCUMENT -> CHECKPOINT -> WAIT FOR APPROVAL`.

Nguyên tắc xuyên suốt: **Hoàn thành và nghiệm thu từng giai đoạn; không tự động chuyển phase khi chưa có phê duyệt tường minh từ người dùng.**

---

## Tổng quan phân bổ nỗ lực

- **AI, Computer Vision, Dữ liệu, Huấn luyện & Đánh giá (~70%):** Phase 1, Phase 2, Phase 3, Phase 4.
- **Backend, Video Stream, Frontend, Cảnh báo, Kiểm thử hệ thống & Portfolio (~30%):** Phase 5, Phase 6, Phase 7.

---

## PHASE 0 & PHASE 0.1 — KHỞI TẠO, REVIEW VÀ HOÀN THIỆN TÀI LIỆU (Hiện tại)

- **Mục tiêu:** Kiểm tra môi trường chế độ đọc, kiểm kê công cụ, nghiên cứu khoa học, thiết kế kiến trúc/lộ trình (Phase 0) và rà soát hoàn thiện toàn bộ các chi tiết kỹ thuật chuyên sâu trước khi lập trình (Phase 0.1).
- **Sản phẩm bàn giao:** Đủ 15 tệp tài liệu và cấu hình mẫu đồng bộ 100% bằng tiếng Việt; báo cáo kết thúc Phase 0 và Phase 0.1.
- **Tiêu chí nghiệm thu:** Đủ 15 tệp, nội dung nhất quán giữa các tài liệu, tuân thủ tuyệt đối điều kiện dừng (không `.venv`, không `.git`, không code, không tải model/dataset, không đụng 2 dự án cũ).
- **Checkpoint đề xuất (chưa thực hiện Git khi chưa phê duyệt):** `docs: hoàn thiện đặc tả và kiến trúc dự án FallGuard AI`.

---

## PHASE 1 — MÔI TRƯỜNG, NHẬN DIỆN TƯ THẾ VÀ THEO DÕI ĐỐI TƯỢNG (CHIA 7 BƯỚC: 1.1 ĐẾN 1.7)

- **Điều kiện bắt đầu Phase 1:** Người dùng phê duyệt hoàn thành Phase 0.1, chấp thuận danh sách thư viện cài vào `.venv`, tải `yolov8n-pose.pt`, quyết định về Git/GitHub checkpoint, extension/skill và kiểm thử video MP4 trước (chỉ mở webcam ở Phase 1.5 khi có sự cho phép).
- **Nguyên tắc chung Phase 1:** Ưu tiên kiểm thử **video MP4 hợp lệ trước**; chạy **single-pass** `model.track(persist=True, tracker="bytetrack.yaml")`; **không** tự ý để thư viện auto-install phụ thuộc (`YOLO_AUTOINSTALL=False`).

### Phase 1.1 — Thiết lập môi trường cách ly
- **Mục tiêu:** Khởi tạo `.venv` bằng `Python 3.12.10` đúng đường dẫn thực tế, cài đặt bộ phụ thuộc đã đồng bộ và xác minh hoàn toàn sạch xung đột.
- **Nhiệm vụ:**
  - Tạo `.venv` từ đường dẫn Python 3.12.10 thực tế trên máy (`"$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv` trên Windows, hoặc `python3.12 -m venv .venv` trên hệ thống portable khác).
  - Xác minh `sys.executable`, `sys.prefix` và vị trí `pip` thông qua `.venv\Scripts\python.exe -m pip --version`.
  - Cấu hình cache cục bộ cấp tiến trình (`PIP_CACHE_DIR`, `YOLO_CONFIG_DIR`, `TORCH_HOME` trỏ vào `.cache/`) và `YOLO_AUTOINSTALL=False`.
  - Cài theo quy trình hai bước (không dùng `--extra-index-url`): (1) cài `torch` CPU và `torchvision` CPU tương thích từ nguồn chính thức PyTorch và xác minh `+cpu`; (2) cài `ultralytics`, `opencv-python`, `numpy`, `pyyaml`, `pytest`, `ruff` từ PyPI; kiểm tra yêu cầu phụ thuộc tracking thực tế theo phiên bản `ultralytics` (với `ultralytics==8.4.268` hiện chưa cần `lap`/`lapx`, không khái quát cho mọi phiên bản và phải kiểm tra lại nếu thay đổi phiên bản).
  - Kiểm tra `import torch, torchvision, ultralytics, cv2`, kiểm tra device `cpu` và chạy `.venv\Scripts\python.exe -m pip check`.
  - Tạo `requirements.txt` (ghim phiên bản) và `pyproject.toml` (cấu hình Ruff, Pytest).
- **Sản phẩm bàn giao:** `.venv`, `requirements.txt`, `pyproject.toml`, báo cáo xác minh môi trường.
- **Tiêu chí nghiệm thu & Checkpoint:** `sys.executable` đúng `.venv`, `pip check` đạt `PASS` (0 xung đột), không ảnh hưởng Python/Miniconda toàn cục; cập nhật `progress.md`.

### Phase 1.2 — Smoke Test mô hình AI (`YOLOv8n-Pose`)
- **Mục tiêu:** Tải trọng số `yolov8n-pose.pt` (khi được duyệt) vào `models/` và chạy kiểm thử khói (smoke test) xác nhận suy luận Pose hoạt động sạch trên CPU mà không phát sinh auto-install.
- **Nhiệm vụ:**
  - Thiết lập cấu hình giải quyết đường dẫn theo `PROJECT_ROOT` (`configs/default.yaml`).
  - Tải `yolov8n-pose.pt` vào `models/yolov8n-pose.pt`.
  - Chạy script smoke test trên 1 ảnh kiểm thử tổng hợp hoặc mẫu an toàn với `device="cpu"` và `YOLO_AUTOINSTALL=False`, xác nhận cấu trúc 17 keypoints COCO `(x, y, conf)` và bounding box.
- **Sản phẩm bàn giao:** `configs/default.yaml`, `models/yolov8n-pose.pt` (local, gitignored), `scripts/smoke_test_pose.py`, unit test cơ bản cho cấu hình & loader.
- **Tiêu chí nghiệm thu & Checkpoint:** Nạp model thành công từ `models/`, không có lời gọi `pip install` ẩn nào xảy ra, test smoke đạt `PASS`.

### Phase 1.3 — Video Pipeline (Ưu tiên tệp video MP4 trước) — `COMPLETED, PENDING USER ACCEPTANCE`
- **Mục tiêu:** Xây dựng mô-đun đọc nguồn video MP4 cục bộ tuần tự từng khung hình, tích hợp suy luận `YOLOv8n-Pose` trên CPU (nạp 1 lần/phiên, suy luận 1 lần/frame), kiểm tra chất lượng 17 keypoints, cung cấp CLI và quy trình Feature Branch + Draft Pull Request.
- **Nhiệm vụ đã triển khai trên nhánh `feat/phase-1.3-video-pipeline`:**
  - Tách tối thiểu tiện ích Pose dùng chung vào `backend/core/pose_utils.py` (giữ nguyên 100% tương thích với `scripts/smoke_test_pose.py` và 20 bài test Phase 1.2A).
  - Xây dựng `backend/core/video_source.py` (`MP4VideoSource`): chỉ chấp nhận `.mp4` cục bộ (từ chối camera index/URL/RTSP), trích xuất metadata, gán `camera_session_id`, phân tách timestamp container vs ước tính FPS vs không khả dụng, giải phóng `VideoCapture` an toàn.
  - Xây dựng `backend/core/video_pipeline.py` (`VideoPosePipeline`) và CLI `scripts/demo_video.py` (`--video`, `--max-frames`, `--preview`, `--save-output`, `--confidence`, `--imgsz`), mặc định không lưu video và không bật preview, chặn ghi ngoài `results/tmp/` và không vẽ nhãn `NORMAL`/`FALL`.
  - Viết `tests/test_video_source.py` và `tests/test_video_pipeline.py` (tổng **56/56 Pytest PASS**, Ruff/py_compile/pip check = 0) và kiểm thử toàn bộ 2 video MP4 thực tế (`video_test_1.mp4` 196 frame, `video_test_2.mp4` 345 frame) trên CPU.
- **Sản phẩm bàn giao:** `backend/core/pose_utils.py`, `backend/core/video_source.py`, `backend/core/video_pipeline.py`, `scripts/demo_video.py`, `tests/test_video_source.py`, `tests/test_video_pipeline.py`, cập nhật tài liệu & Pull Request `#1` về `main`.

### Phase 1.3A — Hiệu chỉnh chất lượng Pose, False Positive & Bảo mật đường dẫn — `COMPLETED (Đã review -> tiếp nối Phase 1.3A.1)`
- **Mục tiêu:** Khắc phục 5 vấn đề phát hiện khi review độc lập Phase 1.3 trước khi merge PR `#1`: (1) False Positive vùng cây trên Video 02, (2) nhãn `Person #N` gây hiểu nhầm thành Track ID, (3) chồng chéo/cắt mép nhãn và nhiễu skeleton, (4) lỗ hổng resolve đường dẫn trước kiểm tra symlink/junction, và (5) nguy cơ ghi đè video nguồn khác hoặc tệp kết quả cũ.
- **Nhiệm vụ đã triển khai trên nhánh `feat/phase-1.3-video-pipeline` (CHƯA commit/push):**
  - Vá triệt để kiểm tra symlink/junction trên `results/`, `results/tmp/`, `models/`, `.cache/` trước `.resolve()` và cấm mặc định ghi đè tệp đã tồn tại (`FileExistsError` + `os.path.samefile`).
  - Thực nghiệm độc lập 4 ngưỡng person confidence (`0.25`, `0.40`, `0.50`, `0.60`) và cập nhật cấu hình cân bằng `0.40` / `keypoint_confidence_threshold=0.40` kèm `pose_quality` (phân biệt detection thô / đạt chất lượng / thiếu khớp / hình học lỗi, không loại người nằm ngang hay đứng yên).
  - Nâng cấp overlay (`Phat hien #N`, nền tương phản, chống cắt mép, dịch nhãn chống chồng chéo, HUD `Chua co Track ID`), bổ sung kiểm thử hồi quy đạt **62/62 Pytest PASS** và xuất hai video so sánh `video_test_1_phase_1_3a.mp4`, `video_test_2_phase_1_3a.mp4`.

### Phase 1.3A.1 — Hoàn thiện chất lượng Pose, kiểm soát False Positive & Kiểm thử hồi quy — `COMPLETED (Đã review độc lập -> tiếp nối Phase 1.3B.1)`
- **Mục tiêu:** Xử lý triệt để các phát hiện review sau Phase 1.3A: (1) tái hiện và khảo sát nguyên nhân 14 lượt False Positive vùng cây trên Video 02 ở `imgsz=640, conf=0.40`, (2) vá bảo mật symlink/junction cho các thư mục cache con và đường dẫn model trước `.resolve()`, (3) siết đánh giá thiếu `keypoints.conf` (không đánh dấu `sufficient`), đồng nhất biên tọa độ `[0, W) x [0, H)` với logic vẽ và kiểm tra `NaN`/`Inf`/kiểu dữ liệu/giới hạn cho `PoseQualityConfig`, (4) thực nghiệm có kiểm soát `imgsz` (`640/768/960`), (5) làm rõ HUD (`Phat hien tho / Pose du du lieu / Chua co Track ID`) và đồng bộ `scripts/smoke_test_pose.py` với `VideoPosePipeline`.
- **Kết quả đạt được & Review độc lập:** Tổng `77/77` Pytest PASS; đối chiếu độc lập xác nhận 4 video khớp SHA-256, `640` còn `14` frame nhận diện nhầm cây trong khi `768` không thấy khung nhận diện nhầm cây qua kiểm tra video đầu ra (frame `276`: `640` nhận `3` người thật + `1` cây; `768` nhận `6` người thật), nhưng `768` vẫn có trường hợp bỏ sót người ở frame `112`/`304`, một số người ngồi/ở xa chưa được nhận diện và thời gian xử lý Video 02 có `VideoWriter` tăng khoảng `23,4%` (`30,62s -> 37,80s`).

### Phase 1.3B.1 — Chốt cấu hình AI, hoàn thiện tình huống biên và kiểm thử cuối — `COMPLETED, WAITING FOR COMMIT AND PUSH APPROVAL`
- **Mục tiêu:** Hoàn thiện 2 tình huống biên cuối cùng từ review độc lập và chốt cấu hình mặc định tạm thời `imgsz=768` cho pipeline MP4 (giữ `--imgsz 640` làm cấu hình nhẹ đối chiếu khi triển khai webcam) trước bước đồng bộ GitHub.
- **Nhiệm vụ đã triển khai (CHƯA stage/commit/push):**
  - Bổ sung xác thực Boolean nghiêm ngặt (`_require_strict_bool`) cho `runtime.save_outputs`, `visualization.show_bbox`, `visualization.show_skeleton` trong `load_config()`.
  - Siết `validate_approved_model_path()` chỉ cho phép tệp trọng số trực tiếp tại `models/yolov8n-pose.pt` (chặn `models/other/yolov8n-pose.pt` và đường dẫn traversal/alias, giữ bảo vệ symlink/junction trước `.resolve()`).
  - Đồng bộ `imgsz: 768` trong `configs/default.yaml`, `pose_utils.py`, CLI và kiểm thử; đạt **89/89 Pytest PASS**, kiểm chứng headless đủ `196/196` frame Video 01, `345/345` frame Video 02 và xác minh `--imgsz 640` hoạt động bình thường.

### Phase 1.3B.2 — Cập nhật Pull Request #1 & Nghiệm thu Merge — `NOT STARTED`
- **Mục tiêu:** Sau khi người dùng kiểm tra báo cáo Phase 1.3B.1 và gửi Prompt 01.3B.2 riêng biệt, thực hiện stage, commit, push đúng 13 tệp lên nhánh `feat/phase-1.3-video-pipeline`, cập nhật mô tả Pull Request `#1` và chỉ merge vào `main` khi có phê duyệt tường minh.
- **Tiêu chí nghiệm thu & Điểm dừng:** Hoàn tất nghiệm thu Phase 1.3B.2 rồi mới xin phê duyệt chuyển sang **Phase 1.4 (`ByteTrack`)**.

### Phase 1.4 — Pose Estimation & Tracking (Single-Pass `YOLOv8n-Pose` + `ByteTrack`) — `NOT STARTED`
- **Mục tiêu:** Tích hợp một lần suy luận duy nhất mỗi frame bằng `model.track(persist=True, tracker="bytetrack.yaml")`, vẽ overlay trực quan, duy trì `Track ID` tạm thời xuyên suốt video và xử lý toàn bộ tình huống biên của tracker. *(Lưu ý: `ByteTrack` giúp theo dõi chuỗi thời gian nhưng **không bảo đảm loại bỏ mọi False Positive**.)*
- **Nhiệm vụ:**
  - Xây dựng `backend/core/pose_tracker.py` sử dụng `model.track(frame, persist=True, tracker="bytetrack.yaml")` (tuyệt đối không gọi `predict()` rồi `track()` lặp lại) và **kiểm chứng đầy đủ toàn bộ pipeline ByteTrack** với bộ giải tuyến tính tích hợp trong `ultralytics==8.4.268` (dưới chế độ `YOLO_AUTOINSTALL=False`).
  - Triển khai hàm `reset()` để xóa trạng thái tracker khi đổi nguồn video hoặc phiên camera.
  - Xử lý an toàn trường hợp có detection nhưng chưa có `Track ID` (`boxes.id is None`).
  - Xây dựng `backend/core/visualizer.py` vẽ bounding box, 17 keypoints skeleton, `Track ID` tạm thời và chỉ số hiệu năng.
  - Xây dựng script chạy demo trên tệp MP4 (`scripts/run_pose_demo.py`).
- **Sản phẩm bàn giao:** `backend/core/pose_tracker.py`, `backend/core/visualizer.py`, `scripts/run_pose_demo.py`, `tests/test_pose_tracker.py`.
- **Tiêu chí nghiệm thu bắt buộc cho Phase 1.4 (bổ sung từ Phase 1.3A.1):**
  1. Kiểm tra trên **chính Video 02** (`video_test_2.mp4`) đã dùng ở Phase 1.3A.1 (bên cạnh các kịch bản kiểm thử tự động).
  2. **Duy trì `Track ID` ổn định của hai người ban đầu** khi hai người mới đi vào khung hình.
  3. **Cấp `Track ID` mới hợp lệ** cho các người mới xuất hiện mà không làm ghi đè ID đang tồn tại.
  4. **Theo dõi và báo cáo trung thực hiện tượng `ID switch` và mất dấu (`track loss`)** xuyên suốt video.
  5. **Xử lý an toàn các detection chưa được cấp `Track ID`** (`boxes.id is None`) mà không gây crash hay gán nhầm ID.
  6. **Reset tracker sạch sẽ khi đổi video hoặc phiên camera**, tránh rò rỉ ID/trạng thái giữa hai video.
  7. **Khảo sát hành vi xuất hiện chập chờn hoặc kéo dài của False Positive** dưới góc nhìn tracking (ghi nhận trung thực, không tuyên bố ByteTrack tự động diệt sạch mọi False Positive).
  8. **Tuyệt đối không trộn lịch sử tư thế (pose history)** của các người khác nhau khi có nhiều đối tượng, xuất hiện mới hoặc đổi ID.
  9. Toàn bộ unit test/integration test, `ruff` và kiểm tra bảo mật đạt `PASS`; cập nhật `progress.md` và dừng chờ phê duyệt.

### Phase 1.5 — Tích hợp và kiểm thử Webcam (Có điều kiện cho phép)
- **Mục tiêu:** Tích hợp chế độ đọc webcam laptop dùng `time.monotonic()` làm mốc `dt` thực tế và kiểm thử trực tiếp **chỉ khi người dùng cấp quyền mở webcam**.
- **Nhiệm vụ:**
  - Bổ sung nhánh webcam trong `video_source.py` tuân thủ `CAMERA_AUTOSTART=false` (chỉ mở khi người dùng chủ động chạy lệnh/cờ cho phép), tự xử lý lỗi mất kết nối hoặc camera đang bị ứng dụng khác chiếm dụng.
  - Kiểm thử trực tiếp với webcam (nếu người dùng cho phép; nếu chưa cho phép hoặc thiết bị không có camera thì ghi nhận trạng thái `BLOCKED` / `NOT RUN` trung thực và tiếp tục dựa trên MP4).
- **Sản phẩm bàn giao:** Hỗ trợ webcam hoàn chỉnh có xử lý lỗi + biên bản kiểm thử thực tế (hoặc ghi nhận `NOT RUN` nếu chưa mở camera).
- **Tiêu chí nghiệm thu & Checkpoint:** Đóng/mở camera sạch, giải phóng tài nguyên thiết bị (`cap.release()`) chắc chắn trong mọi nhánh lỗi.

### Phase 1.6 — Benchmark & Testing
- **Mục tiêu:** Đo hiệu năng CPU thực tế có tái lập trên laptop i7-1355U và hoàn thiện bộ kiểm thử tự động Phase 1.
- **Nhiệm vụ:**
  - Xây dựng `scripts/benchmark_phase1.py` đo thực tế **Inference Latency** (mean, median, p95 ms/frame), **FPS** (headless và có overlay) trên video MP4 cố định ở các mức `imgsz` / độ phân giải (ví dụ `640×480` và `480×360`).
  - Ghi đầy đủ hồ sơ benchmark (phần cứng, phiên bản `torch`/`ultralytics`, bộ giải tracking thực tế, `yolov8n-pose.pt`, `imgsz`, nguồn video, tham số ByteTrack).
  - Chạy toàn bộ `ruff check`, `ruff format --check` và `pytest`.
- **Sản phẩm bàn giao:** `scripts/benchmark_phase1.py`, báo cáo số liệu benchmark thực tế tại `results/phase1_benchmark.md`.
- **Tiêu chí nghiệm thu & Checkpoint:** Có số liệu thực đo minh bạch (không ước đoán), toàn bộ `ruff` và `pytest` đạt `PASS`.

### Phase 1.7 — Review, Documentation & Checkpoint
- **Mục tiêu:** Rà soát toàn bộ mã nguồn Phase 1, cập nhật tài liệu thực tế (`progress.md`, `README.md`, `docs/ENVIRONMENT.md` nếu cần), chạy checklist Git an toàn và dừng chờ phê duyệt sang Phase 2.
- **Sản phẩm bàn giao:** Báo cáo kết thúc Phase 1, cập nhật `progress.md`, đề xuất commit tiếng Việt (chờ phê duyệt trước khi commit/push).
- **Kiến thức đạt được trong Phase 1:** Cách ly môi trường Python chuẩn kỹ sư, cơ chế single-pass Pose + ByteTrack, quản lý timeline video vs webcam, đo lường và tối ưu hiệu năng CPU.

---

## PHASE 2 — XÂY DỰNG FALL DETECTION ENGINE (LEVEL 1 BASELINE)

- **Mục tiêu:** Xây dựng bộ trích xuất đặc trưng nhân quả theo `dt` thực tế, `TemporalBuffer` có giới hạn, Rule-based Baseline, `State Machine` 5 trạng thái và `Event Manager` theo vòng đời sự kiện (`event_id`).
- **Điều kiện bắt đầu:** Phase 1 nghiệm thu `PASS`.
- **Công việc bắt buộc:**
  - Triển khai `FeatureExtractor`: `Body Angle`, `Bounding Box Aspect Ratio`, `Hip Position` chuẩn hóa, `Vertical Velocity` dùng `dt` thực tế từ timeline nguồn, `Keypoint Confidence`, `Posture Duration`.
  - Triển khai `TemporalBuffer` giới hạn dung lượng theo từng `camera_session_id + track_instance_id` và tự dọn track hết hạn (`track_ttl_sec`).
  - Triển khai `FallStateMachine` 5 trạng thái (`NORMAL`, `SUSPECTED`, `FALL`, `RECOVERY` — chỉ phục hồi tư thế quan sát được, `UNKNOWN`) với đầy đủ quy tắc an toàn: người mới xuất hiện đang nằm khởi tạo `UNKNOWN`; mất `Track ID` không đóng sự kiện đang mở.
  - Triển khai `EventManager` tách biệt `Event Lifecycle` (`OPEN`, `UNRESOLVED_TRACK_LOST`, `POSTURE_RECOVERED`) và `Alert Acknowledgement State`; chống cảnh báo lặp bằng lifecycle + `event_id` (cooldown chỉ là lớp hỗ trợ anti-flapping); đếm riêng `suppressed_alert_count`; không tự động gộp sự kiện hai người khi thiếu bằng chứng.
  - Tham số hóa toàn bộ ngưỡng trong `configs/*.yaml`.
- **Sản phẩm bàn giao:** Các mô-đun `feature_extractor`, `temporal_buffer`, `rule_based_detector`, `state_machine`, `event_manager`, tệp cấu hình YAML và bộ unit test toàn diện cho mọi tình huống biên.
- **Tiêu chí nghiệm thu:** 100% unit test trạng thái, vòng đời sự kiện và đặc trưng đạt `PASS`; không gọi heuristic score là xác suất; chạy tích hợp mượt với pipeline Phase 1.
- **Checkpoint:** Cập nhật `progress.md`, đề xuất commit tiếng Việt, báo cáo Phase 2 và chờ phê duyệt.

---

## PHASE 3 — DATASET, TIỀN XỬ LÝ VÀ ĐÁNH GIÁ BASELINE (TRÊN TRAIN / VALIDATION)

- **Mục tiêu:** Xác minh nguồn tải UR Fall Detection Dataset, tạo Dataset Manifest, thực hiện Group Split trước khi trích xuất đặc trưng, xây dựng bộ đánh giá 3 cấp và đánh giá/hiệu chỉnh Rule-based Baseline trên **Train/Validation** (bảo vệ kín tập Test).
- **Điều kiện bắt đầu:** Phase 2 nghiệm thu `PASS`; người dùng phê duyệt tải UR Fall (nhánh RGB Camera 0 + nhãn).
- **Công việc bắt buộc:**
  - Xác minh trực tiếp các gói RGB Camera 0 thực sự tải được, dung lượng thực tế, schema timestamp, tệp nhãn depth (`urfall-cam0-*.csv`) và kiểm tra độ khớp khung hình depth-RGB; lập `datasets/manifest_urfd.json`.
  - Thực hiện **`sequence-independent split`** (60% Train / 20% Validation / 20% Test, cố định seed) **trước** khi tạo sliding window; khóa kín tập Test.
  - Trích xuất Pose bằng `YOLOv8n-Pose` cùng cấu hình vận hành; tiền xử lý độc lập từng sequence theo nguyên tắc **nhân quả (không dùng frame tương lai)** cho đánh giá realtime.
  - Xây dựng mô-đun đánh giá đủ 3 cấp (`Frame-level`, `Clip-level`, `Event-level` trọng tâm với ghép 1–1 cùng sequence, `TP/FP/FN`, `suppressed_alert_count`, `coverage`, `UNKNOWN rate`, xử lý mẫu số 0, `FA/h` kèm thời lượng ADL, và 3 loại latency).
  - Đánh giá, phân tích lỗi và tinh chỉnh Baseline **chỉ trên Train/Validation**.
- **Rủi ro & Tác nhân chặn:** Liên kết tải trên `fenix.ur.edu.pl` thay đổi hoặc thiếu chuỗi; chênh lệch số khung giữa depth CSV và RGB PNG; tập dữ liệu nhỏ (70 chuỗi) gây phương sai cao.
- **Sản phẩm bàn giao:** Manifest, split JSON, script trích xuất/tiền xử lý, mô-đun đánh giá có unit test chống leakage, báo cáo kết quả Baseline trên Validation tại `results/`.
- **Tiêu chí nghiệm thu:** Unit test khẳng định zero-overlap giữa các split và không có cửa sổ vượt biên; không chạm tập Test; báo cáo phân tích lỗi trung thực.
- **Checkpoint:** Cập nhật `progress.md`, đề xuất commit tiếng Việt, báo cáo Phase 3 và chờ phê duyệt.

---

## PHASE 4 — HUẤN LUYỆN VÀ SO SÁNH MÔ HÌNH AI (NGHIÊN CỨU NÂNG CAO — LEVEL 2 & LEVEL 3)

- **Mục tiêu:** Thực hiện EDA bằng Jupyter Notebook tiếng Việt, huấn luyện và tinh chỉnh mô hình Machine Learning (`Random Forest`, `SVM`) trên Train/Validation bằng Group Cross-Validation, cân nhắc Deep Learning (`LSTM`/`GRU`) nếu đủ điều kiện, **khóa toàn bộ quyết định mô hình/ngưỡng**, sau đó mở tập Test đánh giá tổng kết đúng 1 lần.
- **Điều kiện bắt đầu:** Phase 3 nghiệm thu `PASS`; cài extension `Jupyter` nếu được người dùng phê duyệt.
- **Công việc bắt buộc:**
  - Notebook EDA tiếng Việt (phân phối đặc trưng, tỷ lệ `UNKNOWN`, mất cân bằng lớp, các ca dễ nhầm lẫn).
  - Huấn luyện `Random Forest` và `SVM` trong `sklearn.pipeline.Pipeline` (fit Imputer/Scaler/Feature Selection chỉ trên Train từng fold của `GroupKFold`/`StratifiedGroupKFold`).
  - Đánh giá khách quan tính khả thi của Level 3 (`LSTM`/`GRU`): **không bắt buộc triển khai Deep Learning** nếu cỡ mẫu UR Fall quá nhỏ gây overfit nặng hoặc vượt ràng buộc phần cứng.
  - So sánh công bằng Baseline vs ML (vs DL nếu có) trên **Validation** -> **Khóa mô hình, preprocessing và threshold**.
  - Chạy đánh giá tổng kết **1 lần duy nhất trên tập Test** (tuyệt đối không quay lại tinh chỉnh sau khi xem kết quả Test) và tích hợp mô hình chiến thắng qua giao diện Strategy.
- **Phương án dự phòng nếu Phase 4 bị chặn:** Nếu bị chặn bởi dữ liệu quá nhỏ, vấn đề bản quyền dữ liệu bổ sung hoặc phần cứng, dự án có thể **đề xuất giữ Rule-based Baseline đã khóa**, chạy đánh giá tổng kết một lần trên tập Test và xin phê duyệt của người dùng để chuyển tiếp sang Phase 5.
- **Sản phẩm bàn giao:** Notebooks EDA & huấn luyện trong `notebooks/`, script huấn luyện tái lập trong `scripts/`, báo cáo so sánh thực nghiệm thật (Validation + Test sau khi khóa) trong `results/`.
- **Tiêu chí nghiệm thu:** Không data leakage, không vi phạm kỷ luật tập Test, kết luận trung thực theo số liệu thực đo.
- **Checkpoint:** Cập nhật `progress.md`, đề xuất commit tiếng Việt, báo cáo Phase 4 và chờ phê duyệt.

---

## PHASE 5 — BACKEND FASTAPI, VIDEO STREAM, CƠ SỞ DỮ LIỆU VÀ CẢNH BÁO TELEGRAM

- **Mục tiêu:** Xây dựng tầng Backend chuẩn kiến trúc `Camera -> AI Worker -> Annotated Frames -> Video Stream -> Dashboard`, tách AI inference khỏi FastAPI event loop, lưu metadata vào SQLite và gửi cảnh báo Telegram an toàn.
- **Điều kiện bắt đầu:** Phase 4 hoàn tất (hoặc Baseline đã khóa & nghiệm thu Test theo phương án dự phòng được duyệt).
- **Công việc bắt buộc:**
  - Chạy duy nhất **1 AI Worker độc lập** cho mỗi nguồn video (không tạo model riêng theo từng client), xuất `Annotated Frames` qua **Bounded Buffer** ra endpoint Video Stream (MJPEG hoặc giao thức chốt chính thức ở Phase 5).
  - Xây dựng REST API (`/api/health`, `/api/events`, `/api/events/{id}/ack`, `/api/stats`, `/api/config`, `/api/stream/...`) kiểm tra đầu vào bằng Pydantic; giải quyết đường dẫn theo `PROJECT_ROOT`.
  - Xây dựng WebSocket endpoint (có kiểm tra `Origin` theo `WS_ALLOWED_ORIGINS`) ưu tiên đẩy trạng thái, hiệu năng và metadata sự kiện JSON.
  - Thiết kế SQLite (`data/fallguard.db`, gitignored cả `-wal`/`-shm`/`-journal`) lưu metadata sự kiện, vòng đời sự kiện và trạng thái tiếp nhận nghiệp vụ; bắt và báo lỗi DB trung thực (không báo lưu thành công giả); hỗ trợ chính sách dọn/xóa dữ liệu sự kiện cục bộ.
  - Tích hợp `TelegramNotificationService` bất đồng bộ (tắt mặc định `TELEGRAM_ENABLED=false`, không gửi ảnh mặc định, redact secrets trong log/URL/lỗi API, cô lập lỗi mạng khỏi AI Worker).
  - Đảm bảo `CAMERA_AUTOSTART=false` khi khởi động backend.
- **Sản phẩm bàn giao:** `backend/app/`, `backend/db/`, integration tests (`TestClient`, WebSocket test, mock Telegram, giả lập lỗi DB).
- **Tiêu chí nghiệm thu:** Backend ổn định tại `127.0.0.1:8000`, Bounded Buffer không rò rỉ RAM, integration tests và `ruff` đạt `PASS`.
- **Checkpoint:** Cập nhật `progress.md`, đề xuất commit tiếng Việt, báo cáo Phase 5 và chờ phê duyệt.

---

## PHASE 6 — GIAO DIỆN WEB DASHBOARD (REACT + TYPESCRIPT + VITE)

- **Mục tiêu:** Xây dựng Web Dashboard tiếng Việt kết nối đồng thời tới Video Stream, REST API và WebSocket của Backend.
- **Điều kiện bắt đầu:** Phase 5 nghiệm thu `PASS`; kiểm tra tương thích gói React/Vite với Node.js `v26.15.1`.
- **Công việc bắt buộc:**
  - Khởi tạo `frontend/` (React + TypeScript + Vite + ESLint + Prettier).
  - Xây dựng 4 màn hình tiếng Việt:
    1. **Giám sát trực tiếp (Live Monitoring):** Video Stream trực tiếp từ AI Worker dùng chung, badge trạng thái AI & Event Lifecycle, chỉ số FPS/latency thực đo, nút bắt đầu/dừng nguồn có xác nhận rõ ràng.
    2. **Lịch sử sự kiện (Event History):** Bảng sự kiện từ SQLite, lọc theo trạng thái, thao tác xác nhận tiếp nhận (`ACKNOWLEDGED` / `RESOLVED` / `FALSE_ALARM`) và quản lý xóa sự kiện cục bộ.
    3. **Thống kê & Hiệu năng (Analytics):** Biểu đồ sự kiện, coverage/UNKNOWN rate và hiệu năng AI theo thời gian.
    4. **Cấu hình hệ thống (Settings):** Xem/điều chỉnh ngưỡng được phép; hiển thị trạng thái Telegram mà không lộ token.
  - Kiểm thử giao tiếp thật trên trình duyệt (ưu tiên công cụ tích hợp sẵn của Antigravity).
- **Sản phẩm bàn giao:** Mã nguồn `frontend/`, build sạch, ảnh chụp màn hình sạch không chứa thông tin riêng tư.
- **Tiêu chí nghiệm thu:** `npm run lint`, `tsc --noEmit`, `npm run build` và kiểm thử giao tiếp Backend–Frontend đạt `PASS`.
- **Checkpoint:** Cập nhật `progress.md`, đề xuất commit tiếng Việt, báo cáo Phase 6 và chờ phê duyệt.

---

## PHASE 7 — KIỂM THỬ TOÀN HỆ THỐNG, BẢO MẬT, GITHUB VÀ HOÀN THIỆN PORTFOLIO

- **Mục tiêu:** Kiểm thử hồi quy và đầu-cuối (E2E), kiểm toán bảo mật & giấy phép từng thành phần, thiết lập GitHub Actions CI, hoàn thiện tài liệu portable & portfolio trên GitHub.
- **Điều kiện bắt đầu:** Phase 6 nghiệm thu `PASS`.
- **Công việc bắt buộc:**
  - Code review, chạy trọn bộ unit/integration/regression/E2E tests (MP4 -> AI Worker -> Video Stream + SQLite + WebSocket + Dashboard + Telegram mock).
  - Kiểm toán bảo mật theo `SECURITY_PRIVACY.md` (quét secrets, kiểm tra nội dung Jupyter Notebook & screenshot không lộ đường dẫn tuyệt đối/username/ảnh cá nhân).
  - Rà soát tuân thủ giấy phép cho từng dependency, model weights, dataset và artifacts (đã xem xét `AGPL-3.0` từ trước lần công khai đầu tiên).
  - Tạo `.github/workflows/ci.yml` (lint + pytest + frontend build check).
  - Hoàn thiện `README.md` tiếng Việt chuẩn portfolio với hướng dẫn cài đặt portable, số liệu thực nghiệm thật, hạn chế và hướng phát triển; chuẩn bị Release notes `v1.0.0` tiếng Việt.
- **Tiêu chí nghiệm thu:** Toàn bộ test & CI xanh (`PASS`), không rò rỉ secrets hay dữ liệu cá nhân, tài liệu đồng bộ 100% tiếng Việt.
- **Checkpoint cuối dự án:** Cập nhật `progress.md`, báo cáo tổng kết toàn dự án và bàn giao.
