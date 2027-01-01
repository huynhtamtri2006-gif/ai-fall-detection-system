# THEO DÕI TIẾN ĐỘ DỰ ÁN — FALLGUARD AI (`progress.md`)

- **Cập nhật lần cuối:** 01/01/2027
- **Workspace:** `<PROJECT_ROOT>` (thư mục gốc độc lập của dự án `ai-fall-detection-system`)
- **Repository GitHub:** `https://github.com/huynhtamtri2006-gif/ai-fall-detection-system` (Chế độ: `Public`)
- **Nhánh chính:** `main`
- **Checkpoint GitHub gần nhất trên `main`:** `190b7fa` (`190b7fa9ca8234640dba0ce0b313fc9340f5677c` — `feat: hoàn thiện kiểm thử YOLOv8n-Pose và áp dụng giấy phép AGPL-3.0`, Checkpoint 03 đã xác minh đồng bộ 100%, tổng `3` commit trên `main`)
- **Nhánh làm việc hiện tại:** `feat/phase-1.3-video-pipeline` (HEAD gần nhất đã push: `de5aa83`; Pull Request `#1` đang `OPEN`, chưa merge — ghi nhận `isDraft: false` trên GitHub)
- **Giai đoạn hiện tại:** `Phase 1.3B.2 — Commit, push lên nhánh feat/phase-1.3-video-pipeline và cập nhật Pull Request #1`
- **Trạng thái hiện hành:** `Phase 1.3B.1 ACCEPTED — Đang thực hiện commit, push và cập nhật PR #1 theo phê duyệt của người dùng` (**89/89 Pytest PASS**, `ruff check`/`ruff format --check`/`py_compile`/`pip check`/smoke test CPU/kiểm chứng 2 video đều `PASS`; đúng `13` tệp được duyệt; **Merge Pull Request `#1` vào `main` CHƯA được phê duyệt; Phase 1.4 CHƯA bắt đầu**).
- **Bước kế tiếp sau khi hoàn tất Phase 1.3B.2:** Dừng chờ người dùng kiểm tra GitHub và gửi **Prompt 01.3C** riêng biệt để quyết định nghiệm thu và merge Pull Request `#1`.

---

## 1. Trạng thái các giai đoạn

| Giai đoạn | Nội dung chính | Trạng thái |
| :--- | :--- | :---: |
| **Phase 0 & 0.1** | Khởi tạo, kiểm tra môi trường, nghiên cứu, review & hoàn thiện 15 tệp nền | `COMPLETED` |
| **Bước 00.2 & 00.3** | Hiệu chỉnh kỹ thuật, Git identity cục bộ, commit & push Checkpoint 01 (`bc2d0b8`) | `COMPLETED (VERIFIED)` |
| **Phase 1.1 & 1.1A** | Thiết lập `.venv` Python 3.12.10 CPU-first, smoke test môi trường & review dependency | `COMPLETED (ACCEPTED)` |
| **Bước 01.1B** | Đồng bộ GitHub Checkpoint 02 (`2371fe1`) | `COMPLETED (VERIFIED)` |
| **Phase 1.2** | Tải `yolov8n-pose.pt`, tạo `configs/default.yaml`, viết `scripts/smoke_test_pose.py`, chạy Test A/B & kiểm tra chất lượng mã | `COMPLETED (ACCEPTED)` |
| **Phase 1.2A** | Hiệu chỉnh kiểm tra shape/confidence/Test A-B/`YOLO_AUTOINSTALL`/`--save-output`/CLI và bổ sung edge case tests (20/20 Pytest PASS) | `COMPLETED (ACCEPTED)` |
| **Bước 01.2B** | Thiết lập giấy phép `AGPL-3.0-only` (`LICENSE`), `docs/THIRD_PARTY_NOTICES.md`, đồng bộ tài liệu & đồng bộ GitHub Checkpoint 03 (`190b7fa`) | `COMPLETED (VERIFIED)` |
| **Phase 1.3** | Xây dựng pipeline xử lý video MP4 cục bộ bằng OpenCV + YOLOv8n-Pose CPU (`de5aa83`, PR `#1`) | `COMPLETED — Đã review phát hiện 5 vấn đề cần hiệu chỉnh` |
| **Phase 1.3A** | Hiệu chỉnh bảo mật đường dẫn (symlink/junction/chống ghi đè), thực nghiệm 4 ngưỡng confidence, kiểm soát chất lượng Pose & cải thiện overlay (`62/62` Pytest PASS) | `COMPLETED — Đã review & tiếp tục hiệu chỉnh tại Phase 1.3A.1` |
| **Phase 1.3A.1** | Vá bảo mật symlink/junction cho thư mục cache con & đường dẫn model, siết đánh giá `PoseQualityConfig`/thiếu `keypoints.conf`/biên tọa độ, đồng bộ smoke test & CLI, khảo sát `imgsz` (`640/768/960`), nâng cấp HUD chống hiểu nhầm & bổ sung kiểm thử hồi quy (`77/77` Pytest PASS) | `COMPLETED (Đã review độc lập -> tiếp nối Phase 1.3B.1)` |
| **Phase 1.3B.1** | Vá xác thực Boolean nghiêm ngặt trong `load_config()`, giới hạn chính xác đường dẫn `models/yolov8n-pose.pt` (chặn `models/other/yolov8n-pose.pt`), chốt mặc định tạm thời `imgsz=768` cho MP4 (giữ `--imgsz 640` đối chiếu), kiểm thử hồi quy (`89/89` Pytest PASS) & kiểm chứng headless 2 video | `COMPLETED (ACCEPTED)` |
| **Phase 1.3B.2** | Stage, commit, push đúng 13 tệp lên nhánh `feat/phase-1.3-video-pipeline` và cập nhật Pull Request `#1` (chưa merge vào `main`) | `IN PROGRESS (APPROVED FOR COMMIT & PUSH)` |
| **Phase 1.3C** | Nghiệm thu Pull Request `#1` và quyết định merge vào `main` | `NOT STARTED` |
| **Phase 1.4** | Tích hợp Pose Estimation & Tracking (`ByteTrack`) single-pass | `NOT STARTED` |

---

## 2. Kết quả chi tiết từng Task Phase 1.2 (1.2.1 – 1.2.7)

- **Task 1.2.1 (Kiểm tra môi trường):** `PASS` — Đúng workspace, nhánh `main`, HEAD `2371fe177a1dcc03b2cc1a1337347456227f707a`, working tree sạch trước phát triển, Python `3.12.10` trong `.venv`, `torch 2.16.0+cpu` (`cuda=None`), `torchvision 0.29.2+cpu`, `ultralytics 8.4.268`, `YOLO_AUTOINSTALL=False`, `USER_CONFIG_DIR` trong `.cache/ultralytics/Ultralytics`, `pip check` thoát mã `0`.
- **Task 1.2.2 (Tải `yolov8n-pose.pt`):** `PASS` — Tải duy nhất `yolov8n-pose.pt` từ GitHub Releases chính thức của Ultralytics (`ultralytics/assets`, tag `v8.4.0`, phát hành `2026-01-13T22:56:46Z`, URL `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-pose.pt`) lưu tại `models/yolov8n-pose.pt` (gitignored).
  - Dung lượng: `6,832,633 bytes` (`6.52 MB`) — khớp tuyệt đối `official_asset_size_bytes`.
  - SHA-256: `c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212` — khớp tuyệt đối `digest` chính thức từ GitHub Releases API (`sha256_matches_official_github_digest: True`).
  - Xác minh nạp model: `task='pose'`, `names={0: 'person'}`, `kpt_shape=[17, 3]`; giấy phép sơ bộ `AGPL-3.0` (theo Ultralytics).
- **Task 1.2.3 (Cấu hình YAML):** `PASS` — Tạo `configs/default.yaml` với đường dẫn tương đối theo `PROJECT_ROOT` (`model.path: models/yolov8n-pose.pt`, `device: cpu`, `imgsz: 640`, `confidence: 0.25`, `expected_keypoints: 17`, `visualization`, `runtime.save_outputs: false`); không khai báo ngưỡng té ngã.
- **Task 1.2.4 (Script smoke test):** `PASS` — Tạo `scripts/smoke_test_pose.py` (type hints, `pathlib`, `yaml.safe_load`, thứ tự ưu tiên cấu hình, kiểm tra tồn tại model trước khi nạp, 1 lượt suy luận CPU/ảnh, `save=False`, xử lý an toàn 0 người và thiếu keypoints/conf).
- **Task 1.2.5 & 1.2.6 (Test A & Test B + Xác minh 17 keypoints):** `PASS`
  - **Test A (ảnh giả lập NumPy `480×640×3` không có người):** `0` đối tượng, không lỗi truy cập keypoints, không sinh cảnh báo té ngã; thời gian suy luận thử CPU: `132.07 ms` (lần chạy lạnh đầu tiên: `268.44 ms` — chỉ là smoke test, không phải benchmark FPS).
  - **Test B (ảnh tĩnh chính thức đi kèm gói Ultralytics `bus.jpg`, `1080×810×3`):** Phát hiện `4` đối tượng người (`conf`: `0.8908`, `0.8801`, `0.8732`, `0.4126`), cả 4/4 đối tượng đều có đủ `17` keypoints (`keypoints_match_boxes=True`, `all_bbox_finite=True`, `all_keypoints_finite=True`, `keypoint_conf_present=True`, số khớp >= ngưỡng vẽ lần lượt `17`, `12`, `17`, `4`); thời gian suy luận thử CPU: `70.28 ms` (lần chạy đầu: `66.22 ms`). Đã lưu và kiểm tra trực quan ảnh minh họa tại `results/tmp/smoke_test_pose_bus.jpg` (358.79 KB, gitignored).
- **Task 1.2.7 (Chất lượng mã & kiểm thử):** `PASS`
  - Phát hiện và sửa gọn 20 cảnh báo Ruff ban đầu (`E501`, `B023`, `I001`) trên `scripts/smoke_test_pose.py` và `tests/test_smoke_test_pose.py`.
  - Kết quả sau hiệu chỉnh: `ruff check` = `All checks passed!` (`0`), `ruff format --check` = `2 files already formatted` (`0`), `py_compile` = `0`, `pytest -m "not integration"` (4 config + 4 unit tests) = `8 passed`, `pytest -m "integration"` (1 model thật) = `1 passed`, `pip check` = `No broken requirements found.` (`0`), không tạo thư mục `runs/`.

- **Phase 1.2A (Hiệu chỉnh tình huống biên & bảo mật đường dẫn):** `PASS`
  - **Hiệu chỉnh `inspect_pose_result`:** Kiểm tra shape chặt `(N, 4)`, `(N,)`, `(N, 17, 2)`, `(N, 17)` trước mọi truy cập (chặn `IndexError` trên mảng vô hướng/sai chiều, không tạo bbox giả `(0,0,0,0)`), kiểm tra hữu hạn và khoảng `[0.0, 1.0]` cho cả object confidence lẫn keypoints confidence, tách rõ `valid_coordinate_keypoints_count` và `confident_keypoints_count` (`None` khi thiếu `keypoints.conf`).
  - **Hiệu chỉnh tiêu chí Test A / Test B / Skip:** Test A chỉ `PASS` khi hợp lệ và `person_count == 0` (bổ sung cả vào integration test); Test B không có ảnh báo `NOT RUN` và trả mã thoát khác 0; bỏ qua cả Test A & B trả mã thoát khác 0; báo cáo tách biệt trạng thái từng bài (`PASS`/`FAIL`/`SKIPPED`/`NOT RUN`).
  - **Siết `YOLO_AUTOINSTALL` & Cache:** Thay `setdefault` bằng `configure_process_environment()` — dừng với `RuntimeError` nếu phát hiện `YOLO_AUTOINSTALL` khác `False`/`0`, và ép cache (`YOLO_CONFIG_DIR`, `TORCH_HOME`) nằm trong `.cache/` cấp tiến trình.
  - **Bảo vệ đường dẫn `--save-output` & Model Allowlist:** Chỉ cho phép lưu ảnh trong `results/tmp/` (chặn traversal `..`, symlink thoát thư mục, đường dẫn ngoài workspace và ghi đè ảnh đầu vào), đồng bộ `runtime.save_outputs` với `--save-output`, và chặn nạp trọng số ngoài `models/yolov8n-pose.pt`.
  - **Đồng bộ CLI parser:** Bổ sung `--model-path`, `--device`, `--imgsz`, `--confidence` vào `parse_args()` và truyền vào `load_config()`.
  - **Kiểm thử hồi quy Phase 1.2A:** Tổng **20/20 bài Pytest PASS** (`19` Config/Security/Edge-Case Unit tests + `1` Real CPU Model Integration test, `0` failed, `0` skipped); `ruff check` = 0, `ruff format --check` = 0, `py_compile` = 0, `pip check` = 0; smoke test thực tế đạt Test A `PASS` (0 người, ~132 ms) và Test B `PASS` (4 người × 17 keypoints, ~70 ms).

- **Phase 1.3 (Pipeline xử lý video MP4 với YOLOv8n-Pose trên CPU — nhánh `feat/phase-1.3-video-pipeline`):** `COMPLETED — PENDING USER ACCEPTANCE`
  - **TASK 01–03 (Khôi phục Checkpoint 03, kiểm tra 2 video MP4 & tạo Feature Branch):** `PASS` — Xác minh `main` trùng `190b7fa`, `.venv` Python 3.12.10 (38 gói, `pip check` = 0), SHA-256 `models/yolov8n-pose.pt` khớp tuyệt đối; xác minh `video_test_1.mp4` (`2.44 MB`, `1280×720`, `25.000 FPS`, `196` frame) và `video_test_2.mp4` (`4.29 MB`, `1280×720`, `29.970 FPS`, `345` frame) đọc liên tục 100% và được `.gitignore` bảo vệ; tạo nhánh `feat/phase-1.3-video-pipeline`.
  - **TASK 04–06 (Module Video Source, Video Pipeline & CLI):** `PASS` — Tách tối thiểu tiện ích Pose dùng chung vào `backend/core/pose_utils.py` (bổ sung kiểm tra junction/symlink và `validate_video_output_path`), giữ 100% tương thích cho `scripts/smoke_test_pose.py`; xây dựng `backend/core/video_source.py` (chỉ nhận `.mp4` cục bộ, chặn camera index/URL/RTSP, phân tách timestamp container/ước tính FPS/không khả dụng, giải phóng `VideoCapture`), `backend/core/video_pipeline.py` (nạp model 1 lần/phiên, suy luận 1 lần/frame trên CPU, kiểm tra 17 keypoints/NaN/Inf/khoảng confidence, O(1) bộ nhớ, overlay không gán nhãn `NORMAL`/`FALL`, `VideoWriter` tùy chọn chỉ trong `results/tmp/`), và CLI `scripts/demo_video.py`.
  - **TASK 07 & 09 (Kiểm thử tự động & Chất lượng mã):** `PASS` — Tổng **56/56 bài Pytest PASS** (`20` bài hồi quy Phase 1.2A + `36` bài mới trong `tests/test_video_source.py` và `tests/test_video_pipeline.py`, `0` failed, `0` skipped); `ruff check` = 0, `ruff format --check` = 0, `py_compile` = 0, `pip check` = 0; kiểm thử hồi quy `scripts/smoke_test_pose.py` đạt Test A `PASS` (0 người) & Test B `PASS` (4 người × 17 keypoints).
  - **TASK 08 (Kiểm thử hai video MP4 thực tế — Chạy toàn bộ khung hình trên CPU, headless + lưu video chú thích):** `PASS` (GUI `--preview`: `NOT RUN`)
    - **Video 01 (`results/tmp/video_test_1.mp4`):** `196/196` frame đọc/suy luận/cấu trúc hợp lệ (`196` frame có người, `0` frame không người, tối đa `1` người/frame, tổng `196` lượt phát hiện — không phải số người duy nhất, `196/196` đủ 17 keypoints, trung bình `17.00/17` tọa độ hợp lệ và `11.17/17` keypoints đạt ngưỡng conf `0.25`, `196/196` timestamp container, suy luận CPU TB `99.76 ms/frame`, tổng thời gian xử lý `23.59s`, `0` lỗi). Video chú thích: `results/tmp/video_test_1_annotated.mp4` (`4.13 MB`, gitignored).
    - **Video 02 (`results/tmp/video_test_2.mp4`):** `345/345` frame đọc/suy luận/cấu trúc hợp lệ (`345` frame có người, `0` frame không người, tối đa `8` người/frame, tổng `1.305` lượt phát hiện — không phải số người duy nhất, `1.305/1.305` đủ 17 keypoints, trung bình `17.00/17` tọa độ hợp lệ và `13.37/17` keypoints đạt ngưỡng conf `0.25`, `345/345` timestamp container, suy luận CPU TB `71.20 ms/frame`, tổng thời gian xử lý `31.23s`, `0` lỗi). Video chú thích: `results/tmp/video_test_2_annotated.mp4` (`12.60 MB`, gitignored).

- **Phase 1.3A (Hiệu chỉnh chất lượng nhận diện Pose, False Positive và bảo mật đường dẫn — CHƯA commit/push):** `COMPLETED — PENDING USER ACCEPTANCE`
  - **TASK 01–02 (Xác minh Checkpoint & Phân tích False Positive Video 02):** `PASS` — Xác minh `feat/phase-1.3-video-pipeline` tại `de5aa83`, `main` tại `190b7fa`, PR `#1` `OPEN` chưa merge (ghi nhận `isDraft: false` trên GitHub); lưu SHA-256 hai video nguồn. Tái hiện đầy đủ `29` lượt False Positive vùng cây bên trái trên đoạn frame `255–320` (`38` lượt toàn video) với confidence `0.250–0.521` (kèm `11–14` keypoints ảo, chứng minh đủ 17 keypoints không đồng nghĩa nhận diện đúng người) và xác minh lỗi nhãn chồng chéo, bị cắt ở mép phải.
  - **TASK 03 (Khắc phục bảo mật đường dẫn & chống ghi đè):** `PASS` — Kiểm tra symlink/Windows junction trên toàn bộ chuỗi thư mục (`results/`, `results/tmp/`, `models/`, `.cache/` và từng thành phần đích) **trước** khi gọi `.resolve()`, xác minh đích nằm trong cả workspace lẫn thư mục cho phép; mặc định cấm ghi đè bất kỳ tệp nào đã tồn tại (`FileExistsError`, kiểm tra thêm `os.path.samefile`) để bảo vệ video đầu vào, mọi video nguồn khác và các tệp kết quả cũ.
  - **TASK 04–05 (Thực nghiệm 4 ngưỡng confidence & kiểm soát chất lượng Pose):** `PASS` — Chạy độc lập 4 ngưỡng (`0.25`, `0.40`, `0.50`, `0.60`) trên cả 2 video phát triển (không phải tập Test độc lập): Video 01 giữ `196/196` ở cả 4 ngưỡng; Video 02 giảm FP vùng cây toàn video từ `38` (`0.25`) -> `14` (`0.40`, `-63,2%`, hết hoàn toàn 2 box chồng trên cây và xóa sạch `4/7` frame mục tiêu `270, 284, 292, 310`) -> `2` (`0.50`) -> `0` (`0.60`, nhưng mất toàn bộ người trung cảnh và hậu cảnh). Chọn cấu hình vận hành cân bằng `model.confidence=0.40`, `visualization.keypoint_confidence_threshold=0.40` (giữ được `4/4` người trên `bus.jpg`, `100%` Video 01, `100%` tiền cảnh và phần lớn trung cảnh Video 02). Bổ sung `PoseQualityConfig` phân biệt rõ detection thô / đạt chất lượng (`sufficient`) / thiếu khớp (`low_quality`) / hình học lỗi (`invalid_geometry`) mà **không** loại bỏ người nằm ngang hay bất động.
  - **TASK 06 (Cải thiện hiển thị overlay):** `PASS` — Đổi nhãn thành `Phat hien #N (conf)` + HUD `Chua co Track ID`, thêm nền tối tương phản, dịch vị trí chống chồng chéo và giữ gọn trong khung ảnh, độ dày nét thích ứng theo kích thước người, chỉ vẽ điểm/xương hợp lệ trong phạm vi ảnh và không sửa ảnh đầu vào in-place.
  - **TASK 07–08 (Kiểm thử hồi quy & chạy lại 2 video):** `PASS` — Tổng **62/62 bài Pytest PASS** (`56` bài cũ + `6` bộ kiểm thử Phase 1.3A mới, `0` failed, `0` skipped; đồng bộ `test_load_default_yaml` theo ngưỡng `0.40`), `ruff check`/`ruff format --check`/`py_compile`/`pip check`/smoke test ảnh tĩnh đều `PASS`. Xuất hai video mới `results/tmp/video_test_1_phase_1_3a.mp4` (`196/196` frame, `13.19s`) và `results/tmp/video_test_2_phase_1_3a.mp4` (`345/345` frame, `1.033` lượt thô / `1.006` đạt chất lượng / `27` thiếu khớp, `30.18s`); kiểm tra trực quan đầy đủ 7 frame `270, 275, 284, 292, 304, 308, 310`; SHA-256 hai video nguồn và hai video baseline Phase 1.3 giữ nguyên 100%.

- **Phase 1.3A.1 (Hoàn thiện chất lượng Pose, kiểm soát False Positive và kiểm thử hồi quy — CHƯA commit/push):** `COMPLETED — PENDING USER ACCEPTANCE`
  - **TASK 01 (Xác minh môi trường, checkpoint & 6 video hiện có):** `PASS` — Xác minh Git root, nhánh `feat/phase-1.3-video-pipeline` tại `de5aa83`, `main` tại `190b7fa`, PR `#1` `OPEN` chưa merge (`isDraft: false`), 11 tệp Phase 1.3A cục bộ được bảo toàn, `.venv` Python `3.12.10` (`torch 2.16.0+cpu`, `cuda=None`, `ultralytics 8.4.268`, 38 gói, `pip check` = 0, `YOLO_AUTOINSTALL=False`), SHA-256 `models/yolov8n-pose.pt` khớp tuyệt đối và ghi nhận đầy đủ SHA-256 của cả 6 video cũ.
  - **TASK 02 (Tái hiện và phân tích False Positive vùng cây ở Video 02):** `PASS` — Kiểm chứng lại toàn bộ `345` frame Video 02 ở baseline (`imgsz=640, conf=0.40, kpt_conf=0.40`), tái hiện đúng **14 lượt False Positive vùng cây trên 14 frame** (`272–279` và `303–308`, toàn bộ nằm trong đoạn `255–320`), cụ thể: frame `270/284/292/310` không có FP cây; frame `275` (`0.521`, 12/17 khớp đạt ngưỡng, 6 khớp cốt lõi); frame `276` (`0.458`, khiến HUD Phase 1.3A hiển thị `Phat hien: 4 (dat chuan: 4)` dù 1 đối tượng là cây); frame `304` (`0.520`, 13/17 khớp); frame `308` (`0.429`, 11/17 khớp). Nguyên nhân: `YOLOv8n-Pose` đơn khung ở độ phân giải thu nhỏ `640` sinh cả box lẫn khung xương giả hợp lý về mặt kỹ thuật trên thân cây tối màu; chất lượng dữ liệu Pose kỹ thuật **không** đồng nghĩa đối tượng thực sự là người.
  - **TASK 03 & TASK 04 (Vá bảo mật cache/model & siết kiểm soát chất lượng Pose trong `backend/core/pose_utils.py`):** `PASS`
    - Vá `configure_process_environment()` kiểm tra symlink/junction cho `.cache/`, `.cache/ultralytics/`, `.cache/torch/` **trước** khi gọi `.resolve()`, không bao giờ fallback sang thư mục cache không an toàn và báo lỗi ngay nếu biến môi trường ghi đè trỏ qua symlink/junction.
    - Bổ sung `join_project_path()` trong `load_config()` để giữ đường dẫn tương đối thô chưa resolve, giúp `validate_approved_model_path()` kiểm tra đúng tên tệp allowlist `models/yolov8n-pose.pt` và chặn symlink/junction/alias **trước** khi resolve.
    - Sửa đánh giá thiếu `keypoints.conf`: khi `keypoints.conf is None`, giữ `confident_keypoints_count=None` và `core_confident_keypoints_count=None`, luôn phân loại `low_quality` (tuyệt đối không gán `sufficient`), vẫn giữ raw detection để không làm mất người thật.
    - Đồng nhất kiểm tra biên tọa độ `[0, width) x [0, height)` giữa `_evaluate_detection_quality` và `_is_keypoint_drawable`, bổ sung `_round_point_clamped()` chống làm tròn vượt biên pixel (`639.7 -> 639`).
    - Siết `PoseQualityConfig.__post_init__()` kiểm tra `NaN`, `Inf`, `bool`, kiểu dữ liệu và giới hạn hợp lệ (`min_confident_keypoints` trong `[0, 17]`, `min_core_keypoints` trong `[0, 7]` và `<= min_confident_keypoints`, `min_bbox_width/height > 0`, `expected_keypoints == 17`). Đồng bộ giá trị mặc định trong mã nguồn (`DEFAULT_PERSON_CONFIDENCE = 0.40`, `DEFAULT_KEYPOINT_CONFIDENCE = 0.40`) với `configs/default.yaml`. Giữ nguyên bảo vệ người nằm ngang, bất động, ngồi hoặc bị che khuất một phần.
  - **TASK 05 (Thực nghiệm có kiểm soát `imgsz=640 / 768 / 960` tại `conf=0.40, kpt_conf=0.40`):** `PASS`
    - **`imgsz=640` (Baseline giữ nguyên trong `configs/default.yaml`):** `bus.jpg`: `4` người (`3` sufficient, `1` low_q); Video 01: `196/196` (`0` low_q); Video 02: `1.033` raw (`990` suff, `43` low_q), **`14` lượt FP vùng cây (`14` frame)**, trên 8 frame mục tiêu giữ `2/2` tiền cảnh (8/8), `1/2` trung cảnh (7/8, mất tại f308), xa phải chỉ `1` tại f304 (`70.02 ms/frame`, `30.62s` kèm VideoWriter).
    - **`imgsz=768` (Ứng viên thử nghiệm tối ưu nhất):** `bus.jpg`: giữ nguyên `4` người (`3` suff, `1` low_q); Video 01: `196/196` (`0` low_q); Video 02: **`0` lượt FP vùng cây trên toàn bộ 345 frame (`14 -> 0`, giảm 100%)**, `1.172` raw (`1.117` suff, `55` low_q), trên 8 frame mục tiêu giữ `2/2` tiền cảnh (8/8), nâng trung cảnh lên `2/2` (8/8), phát hiện thêm `1–2` người xa bên phải ở 6/8 frame (`90.68 ms/frame`, `37.80s` kèm VideoWriter — chỉ tăng `+7.18s` so với `640`).
    - **`imgsz=960` (Không đạt tiêu chí chọn):** Xóa sạch `0` FP cây và tăng raw Video 02 lên `1.405`, nhưng làm suy giảm `bus.jpg` (`4 -> 3` người) và tạo `3` lượt nhiễu `low_q` thừa trên Video 01 (`199` raw thay vì `196`, `229.45 ms/frame`).
    - **Tuân thủ nguyên tắc cấu hình:** Giữ nguyên `configs/default.yaml` ở `imgsz: 640`, `confidence: 0.40`, `keypoint_confidence_threshold: 0.40`; không tự ý thay đổi mặc định, trình bày `imgsz=768` dưới dạng ứng viên thử nghiệm để người dùng nghiệm thu.
  - **TASK 06 & TASK 07 (Làm rõ overlay chống hiểu nhầm & đồng bộ smoke test/CLI):** `PASS` — Nâng cấp HUD video thành `Frame: X | t=... | Phat hien tho: N | Pose du du lieu: M | Chua co Track ID`, nhãn khung có `[Can xac minh]` hoặc `[Chua co conf khop | Can xac minh]`, bổ sung chế độ chẩn đoán `--diagnostic-raw` (`[DIAG]`) trong `scripts/demo_video.py`. Đồng bộ `scripts/smoke_test_pose.py` truyền `quality_config=config.pose_quality`, thêm `--keypoint-confidence`, bắt `FileExistsError` gọn gàng và in rõ lưu ý smoke test không xác nhận mọi đối tượng đều là người thật. Bổ sung khóa mẫu (commented) `POSE_CONFIDENCE_THRESHOLD` và `KEYPOINT_CONFIDENCE_THRESHOLD` trong `.env.example`.
  - **TASK 08 & TASK 09 (Kiểm thử hồi quy & chạy lại 2 video):** `PASS` — Tổng **77/77 bài Pytest PASS** (`62` bài cũ + `15` bài kiểm thử mới, `0` failed, `0` skipped), `ruff check`/`ruff format --check`/`py_compile`/`pip check`/smoke test ảnh tĩnh đều `PASS`. Xuất 4 video mới (gitignored, 100% mở và đọc hợp lệ bằng OpenCV; toàn bộ 6 video cũ & model giữ nguyên SHA-256; không tạo `runs/`):
    - `results/tmp/video_test_1_phase_1_3a1.mp4` (`imgsz=640`, `3.98 MB`, `196/196`, `0` low_q, `54.29 ms/frame`, `13.39s`).
    - `results/tmp/video_test_2_phase_1_3a1.mp4` (`imgsz=640`, `11.88 MB`, `345/345`, `1.033` raw / `990` suff / `43` low_q, `14` FP cây, `70.02 ms/frame`, `30.62s`).
    - `results/tmp/video_test_1_phase_1_3a1_imgsz768.mp4` (`imgsz=768`, `3.94 MB`, `196/196`, `0` low_q, `90.52 ms/frame`, `20.88s`).
    - `results/tmp/video_test_2_phase_1_3a1_imgsz768.mp4` (`imgsz=768`, `12.03 MB`, `345/345`, `1.172` raw / `1.117` suff / `55` low_q, **`0` FP cây**, `90.68 ms/frame`, `37.80s`).
    - Đã kiểm tra trực quan các frame trích xuất (`275`, `276`, `304`, `308`) từ cả video `640` và `768`, xác nhận `imgsz=768` loại bỏ 100% nhận diện nhầm vùng cây, hiển thị sạch `2/2` người trung cảnh và người xa bên phải không cắt mép hay chồng nhãn.

- **Phase 1.3B.1 (Chốt cấu hình AI, hoàn thiện tình huống biên và kiểm thử cuối):** `COMPLETED (ACCEPTED BY USER)`
  - **Kết quả review độc lập Phase 1.3A.1 đã xác nhận và ghi nhận:**
    - Cả 4 video Phase 1.3A.1 có SHA-256 khớp báo cáo; Video 01 đọc đủ `196` frame và Video 02 đọc đủ `345` frame ở cả `640` và `768`.
    - Vùng cây Video 02 có `14` frame nhận diện nhầm ở `640` và không thấy khung nhận diện nhầm ở `768` qua kiểm tra video đầu ra (không khẳng định hệ thống đã loại bỏ mọi False Positive trong mọi bối cảnh).
    - Frame `276`: `640` nhận diện `3` người thật và nhầm `1` cây; `768` nhận diện `6` người thật.
    - Frame `112` và `304` vẫn có trường hợp `768` bỏ sót người mà `640` phát hiện được; một số người ngồi hoặc ở xa vẫn chưa được nhận diện.
    - Thời gian xử lý Video 02 có `VideoWriter` tăng từ `30,62` lên `37,80` giây (khoảng `+23,4%`).
    - Các kết quả trên là dữ liệu phát triển, chưa phải đánh giá tập Test độc lập; chưa công bố Precision, Recall, mAP, F1 hay benchmark FPS chính thức; duy trì `Track ID` thuộc Phase 1.4.
  - **TASK 01 (Xác minh checkpoint, môi trường, model & 10 video):** `PASS` — Xác minh `feat/phase-1.3-video-pipeline` tại `de5aa83`, `main` tại `190b7fa`, PR `#1` `OPEN` (`isDraft: false`, chưa merge), Git identity local (`Huỳnh Tâm Trí`), không có biến môi trường `GIT_AUTHOR_*`/`GIT_COMMITTER_*` ghi đè, đúng `13` tệp unstaged, `.venv` Python `3.12.10` (`38` gói, `pip check` = 0, `YOLO_AUTOINSTALL=False`), SHA-256 model và toàn bộ `10` video hiện có đều khớp tuyệt đối.
  - **TASK 02 (Vá 2 tình huống biên cuối cùng trong `backend/core/pose_utils.py`):** `PASS`
    - **2.1. Xác thực kiểu Boolean nghiêm ngặt (`_require_strict_bool`):** Áp dụng trong `load_config()` cho `runtime.save_outputs`, `visualization.show_bbox`, `visualization.show_skeleton` — chỉ nhận `true`/`false` kiểu `bool` YAML, từ chối chuỗi (`"false"`, `"true"`), số (`0`/`1`), `null` với thông báo lỗi tiếng Việt rõ ràng và giữ nguyên mặc định an toàn (`save_outputs=False`, `show_bbox=True`, `show_skeleton=True`) khi không khai báo.
    - **2.2. Giới hạn chính xác đường dẫn model (`validate_approved_model_path`):** Giữ nguyên bảo vệ symlink/junction trước `.resolve()`, đồng thời kiểm tra cả thư mục cha gốc lẫn đường dẫn chuẩn hóa cuối cùng phải nằm **trực tiếp** trong `<PROJECT_ROOT>/models/` (`models/yolov8n-pose.pt`), chặn triệt để `models/other/yolov8n-pose.pt`, `models/other/../yolov8n-pose.pt`, alias và đường dẫn ngoài workspace trong khi vẫn chấp nhận đường dẫn tương đối/tuyệt đối hợp lệ không qua liên kết bị cấm.
  - **TASK 03 (Chốt cấu hình AI mặc định tạm thời `imgsz=768` cho MP4):** `PASS` — Đồng bộ `configs/default.yaml` (`imgsz: 768`, giữ nguyên `confidence: 0.40`, `keypoint_confidence_threshold: 0.40`, `pose_quality`, `save_outputs: false`), hằng số `DEFAULT_MODEL_IMGSZ = 768` và fallback trong `pose_utils.py`, trợ giúp CLI `scripts/demo_video.py` & `scripts/smoke_test_pose.py`, và kiểm thử mặc định; tiếp tục hỗ trợ `--imgsz 640` làm cấu hình nhẹ đối chiếu (768 chưa phải cấu hình tối ưu đã xác minh cho webcam).
  - **TASK 04 (Kiểm thử hồi quy cuối cùng):** `PASS` — **89/89 bài Pytest PASS** (`77` bài trước + `12` bài mới cho Boolean, allowlist `models/other/yolov8n-pose.pt` và mặc định `768`/override `640`, `0` failed, `0` skipped trong `3.86s`), `ruff check` = `All checks passed!`, `ruff format --check` = `10 files already formatted`, `py_compile` = `0`, `pip check` = `0`. Smoke test CPU thật tại mặc định `768`: Test A `PASS` (`0` người, `147.55 ms`), Test B `PASS` (`bus.jpg`: `4` raw / `3` sufficient / `1` low_quality, `117.97 ms`).
  - **TASK 05 (Kiểm chứng lại 2 video headless ở mặc định `768` và kiểm tra `--imgsz 640`):** `PASS` — Không ghi đè bất kỳ video nào trong 10 video cũ:
    - Video 01 (`196/196` frame): `196` raw / `196` sufficient / `0` low_q / `0` lỗi, `77.15 ms/frame`, tổng `15.86s` (headless).
    - Video 02 (`345/345` frame): `1.172` raw / `1.117` sufficient / `55` low_q / `0` lỗi, `0` lượt FP vùng cây, `90.40 ms/frame`, tổng `32.92s` (headless); đối chiếu frame `275` (`6` đối tượng), `276` (`6`), `304` (`4`), `308` (`5`) khớp hoàn toàn với Phase 1.3A.1.
    - Kiểm tra CLI override `scripts/demo_video.py --video results/tmp/video_test_1.mp4 --imgsz 640 --max-frames 5`: `PASS` (`5/5` frame, `57.87 ms/frame`).

---

## 3. Danh sách 13 tệp thay đổi được phê duyệt commit tại Phase 1.3B.2

- **Chỉnh sửa mã nguồn, cấu hình & kiểm thử (8 tệp):**
  1. `.env.example` — Bổ sung mẫu cấu hình (commented) `POSE_CONFIDENCE_THRESHOLD` và `KEYPOINT_CONFIDENCE_THRESHOLD`, không chứa secrets.
  2. `configs/default.yaml` — Chốt cấu hình mặc định tạm thời `imgsz: 768` cho MP4 (hỗ trợ `--imgsz 640` đối chiếu), giữ `model.confidence: 0.40`, `keypoint_confidence_threshold: 0.40`, `pose_quality` và `save_outputs: false`.
  3. `backend/core/pose_utils.py` — Khắc phục bảo vệ symlink/junction trước resolve cho output, thư mục cache con và đường dẫn model (`join_project_path`); giới hạn chính xác `models/yolov8n-pose.pt` (chặn `models/other/yolov8n-pose.pt`); xác thực Boolean nghiêm ngặt (`_require_strict_bool`); chống ghi đè tệp tồn tại; siết `PoseQualityConfig` & `keypoints.conf is None -> low_quality`; đồng nhất biên tọa độ `[0, W) x [0, H)` + làm tròn trong biên; đồng bộ hằng số mặc định `768`/`0.40`/`0.40`; nâng cấp overlay chống cắt mép/chồng chéo kèm `[Can xac minh]`.
  4. `backend/core/video_pipeline.py` — Tích hợp thống kê chất lượng Pose, HUD mới `Phat hien tho / Pose du du lieu / Chua co Track ID` và chế độ chẩn đoán `diagnostic_raw`.
  5. `scripts/demo_video.py` — Bổ sung cờ `--keypoint-confidence`, `--diagnostic-raw`, cập nhật trợ giúp `--imgsz` (mặc định `768`, hỗ trợ `--imgsz 640`) và bắt lỗi `FileExistsError` rõ ràng.
  6. `scripts/smoke_test_pose.py` — Đồng bộ `quality_config=config.pose_quality`, thêm `--keypoint-confidence`, cập nhật trợ giúp `--imgsz`, bắt `FileExistsError` và in rõ thông điệp phân biệt smoke test cấu trúc với xác minh người thật.
  7. `tests/test_smoke_test_pose.py` & `tests/test_video_pipeline.py` — Bổ sung toàn bộ kiểm thử hồi quy Phase 1.3A, 1.3A.1 và 1.3B.1 (tổng **89/89** Pytest PASS).
- **Cập nhật tài liệu (5 tệp):**
  8. `progress.md`, `README.md`, `docs/ROADMAP.md` (bổ sung Phase 1.3A.1, 1.3B.1 & 8 yêu cầu nghiệm thu Phase 1.4), `docs/ARCHITECTURE.md`, `docs/EVALUATION.md`.
- **Tổng số tệp trong đợt commit Phase 1.3B.2:** Đúng `13` tệp đã theo dõi (`0` tệp ngoài phạm vi).
- **Tệp cục bộ tiếp tục bị `.gitignore` bảo vệ (TUYỆT ĐỐI KHÔNG commit lên GitHub):**
  - `models/yolov8n-pose.pt` (6.52 MB, SHA-256 nguyên vẹn)
  - `results/tmp/video_test_1.mp4`, `results/tmp/video_test_2.mp4` (video nguồn, SHA-256 nguyên vẹn)
  - `results/tmp/video_test_1_annotated.mp4`, `results/tmp/video_test_2_annotated.mp4` (baseline Phase 1.3, SHA-256 nguyên vẹn)
  - `results/tmp/video_test_1_phase_1_3a.mp4`, `results/tmp/video_test_2_phase_1_3a.mp4` (kết quả Phase 1.3A, SHA-256 nguyên vẹn)
  - `results/tmp/video_test_1_phase_1_3a1.mp4`, `results/tmp/video_test_2_phase_1_3a1.mp4` (kết quả Phase 1.3A.1 baseline `imgsz=640`)
  - `results/tmp/video_test_1_phase_1_3a1_imgsz768.mp4`, `results/tmp/video_test_2_phase_1_3a1_imgsz768.mp4` (kết quả Phase 1.3A.1 ứng viên thử nghiệm `imgsz=768`)
  - `results/tmp/smoke_test_pose_bus.jpg`, `results/tmp/anh_test.jpg`, `.venv/`, `.cache/`

---

## 4. Nội dung chưa xác minh (`UNVERIFIED` / `NOT RUN`) & Điều kiện dừng

- **Hiển thị cửa sổ GUI (`--preview`) trên màn hình thực tế:** `NOT RUN` (chạy headless + kiểm chứng trực quan frame trích xuất từ các video đầu ra).
- **Tạo symlink thực tế trên Windows (`mklink` cần quyền Admin/Developer Mode):** `NOT RUN` (không bật quyền Administrator; logic chặn symlink/junction cho output, cache con và model đã kiểm thử đầy đủ qua mock trong unit test).
- **Đánh giá định lượng có ground truth (Precision, Recall, mAP, F1) và kiểm tra thủ công toàn bộ 345 frame:** `NOT RUN` (chưa có nhãn ground truth; kiểm tra trực quan tập trung vào các frame mục tiêu `270, 275, 276, 284, 292, 304, 308, 310` và quét vùng cây toàn video).
- **Hạn chế nhận diện còn tồn tại ở mặc định `imgsz=768, conf=0.40`:** Dù không thấy khung nhận diện nhầm vùng cây Video 02 qua kiểm tra video đầu ra (so với `14` frame nhầm ở `640`), **không khẳng định hệ thống đã loại bỏ mọi False Positive**. Review độc lập cũng ghi nhận tại frame `112` và `304` vẫn có trường hợp `768` bỏ sót người mà `640` phát hiện được, và một số người ngồi hoặc ở xa vẫn chưa được nhận diện; thời gian xử lý Video 02 có `VideoWriter` tăng khoảng `23,4%` (`30,62s -> 37,80s`). Cấu hình `768` chỉ là mặc định tạm thời cho MP4, chưa phải cấu hình tối ưu đã xác minh cho webcam (giữ `--imgsz 640` để đối chiếu).
- **Thứ tự nhãn `Phat hien #N` thay đổi theo từng frame & giới hạn của `ByteTrack` (Phase 1.4):** Nhãn `#N` hiện là thứ tự phát hiện trong từng frame, không phải Track ID. `ByteTrack` thuộc **Phase 1.4** (`NOT STARTED`) để gắn và duy trì Track ID tạm thời, nhưng **không bảo đảm loại bỏ mọi False Positive** (đặc biệt nếu một vật thể nền bị phát hiện lặp qua nhiều frame liên tiếp).
- **Webcam (Phase 1.5), Benchmark FPS chính thức (Phase 1.6), Fall Detection Engine (Phase 2) & Tập Test độc lập (Phase 3–4):** `NOT RUN` / `NOT STARTED`.
- **Điểm dừng bắt buộc Phase 1.3B.2:** Người dùng đã phê duyệt commit/push 13 tệp lên nhánh `feat/phase-1.3-video-pipeline` và cập nhật Pull Request `#1`. **KHÔNG merge PR `#1` vào `main`, KHÔNG bắt đầu Phase 1.3C hay Phase 1.4 khi chưa có phê duyệt riêng biệt.**

---

## 5. Lịch sử Checkpoint tạm dừng trước Phase 1.3A.1 (31/12/2026 — Đã tiếp nối qua Phase 1.3A.1 và 1.3B.1 vào 01/01/2027)

- **Trạng thái tổng thể:** `FALLGUARD AI — PAUSED BEFORE PHASE 1.3A.1 — WAITING FOR USER PROMPT`
- **Trạng thái các giai đoạn tại thời điểm tạm dừng:**
  - `Phase 1.3A`: `COMPLETED — PENDING USER ACCEPTANCE`
  - `Phase 1.3A.1`: `NOT STARTED — PAUSED BEFORE IMPLEMENTATION` (**Prompt 01.3A.1 chưa được người dùng gửi cho Antigravity**)
  - `Phase 1.3B`: `NOT STARTED`
  - `Phase 1.4`: `NOT STARTED`
- **Trạng thái Git & PR `#1`:**
  - Nhánh làm việc: `feat/phase-1.3-video-pipeline` (HEAD đã push gần nhất: `de5aa838d15400d500f85277ba85725ff5589152`).
  - Nhánh `main`: giữ nguyên Checkpoint 03 (`190b7fa9ca8234640dba0ce0b313fc9340f5677c`).
  - Pull Request `#1`: `OPEN`, chưa merge (`mergedAt: null`; ghi nhận thực tế `isDraft: false` trên GitHub).
  - Thay đổi Phase 1.3A chưa commit/push: `0` staged, `11` unstaged modified (`README.md`, `backend/core/pose_utils.py`, `backend/core/video_pipeline.py`, `configs/default.yaml`, `docs/ARCHITECTURE.md`, `docs/EVALUATION.md`, `docs/ROADMAP.md`, `progress.md`, `scripts/demo_video.py`, `tests/test_smoke_test_pose.py`, `tests/test_video_pipeline.py`), `0` untracked.
- **Bảo toàn tài nguyên cục bộ:** Toàn bộ `models/yolov8n-pose.pt`, `results/tmp/video_test_1.mp4`, `results/tmp/video_test_2.mp4`, `results/tmp/video_test_1_annotated.mp4`, `results/tmp/video_test_2_annotated.mp4`, `results/tmp/video_test_1_phase_1_3a.mp4`, `results/tmp/video_test_2_phase_1_3a.mp4`, `.venv/` và `.cache/` được giữ nguyên vẹn.

### 5.1. Ghi chú kết quả review của người dùng cần xử lý khi mở lại (CHƯA sửa, CHƯA triển khai)

#### A. False Positive tại Video 02
- Vẫn còn nhận diện nhầm vùng cây phía bên trái từ khoảng giây thứ 9 (tổng `14` lượt False Positive vùng cây ở ngưỡng `confidence=0.40`):
  - Frame `275`: confidence khoảng `0.521`.
  - Frame `276`: confidence khoảng `0.46` — hệ thống hiển thị `Phat hien: 4 (dat chuan: 4)` dù có một đối tượng là cây.
  - Frame `304`: confidence khoảng `0.520`.
  - Frame `308`: confidence khoảng `0.43`.
- **Nguyên tắc bắt buộc:** Không được xem Pose đạt chất lượng kỹ thuật (`dat chuan` / `sufficient`) là bằng chứng chắc chắn đối tượng thực sự là người.

#### B. Vấn đề thay đổi số thứ tự người (`Phat hien #N`)
- Các nhãn `Phat hien #N` thay đổi giữa các frame vì chỉ số detection được tạo lại sau mỗi lượt `model.predict()` — đây chưa phải Track ID.
- Sẽ xử lý chính thức bằng `ByteTrack` tại **Phase 1.4**; tuyệt đối không giả lập ID cố định bằng thứ tự bounding box.

#### C. Các vấn đề kỹ thuật cần xác minh & hiệu chỉnh ở Phase 1.3A.1 *(chưa đánh dấu đã sửa)*
1. Bảo vệ symlink/junction tại các thư mục cache con và đường dẫn model trước khi resolve.
2. Không đánh giá Pose là `sufficient` khi thiếu keypoint confidence.
3. Đồng nhất kiểm tra tọa độ keypoints và logic hiển thị.
4. Kiểm tra `NaN`, `Inf`, kiểu dữ liệu và giới hạn cấu hình `PoseQualityConfig`.
5. Đồng bộ `config.pose_quality` giữa `scripts/smoke_test_pose.py` và `backend/core/video_pipeline.py`.
6. Bổ sung tham số `--keypoint-confidence` cho `scripts/smoke_test_pose.py`.
7. Xử lý `FileExistsError` khi tệp output đã tồn tại (đồng bộ cả smoke test lẫn video CLI).
8. Đồng bộ các giá trị mặc định trong mã nguồn với `configs/default.yaml`.
9. Bổ sung kiểm thử hồi quy tương ứng cho toàn bộ các hạng mục trên.

#### D. Thực nghiệm dự kiến trong Phase 1.3A.1 *(chưa thực hiện)*
- Giữ baseline `confidence=0.40` và `imgsz=640`; khảo sát thêm `imgsz=768` và `imgsz=960` theo **Prompt 01.3A.1**.
- So sánh False Positive, khả năng giữ lại người thật và thời gian xử lý CPU.
- Không hardcode vị trí cây hoặc số frame; không loại bỏ người nằm ngang, bất động hoặc bị che khuất chỉ để giảm False Positive; không tự ý thay đổi ngưỡng hay cấu hình mặc định.

### 5.2. Điều kiện bắt buộc khi tiếp tục ở phiên sau
1. Đọc lại `AGENTS.md` và `progress.md`.
2. Xác minh checkpoint tạm dừng hiện tại.
3. **Chờ người dùng gửi Prompt 01.3A.1 hoàn chỉnh** — không tự động triển khai dựa trên ghi chú này.
4. Chỉ triển khai từng Task sau khi nhận được Prompt 01.3A.1, hoàn thành Phase 1.3A.1 rồi dừng chờ nghiệm thu.
5. Chỉ thực hiện Phase 1.3B và Phase 1.4 khi được phê duyệt riêng.
