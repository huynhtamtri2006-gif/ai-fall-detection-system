# THEO DÕI TIẾN ĐỘ DỰ ÁN — FALLGUARD AI (`progress.md`)

- **Cập nhật lần cuối:** 31/12/2026
- **Workspace:** `<PROJECT_ROOT>` (thư mục gốc độc lập của dự án `ai-fall-detection-system`)
- **Repository GitHub:** `https://github.com/huynhtamtri2006-gif/ai-fall-detection-system` (Chế độ: `Public`)
- **Nhánh chính:** `main`
- **Checkpoint GitHub gần nhất trên `main`:** `190b7fa` (`190b7fa9ca8234640dba0ce0b313fc9340f5677c` — `feat: hoàn thiện kiểm thử YOLOv8n-Pose và áp dụng giấy phép AGPL-3.0`, Checkpoint 03 đã xác minh đồng bộ 100%, tổng `3` commit trên `main`)
- **Nhánh làm việc hiện tại:** `feat/phase-1.3-video-pipeline` (tạo từ `main` sạch tại `190b7fa`)
- **Giai đoạn hiện tại:** `Phase 1.3 — Xây dựng pipeline xử lý video MP4 bằng YOLOv8n-Pose trên CPU`
- **Trạng thái hiện hành:** `Phase 1.3 — COMPLETED, PENDING USER ACCEPTANCE` (56/56 Pytest PASS, Ruff/py_compile/pip check = 0, hoàn thành kiểm thử toàn bộ 2 video MP4 thực tế trên CPU; chuẩn bị commit, push Feature Branch và mở Draft Pull Request về `main`; **Phase 1.4 CHƯA bắt đầu**).
- **Xác minh đồng bộ Git:** Không ghi trước commit hash hay trạng thái push/PR thành công của nhánh `feat/phase-1.3-video-pipeline` trước khi thực thi; đối chiếu thực tế qua `git rev-parse HEAD` và `git ls-remote origin`.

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
| **Phase 1.3** | Xây dựng pipeline xử lý video MP4 cục bộ bằng OpenCV + YOLOv8n-Pose CPU (`video_source.py`, `video_pipeline.py`, `demo_video.py`, 56/56 Pytest PASS & 2 video thực tế) | `COMPLETED — PENDING USER ACCEPTANCE` |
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

---

## 3. Danh sách tệp trong phạm vi Phase 1.3 (nhánh `feat/phase-1.3-video-pipeline`)

- **Tạo mới (được đưa vào Feature Branch & Draft PR):**
  1. `backend/__init__.py` & `backend/core/__init__.py` — Khởi tạo gói `backend.core`.
  2. `backend/core/pose_utils.py` — Tiện ích cấu hình, bảo vệ đường dẫn và suy luận Pose dùng chung.
  3. `backend/core/video_source.py` — Trình đọc video MP4 cục bộ tuần tự từng frame theo timeline nguồn.
  4. `backend/core/video_pipeline.py` — Pipeline YOLOv8n-Pose cho video MP4, vẽ overlay và ghi VideoWriter an toàn.
  5. `scripts/demo_video.py` — CLI xử lý video MP4 (`--video`, `--max-frames`, `--preview`, `--save-output`, `--confidence`, `--imgsz`).
  6. `tests/test_video_source.py` — Kiểm thử đơn vị và bảo mật cho nguồn video MP4.
  7. `tests/test_video_pipeline.py` — Kiểm thử pipeline, bảo mật đường dẫn, CLI và tích hợp trên clip MP4 giả lập.
- **Cập nhật (được đưa vào Feature Branch & Draft PR):**
  8. `scripts/smoke_test_pose.py` — Tái sử dụng `backend/core/pose_utils.py`, giữ nguyên 100% hành vi và 20/20 bài test Phase 1.2A.
  9. `README.md`, `progress.md`, `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`, `docs/GITHUB_PLAN.md`, `docs/EVALUATION.md` — Đồng bộ tài liệu Phase 1.3 và quy trình Feature Branch + Draft PR.
- **Tệp cục bộ tiếp tục bị `.gitignore` bảo vệ (TUYỆT ĐỐI KHÔNG commit lên GitHub):**
  - `models/yolov8n-pose.pt` (6.52 MB)
  - `results/tmp/video_test_1.mp4`, `results/tmp/video_test_2.mp4` (video nguồn người dùng)
  - `results/tmp/video_test_1_annotated.mp4`, `results/tmp/video_test_2_annotated.mp4` (video chú thích)
  - `results/tmp/smoke_test_pose_bus.jpg`, `results/tmp/anh_test.jpg`
  - `.venv/`, `.cache/`

---

## 4. Nội dung chưa xác minh (`UNVERIFIED` / `NOT RUN`) & Điều kiện dừng

- **Hiển thị cửa sổ GUI (`--preview`) trên màn hình thực tế:** `NOT RUN` (chạy kiểm thử headless + xác minh video chú thích MP4 trong `results/tmp/`; logic nhấn `Q` và đóng cửa sổ đã có unit test).
- **Kiểm tra symlink/junction Windows thực tế:** `NOT RUN` (cần quyền Administrator/Developer Mode trên Windows; đã kiểm thử qua mock trong unit test).
- **Tracking (`ByteTrack` — Phase 1.4), Webcam (Phase 1.5), Benchmark FPS chính thức (Phase 1.6), Fall Detection Engine (Phase 2):** `NOT RUN` / `NOT STARTED`.
- **Precision/Recall/mAP/F1 phát hiện té ngã:** `NOT RUN` (chưa có nhãn ground truth và chưa triển khai thuật toán phát hiện té ngã).
- **Tuân thủ pháp lý toàn diện cho dịch vụ mạng/phát hành tương lai (AGPL-3.0 Section 13) & tái lập `.venv` mới từ đầu:** `UNVERIFIED` / `NOT RUN`.
- **Điểm dừng bắt buộc:** Sau khi push `feat/phase-1.3-video-pipeline` và tạo Draft Pull Request (nếu công cụ khả dụng), DỪNG LẠI chờ người dùng nghiệm thu và phê duyệt merge; **không** tự merge PR và **không** bắt đầu Phase 1.4.
