# THEO DÕI TIẾN ĐỘ DỰ ÁN — FALLGUARD AI (`progress.md`)

- **Cập nhật lần cuối:** 31/12/2026
- **Workspace:** `<PROJECT_ROOT>` (thư mục gốc độc lập của dự án `ai-fall-detection-system`)
- **Repository GitHub:** `https://github.com/huynhtamtri2006-gif/ai-fall-detection-system` (Chế độ: `Public`)
- **Nhánh chính:** `main`
- **Checkpoint GitHub gần nhất đã đồng bộ:** `2371fe1` (`2371fe177a1dcc03b2cc1a1337347456227f707a` — `build: thiết lập và hoàn thiện môi trường AI CPU-first`, Checkpoint 02 đã xác minh đồng bộ 100%)
- **Giai đoạn hiện tại:** `Bước 01.2B — Thiết lập giấy phép AGPL-3.0 và chuẩn bị đồng bộ GitHub Checkpoint 03`
- **Trạng thái hiện hành:** `Phase 1.2 & 1.2A đã được nghiệm thu (20/20 Pytest PASS); Bước 01.2B đã được người dùng phê duyệt tạo LICENSE (AGPL-3.0-only), docs/THIRD_PARTY_NOTICES.md và đồng bộ Checkpoint 03 sau khi vượt qua kiểm thử hồi quy và kiểm tra bảo mật; Phase 1.3 CHƯA bắt đầu.`
- **Xác minh đồng bộ Git:** Sau khi commit và push Checkpoint 03, đối chiếu hash cục bộ và từ xa bằng `git rev-parse HEAD` và `git ls-remote origin refs/heads/main` (không ghi trước commit hash hay trạng thái push thành công vào tệp này trước khi thực thi).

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
| **Bước 01.2B** | Thiết lập giấy phép `AGPL-3.0-only` (`LICENSE`), `docs/THIRD_PARTY_NOTICES.md`, đồng bộ tài liệu & chuẩn bị đồng bộ GitHub Checkpoint 03 | `IN PROGRESS — Được phê duyệt thực thi` |
| **Phase 1.3** | Video Pipeline đọc tệp MP4 theo timeline nguồn | `NOT STARTED` |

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

- **Bước 01.2B (Thiết lập giấy phép `AGPL-3.0-only` và chuẩn bị Checkpoint 03):**
  - **Xác minh giấy phép:** Đối chiếu nguồn chính thức Ultralytics (`ultralytics.com/license`), FSF (`gnu.org/licenses/agpl-3.0.txt`), OSI (`opensource.org/license/agpl-3-0`), SPDX (`AGPL-3.0-only`) và metadata thực tế của toàn bộ 38 gói trong `.venv`. Ghi nhận ranh giới rõ ràng giữa mã nguồn FallGuard AI, thư viện bên thứ ba, trọng số mô hình và dữ liệu/ảnh mẫu.
  - **Tạo `LICENSE`:** Chứa toàn văn tiếng Anh GNU Affero General Public License v3.0 (34.523 byte, 661 dòng, tải trực tiếp từ GitHub Licenses API `https://api.github.com/licenses/agpl-3.0` do `gnu.org` trả HTTP 403 với client tự động, đã đối chiếu trùng khớp byte-for-byte với bản `LICENSE` trong `ultralytics-platform`/`ultralytics-thop`, SHA-256 `8486a10c4393cee1c25392769ddd3b2d6c242d6ec7928e1414efff7dfb2f07ef`).
  - **Cập nhật metadata & tài liệu:** Cập nhật `pyproject.toml` (`license = "AGPL-3.0-only"`, `license-files = ["LICENSE"]`, không thay đổi dependency hay thêm build backend), tạo `docs/THIRD_PARTY_NOTICES.md`, đồng bộ `README.md`, `AGENTS.md`, `docs/GITHUB_PLAN.md`, `docs/REFERENCES.md` và `progress.md`.
  - **Chuẩn bị Checkpoint 03:** Chỉ stage tường minh các tệp mã nguồn, cấu hình, tài liệu và giấy phép đã được rà soát; không stage `.venv/`, `.cache/`, `models/*.pt`, `results/tmp/` hay `.env`.

---

## 3. Danh sách tệp trong phạm vi Phase 1.2, 1.2A & Bước 01.2B (Chuẩn bị Checkpoint 03)

- **Tạo mới (được phê duyệt đưa vào Checkpoint 03):**
  1. `LICENSE` — Toàn văn tiếng Anh chính thức GNU Affero General Public License v3.0 (`AGPL-3.0-only`).
  2. `docs/THIRD_PARTY_NOTICES.md` — Thông báo bản quyền 38 gói thư viện bên thứ ba, thông tin tải lại `yolov8n-pose.pt` và phạm vi tuân thủ.
  3. `configs/default.yaml` — Cấu hình YAML nền cho mô hình Pose Estimation CPU.
  4. `scripts/smoke_test_pose.py` — Script smoke test CPU cho Test A & Test B (đã hoàn thiện xử lý biên và bảo vệ đường dẫn ở 1.2A).
  5. `tests/test_smoke_test_pose.py` — Bộ 20 bài kiểm thử (Config/Security, Edge Case Unit và Real CPU Model Integration).
- **Cập nhật (được phê duyệt đưa vào Checkpoint 03):**
  6. `pyproject.toml` — Đăng ký marker `integration` cho Pytest và bổ sung metadata giấy phép `AGPL-3.0-only`.
  7. `README.md` — Cập nhật trạng thái Phase 1.2/1.2A/01.2B, mục Giấy phép `AGPL-3.0-only`, ghi nhận Ultralytics & tuyên bố miễn trừ.
  8. `AGENTS.md` — Đồng bộ trạng thái repository và quy định duy trì tuân thủ `AGPL-3.0-only`.
  9. `docs/GITHUB_PLAN.md` — Cập nhật trạng thái thiết lập `LICENSE` và nguyên tắc tuân thủ liên tục (kể cả Section 13).
  10. `docs/REFERENCES.md` — Bổ sung nguồn giấy phép chính thức Ultralytics, FSF, OSI, SPDX và GitHub Licenses API.
  11. `progress.md` — Ghi nhận kết quả Phase 1.2, 1.2A và Bước 01.2B.
- **Tệp cục bộ tiếp tục bị `.gitignore` bảo vệ (TUYỆT ĐỐI KHÔNG commit lên GitHub):**
  - `models/yolov8n-pose.pt` (6.52 MB)
  - `results/tmp/smoke_test_pose_bus.jpg` (358.79 KB)
  - `.venv/`, `.cache/`

---

## 4. Nội dung chưa xác minh (`UNVERIFIED` / `NOT RUN`) & Điều kiện dừng

- **Kiểm tra symlink Windows thực tế (`--save-output`):** `NOT RUN` (tạo symlink trên Windows cần quyền Administrator/Developer Mode, không sử dụng quyền Administrator theo quy định dự án; mới kiểm thử bằng mock trong unit test).
- **Tuân thủ pháp lý toàn diện cho các release/triển khai tương lai:** `UNVERIFIED` — Việc tạo `LICENSE` và `docs/THIRD_PARTY_NOTICES.md` đáp ứng minh bạch cho phạm vi mã nguồn Checkpoint 03, nhưng khi triển khai dịch vụ mạng Backend/Dashboard (Phase 5–6) phải kiểm tra thực thi **AGPL-3.0 Section 13** và khi huấn luyện/phân phối trọng số mô hình phải kiểm tra lại điều khoản Ultralytics cùng giấy phép dữ liệu (`CC BY-NC-SA 4.0`).
- **Độ chính xác phát hiện té ngã & Benchmark FPS chính thức:** `NOT RUN` (chưa đến giai đoạn đánh giá/benchmark Phase 1.6 & Phase 3).
- **Xử lý video MP4 (Phase 1.3), ByteTrack (Phase 1.4), Webcam (Phase 1.5), Fall Detection Engine (Phase 2):** `NOT RUN` / `NOT STARTED`.
- **Tái lập `.venv` mới từ đầu & đa hệ điều hành:** Vẫn giữ trạng thái `NOT RUN` / `UNVERIFIED`.
- **Điểm dừng bắt buộc:** Sau khi hoàn tất Checkpoint GitHub 03 (nếu đủ toàn bộ điều kiện kiểm thử và bảo mật), DỪNG LẠI chờ nghiệm thu; **không** tự động bắt đầu Phase 1.3.
