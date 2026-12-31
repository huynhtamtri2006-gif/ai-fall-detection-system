# THEO DÕI TIẾN ĐỘ DỰ ÁN — FALLGUARD AI (`progress.md`)

- **Cập nhật lần cuối:** 31/12/2026
- **Workspace:** `<PROJECT_ROOT>` (thư mục gốc độc lập của dự án `ai-fall-detection-system`)
- **Repository GitHub:** `https://github.com/huynhtamtri2006-gif/ai-fall-detection-system` (Chế độ: `Public`)
- **Nhánh chính:** `main`
- **Checkpoint GitHub gần nhất:** `bc2d0b8` (`bc2d0b8e587b235ac9d1b9f901b0c7300ed93fa6` — `docs: hoàn thiện đặc tả và kiến trúc dự án FallGuard AI`, đã xác minh đồng bộ 100%)
- **Giai đoạn hiện tại:** `Bước 01.1B — Nghiệm thu Phase 1.1/1.1A và đồng bộ GitHub Checkpoint 02`
- **Trạng thái tại thời điểm tạo Checkpoint 02:** `Phase 1.1 và Phase 1.1A đã được người dùng nghiệm thu; GitHub Checkpoint 02 đã được phê duyệt thực thi cho 13 tệp` *(**Phase 1.2 CHƯA bắt đầu**; commit hash thực tế và kết quả đồng bộ push được xác minh trực tiếp bằng Git sau khi chạy lệnh và ghi nhận trong báo cáo Bước 01.1B)*

---

## 1. Trạng thái các giai đoạn

| Giai đoạn | Nội dung chính | Trạng thái |
| :--- | :--- | :---: |
| **Phase 0 & 0.1** | Khởi tạo, kiểm tra môi trường, nghiên cứu, review & hoàn thiện 15 tệp nền | `COMPLETED` |
| **Bước 00.2 & 00.3** | Hiệu chỉnh kỹ thuật, Git identity cục bộ, commit & push Checkpoint 01 (`bc2d0b8`) | `COMPLETED (VERIFIED)` |
| **Phase 1.1** | Tạo `.venv` Python 3.12.10, thiết lập `.cache/`, cài dependency CPU-first & smoke test | `COMPLETED (ACCEPTED)` |
| **Phase 1.1A** | Review quy trình 2 bước CPU-first, kiểm tra nguồn gốc package, đồng bộ `lap`/`lapx` & chuẩn bị Checkpoint 02 | `COMPLETED (ACCEPTED)` |
| **Bước 01.1B** | Thực hiện commit & push đồng bộ GitHub Checkpoint 02 (13 tệp) | `APPROVED — Đang thực thi tạo Checkpoint 02` |
| **Phase 1.2** | Smoke Test mô hình AI (`yolov8n-pose.pt`) & cấu hình `configs/default.yaml` | `NOT STARTED` |

---

## 2. Kết quả Review Phase 1.1A và các hiệu chỉnh đã thực hiện

1. **Chuẩn hóa quy trình cài đặt hai bước CPU-first (loại bỏ `--extra-index-url`):**
   - Gỡ bỏ `--extra-index-url https://download.pytorch.org/whl/cpu` khỏi `requirements.txt` và `requirements-win-cpu.lock.txt` vì `pip` không bảo đảm thứ tự ưu tiên giữa PyPI và kho bổ sung.
   - Chốt quy trình tái lập hai bước tường minh: (Bước 1) cài `torch==2.16.0` và `torchvision==0.29.2` từ `--index-url https://download.pytorch.org/whl/cpu` và xác minh `+cpu` / `cuda=None`; (Bước 2) cài phần còn lại từ PyPI bằng `requirements.txt` / `requirements-dev.txt` (hoặc `requirements-win-cpu.lock.txt`).
   - Giải thích rõ sự khác biệt giữa nhãn chung PEP 440 (`torch==2.16.0`, `torchvision==0.29.2` trong `pyproject.toml`) và nhãn wheel CPU (`torch==2.16.0+cpu`, `torchvision==0.29.2+cpu` trong `requirements*.txt`); ghi rõ quy trình được hỗ trợ hiện tại là `requirements*.txt` hai bước và **chưa hỗ trợ `pip install .`**.
2. **Kiểm tra nguồn gốc và đồ thị phụ thuộc trong `.venv` (`pip inspect`, `pip show`, nhật ký cài đặt):**
   - Xác minh chuỗi phụ thuộc bắc cầu của 4 gói trọng tâm:
     - `ultralytics-platform==0.2.28` (`AGPL-3.0-only`, Author: Ultralytics) — phụ thuộc trực tiếp của `ultralytics==8.4.268`.
     - `httpx2==2.18.4` (`BSD-3-Clause AND MIT`, Author: Tom Christie, nguồn `https://github.com/pydantic/httpx2`) — phụ thuộc của `ultralytics-platform`.
     - `httpcore2==2.18.4` (`BSD-3-Clause`, Author: Tom Christie, nguồn `https://github.com/pydantic/httpx2`) — phụ thuộc của `httpx2`.
     - `nvidia-ml-py==13.620.70` (`BSD`, Author: NVIDIA Corporation, gói binding Python nhẹ ~58 KB) — phụ thuộc trực tiếp của `ultralytics==8.4.268`.
   - `torch==2.16.0+cpu` và `torchvision==0.29.2+cpu` được xác nhận qua log cài đặt tải từ `https://download.pytorch.org/whl/cpu` (`download-r2.pytorch.org/whl/cpu/...`); nhóm còn lại tải qua `pip` từ PyPI (`direct_url: None`). Không phát hiện nguồn gói bất thường.
3. **Đồng bộ quyết định phạm vi về `lap`/`lapx` trên toàn bộ tài liệu liên quan:**
   - Cập nhật đồng nhất tại `AGENTS.md`, `README.md`, `docs/ENVIRONMENT.md`, `docs/ROADMAP.md`, `docs/TOOLING.md`, `docs/EVALUATION.md`, `docs/GITHUB_PLAN.md`, `docs/REFERENCES.md`, `requirements.txt`:
     - Với `ultralytics==8.4.268` đang cài, hiện chưa cần `lap` hay `lapx`.
     - **Không khái quát kết luận này cho mọi phiên bản Ultralytics.**
     - Phải kiểm chứng toàn bộ pipeline ByteTrack tại **Phase 1.4**, và phải kiểm tra lại phụ thuộc tracking nếu thay đổi phiên bản Ultralytics về sau.
4. **Xác minh lại `.venv` không thay đổi ngoài dự kiến:**
   - Python `3.12.10`, `torch==2.16.0+cpu` (`torch.version.cuda == None`), `torchvision==0.29.2+cpu`, `ultralytics==8.4.268`, tổng **38 gói**, `pip check` thoát mã `0`, `YOLO_AUTOINSTALL=False`, `USER_CONFIG_DIR` nằm trong `.cache\ultralytics\Ultralytics`.
   - Dung lượng cục bộ (gitignored): `.venv` = `949.15 MB`, `.cache` = `224.86 MB`.

---

## 3. Phân tách rõ Đã xác minh vs Chưa xác minh (`UNVERIFIED` / `NOT RUN`)

- **Đã xác minh (`PASS`):**
  - Môi trường `.venv` hiện tại vượt qua toàn bộ smoke test (`interpreter`, `pip`, `torch`, `torchvision`, `numpy`, `cv2`, `PyYAML`, `ultralytics`, `linear_assignment`, `pytest --version`, `ruff --version`, `pip check`).
  - Đồ thị phụ thuộc & metadata 38 gói (không có nguồn bất thường).
  - `.gitignore` bảo vệ hoàn toàn `.venv/` và `.cache/`; 0 secrets/đường dẫn cá nhân; `LICENSE` chưa tạo.
- **Chưa chạy / Chưa xác minh (`NOT RUN` / `UNVERIFIED`):**
  - **Tái lập từ đầu vào một `.venv` mới hoàn toàn** bằng `requirements.txt` hoặc `requirements-win-cpu.lock.txt`: `NOT RUN` / `UNVERIFIED`.
  - **Tái lập trên Linux/macOS:** `UNVERIFIED`.
  - **Kiểm chứng toàn bộ pipeline ByteTrack (`model.track(persist=True)`)** với mô hình `yolov8n-pose.pt`: `NOT RUN` (thuộc Phase 1.2 & Phase 1.4).
  - **Chạy test suite ứng dụng (`pytest` trên `tests/`) & Benchmark FPS:** `NOT RUN`.
  - **Kiểm toán bảo mật chuỗi cung ứng chuyên sâu (SHA-256 hash pinning) & rà soát pháp lý giấy phép toàn diện:** `UNVERIFIED` (chưa kết luận an toàn tuyệt đối hay tuân thủ giấy phép toàn diện chỉ từ `pip check` và metadata sơ bộ).

---

## 4. Trạng thái GitHub Checkpoint 02 (Đã phê duyệt thực thi)

- **Commit message chính thức:** `build: thiết lập và hoàn thiện môi trường AI CPU-first`
- **Trạng thái tại thời điểm tạo commit:** Đã rà soát và stage tường minh đúng 13 tệp được phê duyệt (4 tệp cấu hình tái lập mới + 9 tệp tài liệu đã đồng bộ); **Phase 1.2 CHƯA bắt đầu**.
- **Danh sách 13 tệp được phép commit:**
  1. `requirements.txt` *(mới)*
  2. `requirements-dev.txt` *(mới)*
  3. `requirements-win-cpu.lock.txt` *(mới)*
  4. `pyproject.toml` *(mới)*
  5. `AGENTS.md` *(cập nhật)*
  6. `README.md` *(cập nhật)*
  7. `progress.md` *(cập nhật)*
  8. `docs/ENVIRONMENT.md` *(cập nhật)*
  9. `docs/EVALUATION.md` *(cập nhật)*
  10. `docs/GITHUB_PLAN.md` *(cập nhật)*
  11. `docs/REFERENCES.md` *(cập nhật)*
  12. `docs/ROADMAP.md` *(cập nhật)*
  13. `docs/TOOLING.md` *(cập nhật)*
- **Bước tiếp theo đề xuất (chỉ thực hiện sau khi có phê duyệt mới của người dùng):**
  `Phase 1.2 — Smoke Test mô hình AI (yolov8n-pose.pt) và cấu hình configs/default.yaml.`
