# KẾ HOẠCH QUẢN LÝ PHIÊN BẢN, GITHUB VÀ GIẤY PHÉP — FALLGUARD AI

*(Cập nhật hoàn thiện tại Phase 0.1 — Bổ sung checklist Git đầy đủ, xử lý an toàn trạng thái remote, tính portable tài liệu và rà soát giấy phép trước lần công khai đầu tiên)*

---

## 1. Thông tin Repository GitHub

- **GitHub Owner:** `huynhtamtri2006-gif`
- **Repository Name:** `ai-fall-detection-system`
- **Repository URL:** `https://github.com/huynhtamtri2006-gif/ai-fall-detection-system`
- **Trạng thái hiện tại (Phase 0.1):**
  - Người dùng xác nhận đã tạo repository trên GitHub. **Tuyệt đối không tạo repository khác hoặc trùng lặp.**
  - Workspace cục bộ `<PROJECT_ROOT>`: quản lý Git độc lập bằng nhánh `main` (chỉ kết nối `origin` tới repository trên, không thay đổi remote có sẵn nếu phát hiện cấu hình khác).
  - Trạng thái chế độ hiển thị (Public/Private), lịch sử commit sẵn có (nếu có) trên remote và trạng thái đăng nhập `gh` hiện ở mức `UNVERIFIED` trong sandbox.

---

## 2. Chiến lược nhánh (Branch Strategy)

- **`main`**: Nhánh ổn định chính thức, chỉ chứa các mốc đã qua kiểm thử và nghiệm thu checkpoint.
- **Nhánh riêng cho từng phase:**
  - `feat/phase-1-pose-tracking`
  - `feat/phase-2-fall-engine`
  - `feat/phase-3-dataset-eval`
  - `feat/phase-4-ml-training`
  - `feat/phase-5-backend-alerts`
  - `feat/phase-6-web-dashboard`
  - `chore/phase-7-ci-portfolio`
- **Quy tắc gộp nhánh:** Chỉ merge vào `main` khi đạt đầy đủ tiêu chí nghiệm thu của phase và được người dùng phê duyệt. **Tuyệt đối không `force push` hoặc ghi đè lịch sử trên `main`.**

---

## 3. Quy chuẩn Commit tiếng Việt (Conventional Commits)

Định dạng bắt buộc: `<type>: <mô tả ngắn gọn bằng tiếng Việt>`

| Prefix | Mục đích | Ví dụ chuẩn |
| :--- | :--- | :--- |
| `docs:` | Tài liệu, sơ đồ, báo cáo | `docs: hoàn thiện đặc tả và kiến trúc dự án FallGuard AI` |
| `feat:` | Tính năng mới | `feat: tích hợp nhận diện tư thế bằng YOLO` |
| `fix:` | Sửa lỗi | `fix: khắc phục lỗi kết nối camera` |
| `test:` | Kiểm thử | `test: bổ sung kiểm thử trạng thái té ngã` |
| `refactor:` | Tái cấu trúc mã | `refactor: chuẩn hóa cấu trúc mô-đun AI` |
| `chore:` | Cấu hình, môi trường, CI | `chore: cập nhật cấu hình môi trường` |
| `perf:` | Tối ưu hiệu năng | `perf: tối ưu tốc độ xử lý video` |

- **Checkpoint tài liệu đề xuất sau Phase 0.1 (chưa thực hiện Git trong bước này, chờ phê duyệt):**
  ```text
  docs: hoàn thiện đặc tả và kiến trúc dự án FallGuard AI
  ```

---

## 4. Quy trình Kết nối Remote và Checklist An toàn trước mỗi Commit / Push

### 4.1. Nguyên tắc an toàn khi đồng bộ lần đầu với Remote
1. **Không thay đổi Git global configuration** (`git config --global ...`); chỉ kiểm tra và cấu hình cục bộ cấp repository nếu cần.
2. **Kiểm tra trạng thái remote trước khi đồng bộ** (`git ls-remote origin` hoặc `git fetch origin` sau khi được phê duyệt gắn remote).
3. **Nếu remote đã có lịch sử commit sẵn** (ví dụ GitHub đã tạo sẵn `README.md` hoặc `LICENSE`): **DỪNG LẠI**, báo cáo rõ nội dung hiện có trên remote và đề xuất phương án tích hợp an toàn; **tuyệt đối không ghi đè hay `force push`**.

### 4.2. Checklist bắt buộc trước MỌI thao tác Commit và Push
1. Xác minh đúng thư mục gốc dự án `<PROJECT_ROOT>`.
2. Kiểm tra nhánh hiện tại và remote URL (`git branch`, `git remote -v`).
3. Kiểm tra toàn bộ tệp thay đổi và **tệp chưa theo dõi (`untracked files`)** bằng `git status --untracked-files=all`.
4. Kiểm tra chính xác nội dung đã đưa vào vùng stage bằng **`git diff --cached`**.
5. Kiểm tra danh sách tệp **thực sự đang được Git theo dõi** bằng **`git ls-files`** (đảm bảo không sót tệp nhạy cảm nào bị theo dõi từ trước mà `.gitignore` không thể che).
6. Liệt kê rõ ràng **danh sách tệp dự kiến đưa lên GitHub**.
7. **Quét secrets và dữ liệu riêng tư trước cả commit lẫn push:** kiểm tra token, mật khẩu, `.env`, tệp SQLite (`*.db`, `*-wal`, `*-shm`), video cá nhân, dataset thô, weights (`.pt`, `.pkl`, `.joblib`), ảnh chụp cá nhân và output trong Jupyter Notebook.
8. **Rà soát thông tin môi trường riêng tư trước khi công khai tài liệu:** kiểm tra đường dẫn tuyệt đối chứa ổ đĩa/username máy cục bộ (như `C:\Users\<username>\...`), log môi trường riêng tư; đảm bảo tài liệu hướng dẫn cài đặt mang tính **portable** (hướng dẫn chung theo Python 3.12 cho mọi máy Windows/Linux/macOS, không yêu cầu máy khác phải có cùng thư mục hay username).
9. Đề xuất commit message bằng tiếng Việt theo Conventional Commits, báo cáo kết quả test/lint/build thực tế và **chờ người dùng phê duyệt** rồi mới thực hiện.

---

## 5. Kế hoạch Tuân thủ Giấy phép (License Compliance Plan)

### 5.1. Thời điểm rà soát giấy phép
- **Xem xét và chốt phương án giấy phép `AGPL-3.0` TRƯỚC lần công khai mã nguồn đầu tiên** theo phương án sử dụng thư viện `ultralytics`, **không chờ đến Phase 7** mới bắt đầu xem xét.
- **Chưa tự ý tạo tệp `LICENSE`** trong Phase 0.1 khi người dùng chưa phê duyệt chính thức.

### 5.2. Nguyên tắc tuân thủ toàn diện (Không chỉ tạo tệp `LICENSE`)
- **Không coi việc tạo tệp `LICENSE` là đã bảo đảm tuân thủ toàn bộ nghĩa vụ bản quyền.**
- Trước mỗi lần công bố mã nguồn/release, bắt buộc kiểm tra **riêng biệt** giấy phép của từng nhóm thành phần:

| Nhóm thành phần | Giấy phép hiện hành | Nghĩa vụ & Ràng buộc thực tế |
| :--- | :--- | :--- |
| **Ultralytics (`ultralytics`, `yolov8n-pose.pt`)** | **GNU AGPL-3.0** (hoặc Enterprise License) | Nếu phát hành công khai mã nguồn tích hợp Ultralytics hoặc chạy như dịch vụ mạng công khai, mã nguồn phải phát hành dưới điều khoản tương thích **AGPL-3.0** kèm thông báo bản quyền và ghi nhận thay đổi (nếu có). |
| **Phụ thuộc bắc cầu Ultralytics (`ultralytics-platform`, `ultralytics-thop`, `nvidia-ml-py`, `httpx2`, `httpcore2`) & Tracking** | Metadata sơ bộ Phase 1.1: `ultralytics-platform` (`AGPL-3.0-only`), `ultralytics-thop` (`AGPL-3.0`), `nvidia-ml-py` (`BSD`), `httpx2` (`BSD-3-Clause AND MIT`), `httpcore2` (`BSD-3-Clause`). Với `ultralytics==8.4.268`, hiện chưa cần `lap`/`lapx` | Không kết luận tuân thủ toàn diện chỉ dựa trên metadata sơ bộ; nếu đổi phiên bản Ultralytics yêu cầu `lap`/`lapx` về sau, phải kiểm tra lại riêng giấy phép gói đó. |
| **PyTorch, Torchvision, Scikit-learn, NumPy, Pandas** | BSD-3-Clause | Tương thích AGPL-3.0; giữ thông báo bản quyền khi phân phối lại (không đóng gói thư viện bên thứ ba vào Git repo). |
| **OpenCV / FastAPI / React / Vite** | Apache-2.0 / MIT | Tương thích AGPL-3.0. |
| **Model Weights (`.pt`, `.pkl`, `.joblib`)** | Phụ thuộc bản quyền mô hình gốc & dữ liệu huấn luyện | **Không commit weights lên Git repo**; chỉ lưu hướng dẫn tải chính thức và kịch bản tái lập huấn luyện. |
| **Datasets (UR Fall: `CC BY-NC-SA 4.0`; UP-Fall: Học thuật)** | Phi thương mại / Học thuật, yêu cầu trích dẫn | **Tuyệt đối không đẩy dữ liệu dataset (kể cả tập đã trích xuất chứa dữ liệu nguồn hạn chế) hay dữ liệu cá nhân lên repository trái phép.** Chỉ cung cấp hướng dẫn tải từ trang gốc và trích dẫn bài báo đầy đủ. |

---

## 6. Kế hoạch GitHub Actions (CI) và Release Portfolio (Phase 7)

1. **GitHub Actions (`.github/workflows/ci.yml`):** Tự động chạy `ruff check`, `ruff format --check`, `pytest` (unit/integration tests độc lập webcam/weights) và `npm ci && npm run lint && npx tsc --noEmit && npm run build` khi push/PR vào `main`.
2. **Tiêu chuẩn phát hành `v1.0.0`:** `README.md` tiếng Việt chuẩn portfolio với hướng dẫn cài đặt portable, kết quả thực nghiệm thật (có bảo vệ tập Test), ảnh chụp/demo sạch không lộ dữ liệu riêng tư, tệp `LICENSE` đã duyệt, CI xanh và Release Notes bằng tiếng Việt.
