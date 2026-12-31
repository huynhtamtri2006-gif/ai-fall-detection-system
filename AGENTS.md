# AGENTS.md — QUY ĐỊNH VẬN HÀNH BẮT BUỘC CHO DỰ ÁN FALLGUARD AI

*(Cập nhật đồng bộ tại Phase 1.3 — Áp dụng quy trình Feature Branch + Draft Pull Request từ Phase 1.3 trở đi; mọi phiên làm việc bắt buộc đọc `AGENTS.md` và `progress.md` trước khi thực hiện bất kỳ thao tác nào.)*

---

## 1. Thông tin dự án và phạm vi thao tác

- **Tên sản phẩm:** FallGuard AI
- **Tên tiếng Việt:** Hệ thống phát hiện người té ngã bằng AI qua camera thời gian thực
- **Tên tiếng Anh:** AI-Powered Real-Time Fall Detection System
- **Người thực hiện:** Huỳnh Tâm Trí — Sinh viên năm 3 ngành Khoa học dữ liệu, Trường Đại học Công Thương TP.HCM (HUIT)
- **Workspace chính thức:** `<PROJECT_ROOT>` (thư mục gốc độc lập của dự án `ai-fall-detection-system`)
- **GitHub Repository:** `https://github.com/huynhtamtri2006-gif/ai-fall-detection-system`
  - **Owner:** `huynhtamtri2006-gif`
  - **Repository:** `ai-fall-detection-system`
  - **Trạng thái hiện tại (Phase 1.3 — Quy trình Feature Branch & Draft Pull Request):** Nhánh `main` đồng bộ ổn định tại Checkpoint 03 (`190b7fa`, giấy phép `AGPL-3.0-only`). Từ Phase 1.3 trở đi, mọi tính năng được phát triển trên Feature Branch riêng (ví dụ `feat/phase-1.3-video-pipeline`), mở **Draft Pull Request** về `main` và **tuyệt đối không merge vào `main`** khi chưa có nghiệm thu và phê duyệt tường minh từ người dùng. **Tuyệt đối không tạo repository mới hoặc trùng lặp.**
- **Tính chất sản phẩm:** Đây là **nguyên mẫu nghiên cứu (Research Prototype)** phục vụ học tập, thực nghiệm khoa học và portfolio AI Engineer. **Không được tuyên bố là thiết bị y tế, hệ thống an toàn đã chứng nhận, hay giải pháp thay thế hoàn toàn sự giám sát của con người.**
- **Phân bổ định hướng:** 70% AI, Computer Vision, xử lý dữ liệu, huấn luyện & đánh giá mô hình; 30% Backend, Frontend, ứng dụng & triển khai.

---

## 2. Quy định bắt buộc về ngôn ngữ

**Toàn bộ nội dung tài liệu và giao tiếp của dự án PHẢI sử dụng tiếng Việt**, áp dụng cho:

- `README.md`, `AGENTS.md`, `progress.md` và toàn bộ tài liệu trong `docs/`.
- Tài liệu kiến trúc, tài liệu nghiên cứu, báo cáo kỹ thuật, báo cáo kiểm thử, báo cáo huấn luyện và đánh giá mô hình.
- Checkpoint, release notes, Git commit messages, Pull Request descriptions.
- Comment và docstring giải thích trong mã nguồn.
- Nội dung Markdown trong Jupyter Notebook.
- Nội dung chính trên giao diện người dùng (Frontend Dashboard).
- Báo cáo tổng kết gửi người dùng sau mỗi phase.

**Ngoại lệ cho thành phần kỹ thuật và lập trình:**

- Giữ nguyên thuật ngữ chuyên ngành tiếng Anh khi cần thiết (ví dụ: `Pose Estimation`, `Bounding Box`, `Keypoint`, `State Machine`, `Event Lifecycle`, `Precision`, `Recall`, `F1-score`, `Data Leakage`, `WebSocket`, `REST API`).
- Các định danh lập trình viết bằng tiếng Anh chuẩn: tên biến, tên hàm, tên class, tên module, tên file mã nguồn, API endpoints, tên trường cơ sở dữ liệu, khóa cấu hình (configuration keys).

---

## 3. Bảo vệ tuyệt đối hai dự án hiện có và cách ly môi trường

Trên máy tính hiện đang tồn tại hai dự án độc lập:
1. **TIỆM NGÀY XƯA** — Website thương mại điện tử cà phê.
2. **AI LOCAL** — Dự án nghiên cứu AI chạy local (có sử dụng Ollama và Hermes Agent).

### 3.1. Cách ly Workspace (Workspace Isolation)
- Chỉ thao tác bên trong `<PROJECT_ROOT>` (thư mục gốc của dự án FallGuard AI).
- Xác minh đúng đường dẫn làm việc trước mọi thao tác ghi, xóa hoặc chạy lệnh.
- **Không** đọc nội dung riêng tư không cần thiết, **không** chỉnh sửa, xóa, di chuyển file hay liên kết thư mục sang hai dự án trên.
- **Không** thay đổi Git repository, branch hoặc remote của hai dự án khác.

### 3.2. Cách ly môi trường Python và Kiểm soát phụ thuộc (Python Environment Isolation)
- Sử dụng duy nhất virtual environment cục bộ tại `<PROJECT_ROOT>\.venv`.
- Khi khởi tạo `.venv` ở Phase 1.1, chỉ định tường minh đường dẫn Python 3.12.10 thực tế trên máy (`"$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv` trên Windows, tránh để `PATH` gọi nhầm `miniconda3`).
- Xác minh `sys.executable`, `sys.prefix` và vị trí `pip` trước khi cài đặt; luôn ưu tiên chạy `.venv\Scripts\python.exe -m pip`.
- Cài đặt theo **quy trình hai bước** (không dùng `--extra-index-url` do pip không bảo đảm thứ tự ưu tiên index): (1) cài cặp `torch` và `torchvision` bản CPU từ kho PyTorch CPU chính thức và xác minh `+cpu` / `cuda=None`; (2) cài phần còn lại từ PyPI. Kiểm tra thực tế phụ thuộc tracking theo đúng phiên bản `ultralytics` đang dùng (với `ultralytics==8.4.268` hiện chưa cần cài `lap`/`lapx`, không khái quát cho mọi phiên bản; cần kiểm chứng toàn bộ ByteTrack ở Phase 1.4 và kiểm tra lại nếu đổi phiên bản `ultralytics`); chạy `pip check` và kiểm tra device sau khi cài.
- **Không cho thư viện tự ý cài đặt phụ thuộc lúc chạy** (bật `YOLO_AUTOINSTALL=False` ở cấp tiến trình/workspace).
- Kiểm soát cache cục bộ (`PIP_CACHE_DIR`, `YOLO_CONFIG_DIR`, `TORCH_HOME` vào `.cache/`) **chỉ bằng biến môi trường cấp tiến trình/workspace**, không sửa biến môi trường hệ thống.
- **Không** cài đặt thư viện Python toàn cục, **không** nâng cấp/hạ cấp gói trong môi trường của dự án khác, **không** chỉnh sửa Miniconda/Anaconda hiện có.

### 3.3. Bảo vệ hệ thống (System Protection)
**Nghiêm cấm tự ý thay đổi:**
- Windows Settings, biến môi trường `PATH` và Environment Variables toàn cục.
- Python toàn cục, Node.js toàn cục, Anaconda/Miniconda, CUDA, GPU Driver.
- Ollama, Hermes Agent.
- Git global configuration (`git config --global ...`).
- Antigravity global settings, global skills, global MCP configuration.

**Nghiêm cấm tự ý:** gỡ phần mềm, chạy quyền Administrator, kill process, dừng server của dự án khác, xóa thư mục dùng chung, tải model hoặc dataset dung lượng lớn khi chưa được phê duyệt.

### 3.4. Quy trình khi phát hiện xung đột tài nguyên hoặc phần mềm
1. Dừng ngay thao tác hiện tại.
2. Giải thích rõ nguyên nhân xung đột.
3. Phân tích phạm vi ảnh hưởng tới máy và hai dự án hiện có.
4. Đề xuất phương án cách ly an toàn.
5. Chờ người dùng phê duyệt trước khi tiếp tục.

---

## 4. Quy chuẩn kỹ thuật, AI Engineering và Cấu hình

- **Kiến trúc & Cấu hình:**
  - Modular Architecture, Separation of Concerns, Configuration-driven Development.
  - Phân tách rõ vai trò: `configs/*.yaml` cho thuật toán/ngưỡng và `.env` cho môi trường/secrets/override theo thứ tự ưu tiên `CLI/Process > .env > YAML > Default`.
  - Mọi đường dẫn runtime phải giải quyết theo `PROJECT_ROOT`, không phụ thuộc tùy tiện vào `CWD`.
- **Phong cách Python:** Tuân thủ PEP 8, kiểm tra bằng `Ruff`; sử dụng Type Hints đầy đủ; viết docstring và comment giải thích bằng tiếng Việt.
- **Quy chuẩn AI & Tracking:**
  - Chỉ chạy **một lần suy luận trên mỗi khung hình** (`model.track(persist=True)`), không gọi `predict()` rồi `track()` lặp lại; reset tracker và buffer khi đổi nguồn/phiên; xử lý trường hợp chưa có `Track ID`.
  - `Track ID` chỉ là mã theo dõi tạm thời, không phải danh tính con người; `RECOVERY` chỉ là phục hồi tư thế quan sát được, không phải phục hồi sức khỏe.
  - Người mới xuất hiện đang nằm khởi tạo `UNKNOWN`, không mặc định `NORMAL`; mất `Track ID` không đóng sự kiện đang mở; chống cảnh báo lặp theo `Event Lifecycle + event_id` (cooldown chỉ hỗ trợ).
  - Tách bạch timestamp timeline video (MP4), timestamp webcam (`monotonic`), thời gian inference và thời gian phát cảnh báo; vận tốc phải dùng `dt` thực tế.
  - Một AI Worker duy nhất cho mỗi nguồn video, tách khỏi FastAPI event loop, dùng Bounded Buffer.
- **Trung thực dữ liệu, Đánh giá và Bảo vệ tập Test:**
  - Không dùng mock data làm dữ liệu thật, không công bố FPS hay chỉ số chưa đo thực tế, không nhầm Pose `mAP` với Fall Detection `F1`.
  - Không gọi điểm heuristic của rule-based là "xác suất té ngã".
  - Chia Group Split **trước** khi tạo sliding window; không để cửa sổ vượt biên video/split; không dùng frame tương lai cho đặc trưng đánh giá realtime; fit Scaler/Imputer chỉ trên Train từng fold.
  - **Bảo vệ tuyệt đối tập Test:** chỉ đánh giá trên Test sau khi khóa toàn bộ mô hình, preprocessing và threshold trên Train/Validation; không dùng kết quả Test để quay lại chọn/tinh chỉnh mô hình.
- **Xử lý lỗi & Bảo mật:**
  - `CAMERA_AUTOSTART=false`, `TELEGRAM_ENABLED=false`, `TELEGRAM_SEND_SNAPSHOT=false`, `SAVE_RAW_VIDEO=false`, `SAVE_EVENT_SNAPSHOT=false` mặc định.
  - Lỗi Telegram không làm gián đoạn AI inference; lỗi Database phải ghi nhận rõ ràng, không báo lưu thành công giả.
  - Redact secrets trong log, URL và lỗi API; kiểm tra WebSocket `Origin`; không coi CORS hay localhost là xác thực đầy đủ; không tự động lưu ảnh người dùng vào logs/debug.

---

## 5. Quản lý Skill, Extension và MCP Server

- Ưu tiên custom skill cấp workspace tại `.agents/skills/<skill-name>/SKILL.md` — mỗi skill phải **ngắn gọn, có nhiệm vụ rõ ràng, không sao chép toàn bộ `AGENTS.md`**.
- **Không** tự ý tạo, sửa hoặc xóa global skill.
- **Không** tự ý cài đặt Extension mới, tạo Skill mới, hoặc kết nối/cấp quyền cho MCP Server bên ngoài khi chưa được phê duyệt.
- Mọi công cụ bên thứ ba phải được xác minh nguồn gốc, giấy phép, mã nguồn/script và quyền truy cập trước khi sử dụng.

---

## 6. Quy trình Git, Giấy phép và Quy chuẩn Commit tiếng Việt

### 6.1. Nguyên tắc an toàn Git & Giấy phép
- **Nghiêm cấm tự ý:** `git init`, tạo remote repo, đổi chế độ Public/Private, đẩy trực tiếp lên `main` từ phase phát triển mới, tự ý merge Pull Request, `git push --force`, thay đổi `remote`, viết lại Git history, đổi `git config --global`, hay thay đổi tệp `LICENSE` (`AGPL-3.0-only`) khi chưa được phê duyệt.
- **Quy trình Feature Branch & Draft Pull Request (áp dụng từ Phase 1.3):** Tạo nhánh tính năng từ `main` sạch -> triển khai & kiểm thử -> commit bằng danh tính cục bộ -> push nhánh tính năng -> tạo **Draft Pull Request** về `main` -> dừng chờ người dùng nghiệm thu và phê duyệt merge.
- Kiểm tra trạng thái remote trước khi đồng bộ; nếu remote đã có lịch sử, **dừng lại** và đề xuất phương án tích hợp an toàn (không ghi đè, không `force push`).
- Duy trì tuân thủ giấy phép **`AGPL-3.0-only`** của FallGuard AI (đồng bộ với Ultralytics `AGPL-3.0`) và cập nhật `docs/THIRD_PARTY_NOTICES.md` mỗi khi thêm dependency, trọng số mô hình, bộ dữ liệu hoặc triển khai dịch vụ mạng (lưu ý AGPL-3.0 Section 13 ở Phase 5–6). Không coi riêng tệp `LICENSE` là bảo đảm tuân thủ toàn diện cho mọi phân phối tương lai.

### 6.2. Quy chuẩn Conventional Commits tiếng Việt
Định dạng: `<type>: <mô tả ngắn gọn bằng tiếng Việt>` (`docs:`, `feat:`, `fix:`, `test:`, `refactor:`, `chore:`, `perf:`).

### 6.3. Checklist bắt buộc trước mỗi lần Commit / Push
1. Xác minh đúng thư mục gốc dự án `<PROJECT_ROOT>`.
2. Kiểm tra nhánh hiện tại và remote URL (`git branch`, `git remote -v`).
3. Kiểm tra toàn bộ thay đổi và tệp chưa theo dõi (`git status --untracked-files=all`).
4. Kiểm tra chính xác phần đã stage bằng `git diff --cached`.
5. Kiểm tra danh sách tệp thực sự được Git theo dõi (`git ls-files`) — lưu ý `.gitignore` không bảo vệ tệp nhạy cảm đã được theo dõi từ trước.
6. Liệt kê rõ danh sách tệp dự kiến commit và dự kiến đưa lên GitHub.
7. Quét secrets, dữ liệu cá nhân, tệp runtime (`data/`, `.cache/`, SQLite `-wal`/`-shm`), weights, dataset, output Jupyter Notebook, screenshot và đường dẫn tuyệt đối/username cục bộ trước khi công khai.
8. Đề xuất commit message bằng tiếng Việt theo Conventional Commits và báo cáo kết quả kiểm thử/lint/build thực tế.
9. Chờ người dùng phê duyệt rồi mới thực hiện.

---

## 7. Quy trình làm việc, Kiểm thử và Điều kiện dừng bắt buộc

Mọi phase bắt buộc thực hiện tuần tự theo chu trình:

`ANALYZE -> PLAN -> IMPLEMENT -> TEST -> REVIEW -> DOCUMENT -> CHECKPOINT -> WAIT FOR APPROVAL`

1. Đọc `AGENTS.md` và `progress.md` trước khi làm việc.
2. Giữ chặt phạm vi phase đã được phê duyệt; **không bao giờ tự động chuyển sang phase tiếp theo** khi chưa có phê duyệt tường minh.
3. Không bỏ qua lỗi; không báo `PASS` cho bài kiểm thử chưa thực thi thực tế; phân loại trạng thái trung thực (`PASS`, `FAIL`, `BLOCKED`, `PARTIAL`, `NOT RUN`, `UNVERIFIED`).
4. Giải thích các quyết định kỹ thuật quan trọng theo vai trò Technical Mentor và cập nhật `progress.md` sau mỗi cột mốc.
5. Dừng ngay và báo cáo nếu gặp rủi ro ảnh hưởng tới hệ thống chung, vi phạm giấy phép, thiếu quyền truy cập phần cứng hoặc xung đột tài nguyên.
