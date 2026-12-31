# BÁO CÁO KIỂM KÊ EXTENSION, SKILL VÀ MCP SERVER — FALLGUARD AI

*(Cập nhật tại Phase 1.1 — 31/12/2026: Đã cài đặt xong bộ thư viện Python CPU-first vào `.venv`; chưa cài Extension mới, chưa tạo Skill và chưa kết nối MCP Server mới)*

**Quy ước phân loại trạng thái:**
- `INSTALLED`: Đã xác minh đang được cài đặt trong Antigravity IDE.
- `REQUIRED`: Bắt buộc cần cho đúng giai đoạn tương ứng.
- `RECOMMENDED`: Nên cài đặt để nâng cao chất lượng mã và hiệu suất làm việc.
- `OPTIONAL`: Tùy chọn, không bắt buộc.
- `NOT NEEDED`: Chưa cần thiết trong phạm vi hiện tại.
- `UNVERIFIED`: Chưa thể xác minh trực tiếp trong phạm vi đọc của sandbox.

---

## 1. Kiểm kê Extension trong Antigravity IDE (Extension Audit)

Kiểm kê thực tế từ thư mục cài đặt Antigravity IDE (`<USER_HOME>\.antigravity\extensions`):

- **Extensions đã có sẵn (`INSTALLED`):** `Python`, `Python Debugger`, `Python Environments`, `GitLens`.
- **Extensions đề xuất cài bổ sung cho Phase 1 (chỉ cài khi người dùng phê duyệt):** `Ruff`, `BasedPyright`.

| Tên công cụ | Loại | Nhà phát hành / Nguồn chính thức | Trạng thái trong Antigravity IDE | Tương thích Antigravity IDE | Công dụng & Quyền truy cập | Phase sử dụng | Mức ưu tiên | Rủi ro | Cần cài thêm? |
| :--- | :---: | :--- | :---: | :---: | :--- | :---: | :---: | :--- | :---: |
| **Python** (`ms-python.python`) | Extension | Microsoft (Open VSX / VS Marketplace) | `INSTALLED` (`v2026.4.0`) | Đã xác minh tương thích | Hỗ trợ Python, chọn interpreter `.venv`, chạy test. Quyền: đọc/chạy interpreter trong workspace. | Phase 1–7 | `REQUIRED` | Thấp | **Không** (đã có) |
| **Python Debugger** (`ms-python.debugpy`) | Extension | Microsoft | `INSTALLED` (`v2026.6.0`) | Đã xác minh tương thích | Gỡ lỗi từng dòng mã Python, đặt breakpoint. | Phase 1–7 | `REQUIRED` | Thấp | **Không** (đã có) |
| **Python Environments** (`ms-python.vscode-python-envs`) | Extension | Microsoft | `INSTALLED` (`v1.20.1`) | Đã xác minh tương thích | Nhận diện và quản lý môi trường ảo `.venv`. | Phase 1–7 | `RECOMMENDED` | Thấp | **Không** (đã có) |
| **GitLens** (`eamodio.gitlens`) | Extension | GitKraken (`eamodio`, Open VSX) | `INSTALLED` (`v17.12.2`) | Đã xác minh tương thích | Xem lịch sử commit, diff, blame cục bộ. | Phase 1–7 | `RECOMMENDED` | Thấp | **Không** (đã có) |
| **Ruff** (`charliermarsh.ruff`) | Extension | Astral (`charliermarsh`, Open VSX) | Chưa cài | Tương thích tốt Open VSX | Lint & format mã Python theo PEP 8 ngay trong IDE. | Phase 1–7 | `RECOMMENDED` | Thấp | **Có (Phase 1, chờ duyệt)** |
| **BasedPyright** (`detachhead.basedpyright`) | Extension | Community fork của Pyright (MIT, Open VSX) | Chưa cài | Tương thích tốt Open VSX | Kiểm tra Type Hints tĩnh, gợi ý mã thay thế hợp lệ cho Pylance. | Phase 1–7 | `RECOMMENDED` | Thấp (MIT) | **Có (Phase 1, chờ duyệt)** |
| **Pylance** (`ms-python.vscode-pylance`) | Extension | Microsoft (Độc quyền chỉ cho VS Code chính thức) | Chưa cài trong Antigravity | **Giới hạn giấy phép ngoài VS Code** | Phân tích kiểu tĩnh Python. | — | `NOT NEEDED` (thay bằng `BasedPyright`) | Trung bình (giới hạn bản quyền/tương thích) | **Không** |
| **Jupyter** (`ms-toolsai.jupyter`) | Extension | Microsoft (Open VSX) | Chưa cài trong Antigravity | Tương thích Open VSX | Mở và chạy `.ipynb` cho EDA & huấn luyện. | Phase 4 | `REQUIRED` (tại Phase 4) | Thấp | **Có (Phase 4, chờ duyệt)** |
| **SQLite Viewer** (`qwtel.sqlite-viewer`) | Extension | Florian Klampfer (`qwtel`, Open VSX) | Chưa cài | Tương thích Open VSX | Xem nhanh bảng sự kiện `.db`/`.sqlite` chế độ đọc. | Phase 5 | `RECOMMENDED` | Thấp | **Có (Phase 5, chờ duyệt)** |
| **REST Client** (`humao.rest-client`) | Extension | Huachao Mao (`humao`, Open VSX) | Chưa cài | Tương thích Open VSX | Gửi thử HTTP request từ tệp `.http`. | Phase 5 | `OPTIONAL` | Thấp (đã có Swagger `/docs`) | **Tùy chọn (Phase 5)** |
| **ESLint** (`dbaeumer.vscode-eslint`) | Extension | Microsoft / Dirk Baeumer (Open VSX) | Chưa cài | Tương thích Open VSX | Lint TypeScript/React. | Phase 6 | `RECOMMENDED` | Thấp | **Có (Phase 6, chờ duyệt)** |
| **Prettier** (`esbenp.prettier-vscode`) | Extension | Prettier (`esbenp`, Open VSX) | Chưa cài | Tương thích Open VSX | Định dạng mã Frontend nhất quán. | Phase 6 | `RECOMMENDED` | Thấp | **Có (Phase 6, chờ duyệt)** |
| **Docker** (`ms-azuretools.vscode-docker`) | Extension | Microsoft | Chưa cài | Tương thích Open VSX | Hỗ trợ Dockerfile/Compose. | Mở rộng | `NOT NEEDED` (chưa cài Docker) | Thấp | **Không** |

---

## 2. Chốt kế hoạch Skill cấp Workspace (`.agents/skills/`)

### 2.1. Hiện trạng Skill & Rules
- **Built-in Platform Skills của Antigravity (14 skill tích hợp sẵn):** Không xung đột với quy định dự án.
- **Global Custom Skills / Global Rules:** `UNVERIFIED` trong phạm vi sandbox; **không thay đổi bất kỳ global settings hay global skills nào**.
- **Workspace Skills (`.agents/skills/`):** Chưa tạo trong Phase 0 và Phase 0.1.

### 2.2. Nguyên tắc biên soạn Custom Workspace Skills
- Chỉ đặt trong phạm vi workspace tại `.agents/skills/<skill-name>/SKILL.md`.
- **Ngắn gọn, tập trung và có nhiệm vụ kỹ thuật rõ ràng** cho từng miền chuyên môn.
- **Tuyệt đối không sao chép lặp lại toàn bộ `AGENTS.md` vào từng skill** (chỉ tham chiếu ngắn tới `AGENTS.md` nếu cần và tập trung vào checklist/mẫu kỹ thuật đặc thù của skill đó).
- Chỉ tạo khi đến đúng giai đoạn sử dụng và được người dùng phê duyệt.

### 2.3. Lộ trình 7 Custom Workspace Skills

| Tên Skill | Nhóm giai đoạn tạo | Nhiệm vụ chuyên biệt (ngắn gọn, không lặp `AGENTS.md`) | Mức ưu tiên | Trạng thái |
| :--- | :---: | :--- | :---: | :---: |
| `python-engineering` | **Đợt 1 (Phase 1)** | Quy chuẩn Type Hints, cấu trúc module sạch, giải quyết đường dẫn theo `PROJECT_ROOT`, phân tầng cấu hình YAML/`.env`, xử lý lỗi tường minh. | `RECOMMENDED` | Chưa tạo (chờ duyệt) |
| `computer-vision` | **Đợt 1 (Phase 1)** | Quy chuẩn single-pass `model.track(persist=True)`, reset tracker theo phiên, xử lý `boxes.id is None`, tách timestamp video vs webcam, đo latency CPU. | `RECOMMENDED` | Chưa tạo (chờ duyệt) |
| `testing-debugging` | **Đợt 1 (Phase 1)** | Chiến lược Pytest fixtures an toàn, test tình huống biên (State Machine, Event Lifecycle, mất dấu, lỗi DB/Telegram), chống báo PASS giả. | `RECOMMENDED` | Chưa tạo (chờ duyệt) |
| `git-checkpoint` | **Đợt 1 (Phase 1)** | Checklist kiểm tra `git status`, `git diff --cached`, `git ls-files`, quét secrets/đường dẫn tuyệt đối, Conventional Commits tiếng Việt trước khi duyệt push. | `RECOMMENDED` | Chưa tạo (chờ duyệt) |
| `ml-engineering` | **Đợt 2 (Phase 3)** | Group Split trước khi tạo sliding window nhân quả, `sklearn.pipeline.Pipeline` trong fold, bảo vệ tập Test, xử lý mẫu số 0 và phân tích lỗi. | `RECOMMENDED` | Chưa tạo (Phase 3) |
| `fastapi-development` | **Đợt 3 (Phase 5)** | Tách AI Worker khỏi event loop, Bounded Buffer cho MJPEG Video Stream, WebSocket metadata + kiểm tra `Origin`, xử lý lỗi SQLite trung thực. | `RECOMMENDED` | Chưa tạo (Phase 5) |
| `security-review` | **Đợt 3 (Phase 5 hoặc sớm hơn trước thao tác cần rà soát bảo mật)** | Rà soát secrets, redaction trong log/URL/lỗi API, kiểm tra Notebook/screenshot trước khi công khai, đánh giá giấy phép dependency/weights/dataset. | `RECOMMENDED` | Chưa tạo (Phase 5 / khi cần) |

### 2.4. Đánh giá Skill UI/UX cộng đồng (`taste-skill`, `impeccable`, `ponytail`)
- Cả 3 đều ở trạng thái **`UNVERIFIED`** cục bộ và thuộc nguồn cộng đồng bên thứ ba.
- **Không sử dụng trong Phase 1–5** (giai đoạn AI Engine & Backend).
- `ponytail`: `NOT NEEDED` (nguyên tắc chống over-engineering đã nằm sẵn trong `AGENTS.md`).
- `taste-skill` và `impeccable`: `OPTIONAL` — chỉ xem xét kiểm toán toàn bộ mã nguồn/script ở đầu Phase 6 nếu muốn nâng chất lượng thẩm mỹ Dashboard.

---

## 3. Kế hoạch MCP Server (Không cài mới)

- Trạng thái `mcp_config.json` cục bộ: `UNVERIFIED` trong sandbox; không đọc/sửa global MCP config.
- **Quyết định chốt:** **Không cài đặt hay kết nối MCP Server mới.** Ưu tiên sử dụng:
  - **Git CLI (`git 2.53.0`)** cho toàn bộ quy trình Git có kiểm soát.
  - **Trình duyệt tích hợp sẵn của Antigravity** khi kiểm thử Dashboard ở Phase 6.
  - `Playwright MCP`, `GitHub MCP`, `Context7 MCP` đều ở mức `OPTIONAL` / chưa cần thiết.

---

## 4. Trạng thái cài đặt thực tế sau Phase 1.1

1. **Thư viện Python trong `.venv` (Python 3.12.10 — ĐÃ CÀI ĐẶT & VƯỢT QUA SMOKE TEST):**
   - Nhóm 1 (PyTorch CPU chính thức): `torch==2.16.0+cpu`, `torchvision==0.29.2+cpu`.
   - Nhóm 2 (Computer Vision & Cấu hình): `ultralytics==8.4.268`, `opencv-python==5.1.0.95`, `numpy==2.5.5`, `PyYAML==6.0.5`.
   - Nhóm 3 (Tracking): Kiểm tra mã nguồn `ultralytics==8.4.268` xác nhận phiên bản này hiện chưa cần cài `lap` hoặc `lapx` (dùng bộ giải tuyến tính thuần NumPy tích hợp sẵn `ultralytics.utils.ops.linear_sum_assignment`). **Không khái quát kết luận này cho mọi phiên bản Ultralytics**; cần kiểm chứng toàn bộ pipeline ByteTrack ở Phase 1.4 và kiểm tra lại nếu đổi phiên bản Ultralytics về sau.
   - Nhóm 4 (Kiểm thử & Chất lượng): `pytest==9.2.0`, `ruff==0.17.8`.
   - Kiểm tra `.\.venv\Scripts\python.exe -m pip check`: `PASS` (`No broken requirements found`).
2. **Extensions Antigravity IDE:** Chưa cài mới (`Ruff`, `BasedPyright` vẫn đang chờ người dùng phê duyệt nếu muốn cài thêm).
3. **Custom Workspace Skills:** Chưa tạo (4 skill đợt 1 vẫn đang chờ người dùng phê duyệt riêng).
4. **MCP Server:** Không cài mới.
