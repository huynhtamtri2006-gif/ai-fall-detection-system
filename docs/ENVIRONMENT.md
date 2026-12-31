# BÁO CÁO KIỂM TRA MÔI TRƯỜNG VÀ CHIẾN LƯỢC CÁCH LY — FALLGUARD AI

- **Ngày kiểm tra môi trường:** 31/12/2026
- **Cập nhật gần nhất:** Phase 1.1A (31/12/2026 — Review quy trình 2 bước CPU-first, nguồn gốc dependency & đồng bộ `lap`/`lapx`)
- **Workspace mục tiêu:** `<PROJECT_ROOT>` (thư mục gốc dự án FallGuard AI, đặt độc lập trên phân vùng dữ liệu `D:\`)

---

## 1. Kết quả kiểm tra phần cứng và hệ điều hành

| Hạng mục | Giá trị xác minh thực tế | Trạng thái | Ghi chú kỹ thuật |
| :--- | :--- | :---: | :--- |
| **Operating System** | Windows 11 Home Single Language 26H2 (64-bit, Build `26300.10251`, NT `10.0.26300.0`) | `PASS` | Registry `ProductName` hiển thị chuỗi tương thích legacy `Windows 10 Home Single Language`, nhưng `CurrentBuild = 26300` (`>= 22000`) và `DisplayVersion 26H2` là Windows 11 64-bit. |
| **Workspace Path** | `<PROJECT_ROOT>` (phân vùng dữ liệu `D:\`) | `PASS` | Tách biệt hoàn toàn khỏi hai dự án hiện có và phân vùng hệ thống `C:\`. |
| **CPU Model** | 13th Gen Intel(R) Core(TM) i7-1355U (12 logical processors, xung nhịp danh định ~2611 MHz) | `PASS` | CPU thế hệ 13 (Raptor Lake-U), hỗ trợ tốt suy luận CPU với mô hình nhẹ. |
| **RAM** | Tổng **15.69 GB** (~16 GB) / Khả dụng tại lúc kiểm tra: **5.25 GB** | `PASS` | Đủ cho phát triển AI cục bộ; cần dùng Bounded Buffer và tránh chạy đồng thời nhiều dịch vụ nặng. |
| **GPU Model** | NVIDIA GeForce MX550 (Driver `610.60`, WDDM, giới hạn công suất 18W) | `PASS` | GPU rời phân khúc phổ thông (entry-level mobile GPU). |
| **VRAM** | **2048 MiB (~2 GB)** (0 MiB đang sử dụng tại thời điểm kiểm tra) | `PASS` | VRAM 2 GB bị giới hạn chặt khi chia sẻ với WDDM Windows. |
| **CUDA Driver / Toolkit** | `nvidia-smi` báo hỗ trợ CUDA UMD `13.3`; **`nvcc` không tìm thấy** (chưa cài CUDA Toolkit hệ thống) | `PARTIAL` | **Lưu ý kỹ thuật chính xác:** Thiếu CUDA Toolkit cục bộ (`nvcc`) **KHÔNG đồng nghĩa** PyTorch không thể dùng GPU (vì các wheel PyTorch CUDA chính thức đi kèm runtime CUDA riêng). Tuy nhiên, dự án vẫn chủ động chọn **CPU-first** vì lý do VRAM 2 GB, độ ổn định và cách ly tài nguyên với dự án **AI LOCAL (Ollama)**. |
| **Disk — Ổ `C:\`** | Tổng **267.69 GB** / Trống **42.05 GB** | `PASS` | Hạn chế ghi cache nặng (pip/torch/ultralytics) lên ổ `C:\`. |
| **Disk — Ổ `D:\`** | Tổng **185.29 GB** / Trống **124.79 GB** | `PASS` | Đủ rộng cho `.venv`, `.cache/`, mã nguồn và UR Fall Dataset; không đủ cho bản thô đầy đủ UP-Fall (~812–850 GB). |

---

## 2. Kết quả kiểm tra phần mềm và công cụ dòng lệnh

| Công cụ | Trạng thái & Phiên bản xác minh | Đường dẫn thực thi (trên máy phát triển hiện tại) | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Python 3.12 (Đề xuất chính)** | `Python 3.12.10` | `<USER_HOME>\AppData\Local\Programs\Python\Python312\python.exe` | `PASS` |
| **Python 3.13** | `Python 3.13.12` | `<USER_HOME>\AppData\Local\Programs\Python\Python313\python.exe` | `PASS` |
| **Miniconda3 Python** | Có trong `PATH` (đứng trước Python 3.12), bị hạn chế truy cập trong sandbox | `<USER_HOME>\miniconda3\python.exe` | `UNVERIFIED` |
| **Git** | `git version 2.53.0.windows.3` | `C:\Program Files\Git\cmd\git.exe` | `PASS` |
| **Node.js** | `v26.15.1` | `C:\Program Files\nodejs\node.exe` | `PASS` |
| **npm** | `11.21.3` | `C:\Program Files\nodejs\npm.ps1` | `PASS` |
| **GitHub CLI (`gh`)** | Đã cài đặt, không đọc được cấu hình xác thực trong sandbox | `C:\Program Files\GitHub CLI` | `UNVERIFIED` |
| **Ruff** | Chưa cài toàn cục (`NOT_FOUND`) | — | `NOT RUN` (sẽ cài vào `.venv` ở Phase 1.1) |
| **Docker** | Chưa cài đặt (`NOT_FOUND`) | — | `NOT RUN` (chỉ cân nhắc giai đoạn mở rộng) |
| **Ollama** | Phát hiện trong `PATH` (thuộc dự án **AI LOCAL**) | `<USER_HOME>\AppData\Local\Programs\Ollama` | **KHÔNG ĐỤNG CHẠM** |

*(Lưu ý khi công bố tài liệu cài đặt lên GitHub ở các phase sau: luôn cung cấp hướng dẫn portable theo chuẩn Python 3.12, không giả định máy khác có cùng đường dẫn thư mục hay username Windows.)*

---

## 3. Đánh giá phần cứng và mục tiêu hiệu năng thử nghiệm

1. **Lựa chọn chiến lược `CPU-first` với Python `3.12.10`:**
   - CPU Intel Core i7-1355U (12 logical processors) + 16 GB RAM phù hợp chạy single-pass `YOLOv8n-Pose` + `ByteTrack` và huấn luyện `Random Forest` / `SVM` trên `Scikit-learn`.
   - GPU NVIDIA GeForce MX550 chỉ có 2 GB VRAM trên WDDM, dễ OOM khi chạy song song ứng dụng khác và có nguy cơ tranh chấp VRAM với **AI LOCAL (Ollama)**; ngoài ra cài PyTorch bản CPU gọn nhẹ hơn hàng GB so với bản CUDA wheel.
   - Không loại trừ khả năng đánh giá thêm GPU về sau nếu thực sự cần thiết ở nghiên cứu nâng cao, nhưng **CPU-first là cấu hình chuẩn bắt buộc cho toàn bộ MVP**.
2. **Mục tiêu FPS chỉ là mục tiêu thử nghiệm:**
   - Mọi kỳ vọng tốc độ (ví dụ mục tiêu thử nghiệm 8–15 FPS trên CPU tùy độ phân giải và `imgsz`) **chưa được kiểm chứng**. Hiệu năng thực tế phải được đo bằng benchmark có kiểm soát tại **Phase 1.6** trước khi đưa ra bất kỳ kết luận nào.

---

## 4. Quy chuẩn thiết lập `.venv`, Quản lý Dependency và Kiểm soát Cache (Phase 1.1)

Để bảo vệ tuyệt đối hệ thống chung, Miniconda3 và hai dự án hiện có (**TIỆM NGÀY XƯA**, **AI LOCAL**), Phase 1.1 bắt buộc tuân thủ:

### 4.1. Khởi tạo và xác minh `.venv` cách ly tuyệt đối
1. **Tạo `.venv` bằng đường dẫn tuyệt đối tới bản cài đặt Python 3.12.10 trên máy** (vì `miniconda3` đang đứng trước trong `PATH`; trên máy khác có thể dùng `py -3.12 -m venv .venv` hoặc đường dẫn `python3.12` tương ứng):
   ```powershell
   & "<PYTHON_312_EXE>" -m venv .venv
   # Ví dụ trên Windows cài theo user: "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
   ```
2. **Xác minh ngay sau khi tạo** (bắt buộc chạy trước khi cài bất kỳ thư viện nào):
   - Kiểm tra `sys.executable` trỏ đúng vào `.venv\Scripts\python.exe`.
   - Kiểm tra `sys.prefix` trỏ đúng vào `<PROJECT_ROOT>\.venv`.
   - Kiểm tra vị trí `pip` thông qua `.venv\Scripts\python.exe -m pip --version`.
3. **Luôn ưu tiên cài gói qua `.venv\Scripts\python.exe -m pip`** thay vì gọi `pip` trần.

### 4.2. Quy trình cài đặt hai bước CPU-first và kiểm soát phụ thuộc
- **Quy trình cài đặt hai bước bắt buộc (KHÔNG dùng `--extra-index-url` vì `pip` không bảo đảm thứ tự ưu tiên giữa các index):**
  1. **Bước 1 — Cài PyTorch & Torchvision bản CPU từ kho chính thức PyTorch:**
     `.\.venv\Scripts\python.exe -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu`
     Sau đó xác minh `torch.__version__ == "2.16.0+cpu"`, `torch.version.cuda is None`, `torchvision.__version__ == "0.29.2+cpu"`.
  2. **Bước 2 — Cài các dependency còn lại từ PyPI:**
     `.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt` (hoặc `requirements.txt` cho runtime).
- **Phân biệt nhãn phiên bản wheel:**
  - `torch==2.16.0` / `torchvision==0.29.2` (khai báo trong `pyproject.toml`): mã phiên bản chung theo PEP 440, không quy định loại wheel.
  - `torch==2.16.0+cpu` / `torchvision==0.29.2+cpu` (khai báo trong `requirements.txt` và `requirements-win-cpu.lock.txt`): nhãn wheel CPU cài từ kho `https://download.pytorch.org/whl/cpu`. Quy trình cài đặt được hỗ trợ hiện tại là **hai bước với `requirements*.txt`**, chưa hỗ trợ `pip install .`.
- **Nhóm AI/CV & Tracking:** `ultralytics==8.4.268`, `opencv-python==5.1.0.95`, `numpy==2.5.5`, `PyYAML==6.0.5`.
  - **Quyết định về `lap`/`lapx` (phạm vi theo phiên bản):** Kiểm tra trực tiếp mã nguồn `ultralytics==8.4.268` cho thấy phiên bản này hiện chưa cần `lap` hay `lapx`. **Không khái quát kết luận này cho mọi phiên bản Ultralytics**; cần kiểm chứng toàn bộ pipeline ByteTrack tại Phase 1.4 và phải kiểm tra lại phụ thuộc tracking nếu thay đổi phiên bản Ultralytics về sau.
- **Nhóm kiểm thử & chất lượng mã:** `pytest==9.2.0`, `ruff==0.17.8`.
- **Chặn tự động cài đặt phụ thuộc lúc chạy:** Thiết lập biến môi trường cấp tiến trình `YOLO_AUTOINSTALL=False` để thư viện **không tự ý chạy `pip install`** ngoài danh sách đã được phê duyệt.
- **Kiểm tra sau cài đặt:** Chạy `.\.venv\Scripts\python.exe -m pip check` (lưu ý: `pip check` đạt không đồng nghĩa đã kiểm toán bảo mật/giấy phép toàn diện) và chạy smoke test thực tế cho `torch`, `torchvision`, `cv2`, `numpy`, `yaml`, `ultralytics`.

### 4.3. Kiểm soát Cache cục bộ cấp tiến trình/workspace (KHÔNG sửa biến hệ thống)
- Để hạn chế ghi đầy ổ `C:\` và giữ mọi tệp tạm trong dự án, chỉ sử dụng **biến môi trường cấp tiến trình hoặc cấu hình trong `.env` cục bộ** (tuyệt đối không sửa Windows Environment Variables hay `PATH` toàn cục):
  - `PIP_CACHE_DIR=<PROJECT_ROOT>\.cache\pip` (khi chạy lệnh cài gói trong phiên terminal Phase 1.1).
  - `YOLO_CONFIG_DIR=<PROJECT_ROOT>\.cache\ultralytics`
  - `TORCH_HOME=<PROJECT_ROOT>\.cache\torch`
- Thư mục `.cache/` đã được loại trừ hoàn toàn trong `.gitignore`.

### 4.4. Kết quả thiết lập thực tế tại Phase 1.1 (31/12/2026)

| Hạng mục xác minh | Kết quả thực tế | Trạng thái |
| :--- | :--- | :---: |
| **Interpreter trong `.venv`** | `Python 3.12.10` (`64bit AMD64`), `sys.executable = <PROJECT_ROOT>\.venv\Scripts\python.exe`, `sys.prefix = <PROJECT_ROOT>\.venv`, `sys.base_prefix` trỏ đúng bản Python 3.12.10 độc lập (không trỏ vào Miniconda3) | `PASS` |
| **Công cụ quản lý gói** | `pip 25.0.1` bên trong `<PROJECT_ROOT>\.venv\Lib\site-packages\pip` | `PASS` |
| **Thư viện trực tiếp đã cài** | `torch==2.16.0+cpu` (`torch.version.cuda=None`), `torchvision==0.29.2+cpu`, `ultralytics==8.4.268`, `opencv-python==5.1.0.95`, `numpy==2.5.5`, `PyYAML==6.0.5`, `pytest==9.2.0`, `ruff==0.17.8` | `PASS` |
| **Yêu cầu gói Tracking (`lap`/`lapx`)** | Kiểm tra mã nguồn `ultralytics==8.4.268` (`trackers/utils/matching.py`, `utils/ops.py`): hiện chưa cần `lap`/`lapx` (dùng bộ giải tuyến tính thuần NumPy tích hợp sẵn). **Không khái quát cho mọi phiên bản Ultralytics**; cần kiểm chứng toàn bộ ByteTrack ở Phase 1.4 và kiểm tra lại nếu đổi phiên bản Ultralytics | `PASS` (cho `8.4.268`) |
| **Kiểm soát cache & auto-install** | Tiến trình Python nhận đúng `PIP_CACHE_DIR`, `TORCH_HOME`, `YOLO_CONFIG_DIR` trong `.cache/` và `YOLO_AUTOINSTALL=False`; Ultralytics tạo `settings.json` ngay trong `.cache\ultralytics\Ultralytics\` | `PASS` |
| **Kiểm tra nhất quán (`pip check`)** | `No broken requirements found.` (Exit code `0`, tổng 38 gói gồm 8 trực tiếp + 30 bắc cầu/nền) | `PASS` |
| **Dung lượng chiếm dụng thực tế** | `.venv`: **949.15 MB**; `.cache`: **224.86 MB**; Tổng: **1,174.01 MB (~1.15 GB)** trên ổ `D:\` | `PASS` |
| **Tệp tái lập môi trường** | `requirements.txt` (trực tiếp), `requirements-dev.txt` (dev), `requirements-win-cpu.lock.txt` (ảnh chụp 37 gói Windows CPU, không dùng `--extra-index-url`), `pyproject.toml` (metadata + Ruff/Pytest) | `PASS` (tệp cấu hình) |
| **Tái lập từ đầu vào `.venv` mới** | Chưa chạy cài đặt thử trên một `.venv` trống mới từ đầu (và chưa kiểm chứng trên Linux/macOS) | `NOT RUN` / `UNVERIFIED` |

**Hướng dẫn khởi chạy interpreter không cần activate terminal (PowerShell — không thay đổi Execution Policy):**
```powershell
$env:YOLO_AUTOINSTALL = "False"
$env:YOLO_CONFIG_DIR = (Join-Path (Get-Location) ".cache\ultralytics")
$env:TORCH_HOME = (Join-Path (Get-Location) ".cache\torch")
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
```

---

## 5. Phân tích nguy cơ xung đột và cam kết cách ly

1. **Miniconda3 đứng trước Python 3.12 trong `PATH` (Cao):** Khắc phục bằng việc luôn gọi đường dẫn tuyệt đối khi tạo `.venv` và luôn chạy `.venv\Scripts\python.exe`.
2. **Python 3.13.12 song song trên máy (Trung bình):** Khóa chuẩn sử dụng `Python 3.12.10` để đảm bảo tương thích wheel AI ổn định.
3. **Node.js `v26.15.1` trên máy (Thấp–Trung bình):** Không nâng/hạ cấp Node.js toàn cục để không ảnh hưởng **TIỆM NGÀY XƯA**; chọn gói React/Vite tương thích khi tới Phase 6.
4. **Cổng localhost & tài nguyên GPU/RAM (Trung bình):** Backend `127.0.0.1:8000` và Frontend `127.0.0.1:5173` có thể cấu hình lại qua `.env` nếu trùng cổng; không dừng tiến trình của dự án khác; giữ chế độ CPU-first để không tranh chấp GPU với Ollama (**AI LOCAL**).
5. **Phạm vi thao tác thực tế đã kiểm soát (Phase 0, 0.1, 00.2–00.3 & Phase 1.1):** Chỉ đọc thông tin hệ thống và chỉ tạo/chỉnh sửa tài liệu, tệp cấu hình tái lập, `.venv` và `.cache/` bên trong `<PROJECT_ROOT>`. Không cài gói vào Python toàn cục hay Miniconda3, không thay đổi biến môi trường hệ thống hay PowerShell Execution Policy, không thao tác bất kỳ tệp hay cấu hình nào của hai dự án cũ.
