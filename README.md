# FallGuard AI — Hệ thống phát hiện người té ngã bằng AI qua camera thời gian thực

> **Trạng thái hiện tại:** `Phase 1.3B.1 — COMPLETED, WAITING FOR COMMIT AND PUSH APPROVAL` trên nhánh `feat/phase-1.3-video-pipeline` (đã chốt cấu hình mặc định tạm thời `imgsz=768, conf=0.40, kpt_conf=0.40` cho pipeline MP4 và giữ `--imgsz 640` làm cấu hình nhẹ đối chiếu; vá xác thực Boolean nghiêm ngặt trong `load_config()` và giới hạn chính xác đường dẫn `models/yolov8n-pose.pt` chặn thư mục con trùng tên; đạt **89/89 Pytest PASS** và kiểm chứng headless đủ `196/196` frame Video 01, `345/345` frame Video 02; **CHƯA stage/commit/push, CHƯA merge PR `#1`, chưa có Tracking/ByteTrack, chưa mở webcam, chưa phát hiện té ngã, Phase 1.3B.2 và Phase 1.4 chưa bắt đầu**).

> **Tuyên bố miễn trừ trách nhiệm:** FallGuard AI là **nguyên mẫu nghiên cứu (Research Prototype)** phục vụ mục đích học tập, thực nghiệm AI Engineering và xây dựng portfolio. Hệ thống **không phải thiết bị y tế**, không phải hệ thống an toàn đã được chứng nhận và **không thể thay thế hoàn toàn việc giám sát, hỗ trợ trực tiếp của con người**.

---

## 1. Giới thiệu dự án

- **Tên tiếng Việt:** Hệ thống phát hiện người té ngã bằng AI qua camera thời gian thực
- **Tên tiếng Anh:** AI-Powered Real-Time Fall Detection System
- **Tên sản phẩm:** FallGuard AI
- **Repository:** [https://github.com/huynhtamtri2006-gif/ai-fall-detection-system](https://github.com/huynhtamtri2006-gif/ai-fall-detection-system)
- **Lĩnh vực:** Artificial Intelligence, Computer Vision, Machine Learning, Deep Learning, Human Activity Recognition (HAR), AI Engineering

---

## 2. Bài toán và mục tiêu

### Bài toán
Té ngã là sự cố nguy hiểm đối với người cao tuổi hoặc người sống một mình. Bài toán đặt ra là phân tích chuỗi khung hình camera theo **thời gian thực** (dựa trên dòng thời gian nguồn thực tế `dt`) để phân biệt **sự kiện té ngã thực sự** với các hoạt động sinh hoạt bình thường dễ gây nhầm lẫn (ngồi xuống, cúi nhặt đồ, nằm nghỉ có chủ đích, tập thể dục), đồng thời xử lý an toàn tình huống che khuất và mất dấu đối tượng.

### Mục tiêu
1. Xây dựng đường ống Computer Vision gọn nhẹ theo hướng **CPU-first**, chạy **một lần suy luận duy nhất mỗi khung hình** (`YOLOv8n-Pose` + `ByteTrack` qua `model.track(persist=True)`), trích xuất 17 điểm khớp cơ thể và gán `Track ID` tạm thời.
   - *Lưu ý quan trọng:* **`Track ID` chỉ là mã theo dõi tạm thời trong phiên xử lý video, hoàn toàn không phải danh tính con người hay nhận diện sinh trắc học.**
2. Phát triển **Fall Detection Engine** tách biệt rõ **State Machine AI** (`NORMAL`, `SUSPECTED`, `FALL`, `RECOVERY` — chỉ là phục hồi tư thế quan sát được, `UNKNOWN`), **Event Lifecycle (`event_id`)** và **trạng thái tiếp nhận cảnh báo nghiệp vụ**, triển khai từ Rule-based Baseline (Level 1) đến Machine Learning (Level 2: Random Forest, SVM) và nghiên cứu nâng cao Deep Learning (Level 3: LSTM/GRU chỉ khi đủ điều kiện dữ liệu và phần cứng).
3. Đánh giá khoa học có bảo vệ tập Test (Group Split trước khi tạo sliding window nhân quả, đánh giá trọng tâm Event-level). **Hiện tại chưa có kết quả đánh giá thực nghiệm hay FPS thực đo** — mọi chỉ số sẽ chỉ được công bố sau khi đo thực tế ở các phase triển khai.
4. Hoàn thiện ứng dụng giám sát gồm AI Worker độc lập, Backend FastAPI (Video Stream + REST API + WebSocket), SQLite, cảnh báo Telegram và Web Dashboard theo nguyên tắc **Secure & Privacy by Default**.

---

## 3. Phân biệt trạng thái triển khai

| Nhóm hạng mục | Trạng thái hiện tại (Phase 1.3B.1 — WAITING FOR COMMIT AND PUSH APPROVAL) |
| :--- | :--- |
| **Đã hoàn thành** | Kiểm tra môi trường & 15 tài liệu nền (Checkpoint `bc2d0b8`), `.venv` Python 3.12.10 CPU-first (Checkpoint `2371fe1`), smoke test ảnh tĩnh YOLOv8n-Pose + giấy phép `AGPL-3.0-only` & `docs/THIRD_PARTY_NOTICES.md` (Checkpoint `190b7fa`), và **Phase 1.3 / 1.3A / 1.3A.1 / 1.3B.1 trên nhánh `feat/phase-1.3-video-pipeline`**: mô-đun đọc video MP4 (`backend/core/video_source.py`), pipeline YOLOv8n-Pose video (`backend/core/video_pipeline.py`), bảo mật đường dẫn output/cache/model & xác thực Boolean nghiêm ngặt, chốt mặc định tạm thời `imgsz=768` cho MP4 (hỗ trợ `--imgsz 640`), kiểm soát chất lượng Pose, CLI `scripts/demo_video.py` & `scripts/smoke_test_pose.py` đồng bộ, **89/89 Pytest PASS** và kiểm chứng toàn bộ 2 video MP4 thực tế trên CPU. |
| **Chưa triển khai (Dự kiến từ Phase 1.4 đến Phase 7)** | Tích hợp single-pass `YOLOv8n-Pose + ByteTrack` (Phase 1.4), Webcam có phép (Phase 1.5), Benchmark FPS chính thức (Phase 1.6), Fall Detection Engine (Phase 2), Dataset & Evaluation (Phase 3), huấn luyện ML/DL (Phase 4), Backend FastAPI/SQLite/Video Stream/Telegram (Phase 5), Frontend React Dashboard (Phase 6) & GitHub Actions CI (Phase 7). |

### Chức năng dự kiến — Nhóm MVP (Phase 1 đến Phase 5 cơ bản)
- Nhận luồng video đầu vào ưu tiên từ **tệp video `.mp4`** (theo timeline video gốc) và hỗ trợ **webcam laptop** (tắt tự động mở mặc định `CAMERA_AUTOSTART=false`, chỉ mở khi người dùng cho phép).
- Suy luận single-pass `YOLOv8n-Pose` + `ByteTrack` hiển thị bounding box, skeleton và `Track ID` tạm thời.
- Trích xuất đặc trưng tư thế & chuyển động nhân quả theo `dt` thực tế trên `TemporalBuffer` giới hạn.
- Rule-based Baseline + State Machine 5 trạng thái tách bạch với Event Lifecycle (`event_id`) để chống cảnh báo lặp bền vững (cooldown chỉ hỗ trợ).
- Chuẩn hóa dataset (ưu tiên UR Fall Detection Dataset) theo Group Split và đánh giá định lượng Baseline trên Train/Validation.
- AI Worker độc lập (1 pipeline/nguồn video) xuất Annotated Frames qua Video Stream (Bounded Buffer), kết hợp FastAPI REST API + WebSocket (trạng thái/metadata), SQLite (metadata sự kiện) và Telegram Bot (tắt mặc định, chỉ văn bản metadata).

### Chức năng dự kiến — Nhóm nâng cao (Phase 4 mở rộng & Phase 6–7)
- Huấn luyện và so sánh `Random Forest`, `SVM` (và nghiên cứu `LSTM`/`GRU` nếu dữ liệu và phần cứng đáp ứng — không bắt buộc).
- Giao diện Web Dashboard tiếng Việt (React + TypeScript + Vite): Video Stream trực tiếp, lịch sử sự kiện & xác nhận tiếp nhận, thống kê hiệu năng và cấu hình.
- Mở rộng camera IP/RTSP, thiết lập GitHub Actions CI và tài liệu hóa đóng gói Docker ở giai đoạn mở rộng.

---

## 4. Công nghệ dự kiến

| Nhóm | Công nghệ dự kiến | Vai trò |
| :--- | :--- | :--- |
| **AI & Computer Vision** | Python 3.12.10 (`.venv`), PyTorch `2.16.0+cpu` & Torchvision `0.29.2+cpu`, Ultralytics `8.4.268` (`YOLOv8n-Pose` + `ByteTrack`; với `8.4.268` hiện chưa cần `lap`/`lapx`, sẽ kiểm chứng toàn bộ pipeline ByteTrack ở Phase 1.4), OpenCV `5.1.0.95`, NumPy `2.5.5`, PyYAML `6.0.5`, Pandas (Phase 3) | Suy luận single-pass Pose + Tracking, xử lý video, cấu hình & trích xuất đặc trưng |
| **Machine Learning / DL** | Scikit-learn (`Random Forest`, `SVM`), Matplotlib, Seaborn, PyTorch (`LSTM`/`GRU` có điều kiện) | EDA, huấn luyện, Group Cross-Validation và so sánh mô hình |
| **Backend & Database** | FastAPI, SQLite, Video Stream (MJPEG / chốt ở Phase 5), REST API, WebSocket | AI Worker độc lập, luồng video, API trạng thái/metadata và lưu sự kiện |
| **Frontend** | React, TypeScript, Vite | Giao diện Web Dashboard giám sát |
| **Cảnh báo** | Telegram Bot API | Cảnh báo văn bản metadata bất đồng bộ (cô lập lỗi mạng) |
| **Kiểm thử & Chất lượng** | Pytest, Ruff | Kiểm thử tự động, lint & format mã Python |
| **Quản lý mã nguồn** | Git, GitHub, GitHub Actions | Quản lý phiên bản, commit tiếng Việt, CI kiểm thử |

---

## 5. Kiến trúc tổng thể (Thiết kế — Đã cập nhật luồng Video Stream)

```mermaid
flowchart LR
    A["Camera / Video MP4"] --> B["AI Worker Độc Lập (1 Pipeline/Nguồn: YOLOv8n-Pose + ByteTrack + State Machine)"]
    B --> C["Annotated Frames (Bounded Buffer)"]
    C --> D["Video Stream (MJPEG / Phase 5)"]
    D --> I["React Web Dashboard"]
    B --> E["Event Manager (Event Lifecycle + event_id)"]
    E --> F["SQLite Database (Metadata sự kiện)"]
    E --> G["Telegram Bot (Bất đồng bộ, cô lập lỗi)"]
    E --> H["FastAPI REST API & WebSocket (Trạng thái, Metrics, Metadata)"]
    H <--> I
```

Chi tiết kiến trúc 16 thành phần và toàn bộ 8 sơ đồ kỹ thuật được trình bày tại [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 6. Lộ trình phát triển

| Phase | Tên giai đoạn | Trạng thái |
| :--- | :--- | :--- |
| **Phase 0 & 0.1 (+ 00.2–00.3)** | Khởi tạo, kiểm tra môi trường, nghiên cứu, review tài liệu & Checkpoint GitHub đầu tiên (`bc2d0b8`) | **Hoàn thành (VERIFIED)** |
| **Phase 1.1 & 1.1A (+ 01.1B)** | Thiết lập `.venv` Python 3.12.10 CPU-first, review dependency & Checkpoint GitHub 02 (`2371fe1`) | **Hoàn thành (VERIFIED)** |
| **Phase 1.2 & 1.2A (+ 01.2B)** | Tải & xác minh `yolov8n-pose.pt`, `configs/default.yaml`, `scripts/smoke_test_pose.py`, 20/20 Pytest PASS, thiết lập giấy phép `AGPL-3.0-only` & Checkpoint 03 (`190b7fa`) | **Hoàn thành (VERIFIED)** |
| **Phase 1.3 – 1.3B.1** | Pipeline xử lý video MP4 cục bộ bằng OpenCV + YOLOv8n-Pose CPU, vá bảo mật đường dẫn/Boolean, siết kiểm soát chất lượng Pose, chốt mặc định tạm thời `imgsz=768` cho MP4 (hỗ trợ `--imgsz 640`) & nâng cấp HUD (`89/89` Pytest PASS) | **Hoàn thành — Chờ phê duyệt commit/push (Phase 1.3B.2)** |
| **Phase 1.4–1.7** | Pose + ByteTrack (Phase 1.4), Webcam có phép (Phase 1.5), Benchmark FPS (Phase 1.6) & Review (Phase 1.7) | Chưa bắt đầu |
| **Phase 2** | Xây dựng Fall Detection Engine (Feature Extraction theo `dt`, State Machine & Event Lifecycle) | Chưa bắt đầu |
| **Phase 3** | Chuẩn bị Dataset, Group Split chống leakage & đánh giá Baseline (Train/Validation) | Chưa bắt đầu |
| **Phase 4** | EDA, huấn luyện & so sánh ML/DL (nghiên cứu nâng cao; khóa mô hình trước khi đánh giá Test) | Chưa bắt đầu |
| **Phase 5** | Backend FastAPI (AI Worker, Video Stream, WebSocket, SQLite) & cảnh báo Telegram | Chưa bắt đầu |
| **Phase 6** | Giao diện Web Dashboard (React + TypeScript + Vite) | Chưa bắt đầu |
| **Phase 7** | Kiểm thử E2E/hồi quy, rà soát bảo mật/giấy phép, CI & hoàn thiện Portfolio | Chưa bắt đầu |

Chi tiết từng giai đoạn (bao gồm 7 bước nhỏ Phase 1.1–1.7) xem tại [docs/ROADMAP.md](docs/ROADMAP.md).

---

## 6.1. Hướng dẫn sử dụng CLI xử lý Video MP4 (Phase 1.3)

### Chuẩn bị video MP4 an toàn
- Đặt tệp video `.mp4` cục bộ dùng để thử nghiệm vào thư mục `results/tmp/` (đã được `.gitignore` loại trừ hoàn toàn khỏi Git).
- **Quy định bảo vệ dữ liệu:** Không chỉnh sửa hoặc ghi đè video gốc, không tải video lên dịch vụ bên ngoài và tuyệt đối không commit video gốc hay video kết quả lên GitHub.

### Lệnh chạy cơ bản (PowerShell, không bật preview và không lưu video mặc định)
```powershell
$env:YOLO_AUTOINSTALL = "False"
.\.venv\Scripts\python.exe scripts\demo_video.py --video results/tmp/video_test_1.mp4
.\.venv\Scripts\python.exe scripts\demo_video.py --video results/tmp/video_test_2.mp4
```

### Tùy chọn lưu video chú thích (chọn tên tệp mới chưa tồn tại trong `results/tmp/` để không ghi đè kết quả cũ), đối chiếu cấu hình nhẹ `--imgsz 640` hoặc bật chế độ chẩn đoán
```powershell
.\.venv\Scripts\python.exe scripts\demo_video.py --video results/tmp/video_test_1.mp4 --save-output results/tmp/video_test_1_run_new.mp4
.\.venv\Scripts\python.exe scripts\demo_video.py --video results/tmp/video_test_2.mp4 --imgsz 640 --save-output results/tmp/video_test_2_640_new.mp4
.\.venv\Scripts\python.exe scripts\demo_video.py --video results/tmp/video_test_2.mp4 --max-frames 100 --diagnostic-raw
```

- Các tham số CLI được hỗ trợ: `--video` (bắt buộc), `--config`, `--max-frames`, `--preview` (nhấn `Q` để thoát), `--save-output` (mặc định cấm ghi đè tệp đã tồn tại — luôn đặt tên tệp mới), `--confidence` (mặc định `0.40`, ngưỡng nhận diện người — không phải xác suất té ngã), `--keypoint-confidence` (mặc định `0.40`), `--imgsz` (mặc định tạm thời `768` cho pipeline MP4; dùng `--imgsz 640` cho phương án nhẹ đối chiếu khi triển khai webcam), `--diagnostic-raw` (bật nhãn chẩn đoán hiển thị thêm phân loại chất lượng Pose kỹ thuật).
- Thanh thông tin hiển thị `Phat hien tho: N | Pose du du lieu: M | Chua co Track ID` và nhãn hộp bao hiển thị `Phat hien #1 (0.90)` (kèm `[Can xac minh]` hoặc `[Chua co conf khop | Can xac minh]` nếu thiếu dữ liệu khớp):
  - `Pose du du lieu` (`sufficient`) chỉ phản ánh **chất lượng kỹ thuật của dữ liệu Pose** (đủ số khớp hợp lệ và độ tin cậy khớp), **tuyệt đối không khẳng định đối tượng chắc chắn là người thật**.
  - Số thứ tự `#N` được tạo lại theo từng khung hình (`model.predict()`), **không phải Track ID** xuyên suốt video. Theo dõi đối tượng bằng `ByteTrack` thuộc **Phase 1.4** (và `ByteTrack` cũng không bảo đảm loại bỏ mọi False Positive).
- **Quy trình phát triển GitHub (từ Phase 1.3):** Phát triển trên Feature Branch (`feat/phase-1.3-video-pipeline`), mở Pull Request `#1` về `main` và chỉ stage/commit/push/merge sau khi người dùng phê duyệt từng bước.

---

## 7. Tài liệu dự án

- [AGENTS.md](AGENTS.md) — Quy định vận hành bắt buộc và bảo vệ môi trường.
- [progress.md](progress.md) — Theo dõi tiến độ, kết quả review Phase 0.1 và checkpoint.
- [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md) — Đặc tả bài toán, phạm vi MVP và yêu cầu hệ thống.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Kiến trúc phần mềm, State Machine/Event Lifecycle và 8 sơ đồ Mermaid.
- [docs/ROADMAP.md](docs/ROADMAP.md) — Lộ trình chi tiết Phase 0–7 (gồm Phase 1.1–1.7) và tiêu chí nghiệm thu.
- [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) — Báo cáo kiểm tra phần cứng/phần mềm và chiến lược cách ly `.venv`/cache.
- [docs/TOOLING.md](docs/TOOLING.md) — Kiểm kê Extension, Skill và MCP Server.
- [docs/DATASET.md](docs/DATASET.md) — Nghiên cứu dataset (tách bạch đã/chưa xác minh) và pipeline chống leakage.
- [docs/EVALUATION.md](docs/EVALUATION.md) — Phương pháp đánh giá Frame/Clip/Event, 3 loại latency và bảo vệ tập Test.
- [LICENSE](LICENSE) — Toàn văn giấy phép mã nguồn mở GNU AGPL-3.0 (`AGPL-3.0-only`) cho mã nguồn FallGuard AI.
- [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md) — Thông báo bản quyền thư viện bên thứ ba, thông tin tải lại `yolov8n-pose.pt` và lưu ý tuân thủ.
- [docs/GITHUB_PLAN.md](docs/GITHUB_PLAN.md) — Kế hoạch Git workflow, bảo mật công khai và tuân thủ giấy phép `AGPL-3.0`.
- [docs/SECURITY_PRIVACY.md](docs/SECURITY_PRIVACY.md) — Chính sách quyền riêng tư camera, redaction secrets và giới hạn hệ thống.
- [docs/REFERENCES.md](docs/REFERENCES.md) — Danh mục nguồn tài liệu chính thức kèm trạng thái xác minh.

---

## 8. Hạn chế chính đã nhận diện

- Độ chính xác phụ thuộc vào góc đặt camera, điều kiện ánh sáng, độ phân giải suy luận (`imgsz`) và mức độ che khuất cơ thể; luôn tồn tại rủi ro False Positives và False Negatives (ví dụ: ở `imgsz=640`, thân cây tối màu trên Video 02 bị nhận diện nhầm ở 14 frame; ở mặc định tạm thời `imgsz=768`, không thấy khung nhận diện nhầm vùng cây qua kiểm tra video đầu ra nhưng vẫn còn trường hợp bỏ sót người ở frame `112`/`304`, bỏ sót một số người ngồi/ở xa và không khẳng định loại bỏ được mọi False Positive). Cấu hình `768` cũng làm tăng thời gian xử lý Video 02 kèm `VideoWriter` khoảng `23,4%` (`30,62s -> 37,80s`) và chưa được xác minh tối ưu cho webcam.
- Đánh giá chất lượng kỹ thuật dữ liệu Pose (`Pose du du lieu` / `sufficient`) chỉ xác nhận độ đầy đủ dữ liệu tọa độ và độ tin cậy khớp, **không** thay thế xác minh đối tượng thực sự là người.
- `ByteTrack` (Phase 1.4) có thể gặp `ID switch` hoặc `ID reuse` khi che khuất nặng, **không bảo đảm loại bỏ mọi False Positive**, và `Track ID` không phải nhận diện danh tính con người.
- Trạng thái `RECOVERY` chỉ phản ánh sự phục hồi tư thế quan sát được qua camera, không phải đánh giá phục hồi sức khỏe.
- Dữ liệu công khai quy mô nhỏ (như UR Fall) và chủ yếu do tình nguyện viên trẻ diễn tập; không thể thay thế đánh giá thực tế lâm sàng.

---

## 9. Giấy phép và Ghi nhận thành phần bên thứ ba

- **Giấy phép mã nguồn FallGuard AI:** **GNU Affero General Public License v3.0** (định danh SPDX: **`AGPL-3.0-only`**) — xem toàn văn pháp lý chính thức tại [LICENSE](LICENSE).
- **Bản quyền mã nguồn dự án:** Copyright (C) 2026 **Huỳnh Tâm Trí**.
- **Ghi nhận Ultralytics và YOLOv8n-Pose:** Dự án sử dụng thư viện **Ultralytics** (`ultralytics==8.4.268`) và mô hình tiền huấn luyện **YOLOv8n-Pose** (`yolov8n-pose.pt`, phát hành từ GitHub Releases chính thức `ultralytics/assets` tag `v8.4.0`) theo điều khoản **GNU AGPL-3.0** (hoặc Enterprise License của Ultralytics tại `https://www.ultralytics.com/license`). Tệp trọng số mô hình, ảnh kiểm thử và bộ dữ liệu **không** được phân phối trong Git repository này.
- **Thành phần bên thứ ba khác:** Chi tiết phiên bản, giấy phép và hướng dẫn tải lại mô hình hợp lệ xem tại [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md). Giấy phép `AGPL-3.0-only` của FallGuard AI không áp dụng cho tài sản bên thứ ba hay bất kỳ dự án độc lập nào khác.
- **Giới hạn pháp lý & nghiên cứu:** FallGuard AI là **nguyên mẫu nghiên cứu học thuật**, **không phải thiết bị y tế** hay hệ thống an toàn đã được chứng nhận. Việc triển khai thành dịch vụ mạng công khai trong các giai đoạn sau cần tuân thủ đầy đủ nghĩa vụ cung cấp mã nguồn tương ứng theo Điều 13 của AGPL-3.0.

---

## 10. Thông tin người thực hiện

- **Tác giả:** Huỳnh Tâm Trí
- **Học vấn:** Sinh viên năm 3 ngành Khoa học dữ liệu — Trường Đại học Công Thương TP.HCM (HUIT)
- **Định hướng:** AI Engineer / Computer Vision Engineer
- **GitHub:** [https://github.com/huynhtamtri2006-gif/ai-fall-detection-system](https://github.com/huynhtamtri2006-gif/ai-fall-detection-system)
