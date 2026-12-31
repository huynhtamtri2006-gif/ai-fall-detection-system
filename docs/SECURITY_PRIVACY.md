# CHÍNH SÁCH BẢO MẬT, QUYỀN RIÊNG TƯ VÀ GIỚI HẠN HỆ THỐNG — FALLGUARD AI

*(Cập nhật hoàn thiện tại Phase 0.1 — Bổ sung kiểm soát CAMERA_AUTOSTART, WebSocket Origin, Secret Redaction, quản lý dữ liệu sự kiện cục bộ và rà soát artifacts trước khi công khai)*

Vì FallGuard AI xử lý hình ảnh con người qua camera và có khả năng gửi cảnh báo qua mạng, bảo mật và quyền riêng tư được thiết kế theo nguyên tắc **Secure & Privacy by Default**.

---

## 1. Quyền riêng tư Camera và Xử lý hình ảnh cục bộ

1. **Không tự động bật webcam khi khởi động Backend (`CAMERA_AUTOSTART=false`):**
   - Khi chạy Backend hoặc ứng dụng ở chế độ mặc định, hệ thống **không** tự động mở webcam laptop.
   - Webcam chỉ được kích hoạt khi người dùng chủ động cấu hình/bật nguồn và cấp quyền truy cập camera rõ ràng. Trong phát triển và kiểm thử, luôn ưu tiên tệp video `.mp4` công khai/mẫu an toàn trước.
2. **Xử lý cục bộ mặc định (Local-First Processing):** Toàn bộ luồng suy luận `YOLOv8n-Pose`, `ByteTrack` và `Fall Detection Engine` chạy trực tiếp trên máy cục bộ; không gửi luồng video lên đám mây.
3. **Không tự động lưu video thô (`SAVE_RAW_VIDEO=false`):** Khung hình video chỉ xử lý trong bộ nhớ RAM và giải phóng ngay; không tự động ghi tệp video sinh hoạt xuống ổ cứng.
4. **Không tự động lưu hình ảnh người dùng vào sự kiện, log hay kết quả debug (`SAVE_EVENT_SNAPSHOT=false`):**
   - Mặc định chỉ lưu **metadata dạng văn bản/số** vào SQLite (`event_id`, `camera_session_id`, `track_instance_id`, `source_ts`, `lifecycle_state`, `ack_state`, `detector_type`).
   - **Tuyệt đối không tự động dump khung hình/ảnh người dùng vào thư mục log hoặc thư mục debug.** Nếu ở giai đoạn gỡ lỗi cục bộ cần xuất khung hình kiểm tra trên video công khai, phải kích hoạt cờ thủ công rõ ràng và lưu trong `results/debug/` (đã nằm trong `.gitignore`).

---

## 2. Quản lý Cấu hình và Bí mật (Secrets Management & Redaction)

### 2.1. Phân tách vai trò YAML và `.env`
- **`configs/*.yaml`:** Chỉ chứa cấu hình thuật toán, ngưỡng State Machine, tham số tracking và cấu hình benchmark (an toàn để quản lý phiên bản trên Git).
- **`.env` (gitignored):** Chứa cấu hình môi trường chạy, bí mật (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`) và các biến override được định nghĩa rõ.
- **Thứ tự ưu tiên khi trùng khóa:** `Tham số dòng lệnh / Biến môi trường cấp tiến trình` > `.env` > `configs/*.yaml` > `Giá trị mặc định an toàn trong mã nguồn`.
- **Đường dẫn runtime theo `PROJECT_ROOT`:** Mọi đường dẫn tương đối (`DATABASE_URL`, `YOLO_POSE_MODEL_PATH`, `YOLO_CONFIG_DIR`, `TORCH_HOME`) được giải quyết cố định theo thư mục gốc dự án để tránh ghi nhầm dữ liệu nhạy cảm ra ngoài workspace khi đổi thư mục làm việc (`CWD`).

### 2.2. Nguyên tắc bảo vệ Secrets và Redaction
1. **Không hardcode secrets:** Tuyệt đối không ghi token, mật khẩu, API key hay chuỗi RTSP có thông tin đăng nhập vào mã nguồn, YAML, Notebook hay tài liệu.
2. **Redact secrets trong log, URL và phản hồi lỗi API:**
   - Bộ ghi log và bộ xử lý ngoại lệ bắt buộc che giấu (redact) token/credentials trước khi ghi log hoặc trả thông báo lỗi (ví dụ che `bot<TOKEN>` trong URL gọi Telegram API thành `bot***REDACTED***` và che `user:pass@` trong URL RTSP).
   - Endpoint cấu hình trên Backend chỉ trả trạng thái boolean (`telegram_configured: true/false`), **không bao giờ** trả giá trị token thô về Frontend Dashboard.
3. **Lưu ý giới hạn của `.gitignore`:** `.gitignore` chỉ ngăn tệp chưa theo dõi (`untracked`), **không bảo vệ tệp đã bị commit trước đó**. Bắt buộc chạy bước quét secrets và kiểm tra `git diff --cached`, `git ls-files` trước mọi commit/push.

---

## 3. Bảo mật Backend, WebSocket và Cảnh báo Telegram

1. **Bind localhost mặc định (`127.0.0.1`) — KHÔNG coi CORS hay localhost là xác thực đầy đủ:**
   - Backend chạy mặc định tại `127.0.0.1:8000` và Frontend tại `127.0.0.1:5173`.
   - **Cảnh báo kiến trúc:** Cả `CORS` lẫn việc bind `localhost` đều **không phải là cơ chế xác thực (authentication) hay phân quyền đầy đủ** (các tiến trình/trình duyệt cục bộ khác hoặc truy cập chuyển tiếp mạng vẫn có thể gọi tới cổng local). Tuyệt đối không expose dịch vụ ra mạng LAN/Internet nếu chưa bổ sung HTTPS/TLS và cơ chế xác thực API token/session đầy đủ.
2. **Kiểm tra `Origin` cho WebSocket:** Khi triển khai WebSocket ở Phase 5, bắt buộc kiểm tra header `Origin` đối chiếu với danh sách cho phép `WS_ALLOWED_ORIGINS` (từ chối kết nối từ origin lạ để hạn chế rủi ro Cross-Site WebSocket Hijacking).
3. **Kiểm tra đầu vào bằng Pydantic:** Mọi payload REST API (cập nhật ngưỡng, xác nhận sự kiện) đều được xác thực kiểu dữ liệu và biên giá trị an toàn.
4. **An toàn cho Telegram Notification:**
   - Mặc định tắt hoàn toàn (`TELEGRAM_ENABLED=false`, `TELEGRAM_SEND_SNAPSHOT=false`); **không gửi bất kỳ thông báo thật nào** nếu chưa được người dùng cấu hình credentials và chủ động cấp quyền bật.
   - Chạy bất đồng bộ với `timeout` rõ ràng, cô lập hoàn toàn lỗi mạng khỏi AI Worker.

---

## 4. Quản lý dữ liệu sự kiện cục bộ và Rà soát trước khi đưa lên GitHub

1. **Kế hoạch lưu giữ và xóa dữ liệu sự kiện cục bộ (Data Retention & Deletion):**
   - Cơ sở dữ liệu runtime nằm tại `data/fallguard.db` (đã loại trừ cả `-wal`, `-shm`, `-journal` khỏi Git).
   - Thiết kế cấu hình thời hạn lưu giữ (`EVENT_RETENTION_DAYS`, mặc định 30 ngày) và cung cấp thao tác/lệnh xóa sự kiện cũ hoặc xóa sạch toàn bộ dữ liệu sự kiện cục bộ khi người dùng muốn dọn dẹp.
2. **Kiểm tra Jupyter Notebook và Screenshot trước khi đưa lên GitHub:**
   - Trước khi commit bất kỳ tệp `.ipynb` hoặc ảnh chụp màn hình demo nào (Phase 4–7), bắt buộc kiểm tra toàn bộ output cell và hình ảnh để chắc chắn **không lộ đường dẫn tuyệt đối cá nhân, tên người dùng máy tính, token, khuôn mặt/không gian riêng tư không được phép công bố, hay dữ liệu từ dataset hạn chế phân phối**.

---

## 5. Phân tích rủi ro vận hành và Giới hạn hệ thống

> **Tuyên bố bắt buộc:** FallGuard AI là **nguyên mẫu nghiên cứu học thuật**, **KHÔNG phải thiết bị y tế**, không đạt chứng nhận an toàn lâm sàng và **KHÔNG thay thế được sự giám sát, chăm sóc trực tiếp của con người**.

| Nhóm rủi ro / Hạn chế | Mô tả kỹ thuật | Biện pháp giảm thiểu trong thiết kế |
| :--- | :--- | :--- |
| **Báo động giả (False Positives)** | Ngồi nhanh, cúi nhặt đồ, nằm có chủ đích hoặc tập thể dục có thể kích hoạt nhầm. | State Machine kết hợp `dt` thực + thời lượng xác nhận; chống lặp theo Event Lifecycle (`event_id`); đánh giá & cải thiện có kiểm soát ở Phase 3–4. |
| **Bỏ sót té ngã (False Negatives)** | Té ngã chậm, ngã ngoài vùng quan sát hoặc che khuất hoàn toàn. | Không coi mất dấu là an toàn; giữ sự kiện `UNRESOLVED_TRACK_LOST` nếu mất dấu lúc sự kiện đang mở; báo cáo trung thực `FN` và `UNKNOWN rate`. |
| **Che khuất & Giới hạn Tracking** | Bàn ghế che khớp; `ByteTrack` có thể xảy ra `ID switch` hoặc `ID reuse`. | Dùng `Keypoint Confidence` -> `UNKNOWN`; quản lý `track_instance_id` theo phiên; không tự động gộp sự kiện hai người khi thiếu bằng chứng. |
| **Góc camera & Ánh sáng** | Camera quá cao/thấp hoặc thiếu sáng làm sai lệch hình học 2D và giảm chất lượng pose. | Chuẩn hóa theo kích thước cơ thể; báo cáo `pose_coverage_pct` và nêu rõ điều kiện khuyến nghị. |
| **Lỗi Database / Mất kết nối Camera** | Khóa tệp SQLite, đầy ổ đĩa hoặc webcam rớt tín hiệu. | Bắt ngoại lệ DB minh bạch (không báo lưu thành công giả); giới hạn retry camera; không tự mở camera khi khởi động. |
| **Lỗi dịch vụ thông báo (Telegram)** | Mất Internet, sai token hoặc giới hạn tốc độ API. | Xử lý bất đồng bộ, redact token trong log lỗi, cô lập lỗi khỏi AI Worker, giữ Dashboard làm kênh cảnh báo cục bộ. |
