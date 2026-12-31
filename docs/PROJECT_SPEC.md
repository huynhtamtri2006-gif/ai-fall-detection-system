# ĐẶC TẢ DỰ ÁN — FALLGUARD AI (PROJECT SPECIFICATION)

*(Cập nhật hoàn thiện tại Phase 0.1)*

## 1. Tổng quan dự án

- **Tên tiếng Việt:** Hệ thống phát hiện người té ngã bằng AI qua camera thời gian thực.
- **Tên tiếng Anh:** AI-Powered Real-Time Fall Detection System.
- **Tên sản phẩm:** FallGuard AI.
- **Bản chất dự án:** Dự án cá nhân kết hợp nghiên cứu thực nghiệm AI/Computer Vision và kỹ thuật phần mềm (AI Engineering) nhằm xây dựng nguyên mẫu có chất lượng portfolio.
- **Tuyên bố phạm vi an toàn:** Đây là **nguyên mẫu nghiên cứu**, không phải thiết bị y tế hay sản phẩm an toàn đạt chuẩn chứng nhận và không thay thế sự giám sát trực tiếp của con người.

---

## 2. Phân tích bài toán

### 2.1. Bối cảnh thực tế
Té ngã bất ngờ là nguyên nhân hàng đầu gây chấn thương nghiêm trọng ở người cao tuổi, bệnh nhân phục hồi chức năng hoặc người sống một mình. Việc phát hiện sớm sự cố giúp rút ngắn thời gian tiếp cận hỗ trợ.

### 2.2. Thách thức kỹ thuật cốt lõi
1. **Phân biệt té ngã với hoạt động sinh hoạt thường ngày (ADL):** Các hành động như ngồi xuống ghế, cúi gập người nhặt đồ, nằm xuống giường/ghế sofa có chủ đích, hoặc tập thể dục (chống đẩy, yoga) có hình dạng cơ thể tương đồng với tư thế sau khi té ngã. Do đó, **không thể kết luận té ngã chỉ dựa trên một khung hình đơn lẻ hoặc chỉ dựa trên tư thế nằm**, và **người mới xuất hiện trong tư thế nằm không được mặc định là `NORMAL`**.
2. **Biến thiên không gian và thời gian theo timeline nguồn:** Một cú té ngã là chuỗi chuyển động đột ngột theo thời gian thực (`dt` thực tế từ timeline video hoặc timestamp webcam — không dùng tốc độ vòng lặp xử lý CPU thay thế).
3. **Che khuất (Occlusion), mất dấu và giới hạn Tracking:** Khi ngã sau bàn ghế hoặc ra sát mép khung hình, mô hình ước lượng tư thế có thể thiếu một phần khớp hoặc mất `Track ID` tạm thời. Hệ thống phải xử lý dữ liệu khuyết (`UNKNOWN`), nhận thức rõ `ByteTrack` không đảm bảo 100% không đổi ID khi che khuất, và **mất `Track ID` không đồng nghĩa sự kiện té ngã đã kết thúc**.
4. **Đa đối tượng trong cùng khung hình:** Cần quản lý `Temporal Buffer` và `State Machine` độc lập theo từng `camera_session_id + track_instance_id`. `Track ID` chỉ là mã theo dõi tạm thời trong phiên video, **không phải danh tính con người hay nhận diện sinh trắc học**. Không tự động gộp sự kiện của hai người khi chưa đủ bằng chứng.
5. **Ràng buộc phần cứng phổ thông (CPU-first):** Chạy một lần suy luận duy nhất trên mỗi khung hình (`model.track(persist=True)`), dùng chung 1 AI Worker cho mỗi nguồn video, giới hạn bộ nhớ đệm và đo benchmark thực tế trước khi đưa ra bất kỳ kết luận hiệu năng nào.

---

## 3. Mục tiêu dự án

| Nhóm mục tiêu | Mô tả cụ thể |
| :--- | :--- |
| **Mục tiêu AI/CV (70%)** | Xây dựng pipeline single-pass `YOLOv8n-Pose + ByteTrack -> Feature Extraction (dt thực) -> Temporal Buffer -> Fall Detection Engine (State Machine + Event Lifecycle)`; thực hiện Baseline (Level 1), Machine Learning (Level 2) và nghiên cứu nâng cao Deep Learning (Level 3 có điều kiện); đánh giá trung thực có bảo vệ tập Test. |
| **Mục tiêu Hệ thống (30%)** | Tích hợp AI Worker độc lập, Backend FastAPI (Video Stream + REST API + WebSocket), SQLite, Telegram Bot và Web Dashboard (React + TypeScript + Vite) theo kiến trúc mô-đun sạch, an toàn và dễ kiểm thử. |
| **Mục tiêu Học tập & Portfolio** | Nắm vững quy trình AI Engineering thực chiến: chống data leakage, tách biệt đánh giá Validation/Test, kiểm thử tự động, quản trị bản quyền mã nguồn mở và trình bày portfolio GitHub chuyên nghiệp. |

---

## 4. Phân tách phạm vi: MVP và Chức năng nâng cao

Nguyên tắc triển khai: **Hoàn thiện và xác minh MVP theo từng phase; không triển khai dàn trải tất cả chức năng cùng lúc.**

### 4.1. Phạm vi MVP (Minimum Viable Product)
1. Đọc đầu vào ưu tiên từ **tệp video MP4** và hỗ trợ **webcam laptop** (tắt tự động mở mặc định, chỉ mở khi người dùng cho phép).
2. Phát hiện người, ước lượng 17 điểm khớp COCO và theo dõi bằng `ByteTrack` trong **một lần suy luận duy nhất mỗi khung hình** (`model.track(persist=True)`), chế độ CPU-first.
3. Hiển thị trực quan bounding box, khung xương (skeleton), `Track ID` tạm thời và trạng thái trên khung hình.
4. Trích xuất đặc trưng tư thế & chuyển động chuẩn hóa theo `dt` thực tế trên `TemporalBuffer` có giới hạn và tự dọn dẹp track hết hạn.
5. Vận hành **Rule-based Baseline + State Machine 5 trạng thái** (`NORMAL`, `SUSPECTED`, `FALL`, `RECOVERY` — chỉ phục hồi tư thế quan sát được, `UNKNOWN`) tách bạch với **Event Lifecycle (`event_id`)** và **trạng thái tiếp nhận cảnh báo nghiệp vụ**.
6. Chống cảnh báo lặp chủ yếu bằng **Event Lifecycle + `event_id`** (một sự kiện kéo dài không phát cảnh báo mới chỉ vì hết cooldown; cooldown chỉ là cơ chế hỗ trợ).
7. Xây dựng pipeline dữ liệu chống rò rỉ (Group Split trước khi tạo cửa sổ) và đánh giá định lượng baseline trên UR Fall Detection Dataset.
8. Backend FastAPI tách AI Worker khỏi event loop, cung cấp Video Stream + REST API + WebSocket (trạng thái/metadata), lưu metadata sự kiện vào SQLite (báo lỗi trung thực khi DB lỗi) và gửi cảnh báo văn bản qua Telegram Bot API (tắt mặc định, cô lập lỗi mạng).

### 4.2. Chức năng nâng cao (Sau khi MVP ổn định)
1. Huấn luyện, tinh chỉnh và so sánh mô hình Machine Learning (`Random Forest`, `SVM`) trên Validation bằng Group Cross-Validation (Phase 4 — nếu bị chặn bởi dữ liệu/phần cứng có thể đề xuất khóa baseline và tiếp tục Phase 5 sau khi người dùng phê duyệt).
2. Nghiên cứu thử nghiệm Deep Learning chuỗi thời gian (`LSTM`/`GRU`) nếu dữ liệu và phần cứng đáp ứng (không bắt buộc).
3. Xây dựng Web Dashboard đầy đủ (React + TypeScript + Vite): Video Stream trực tiếp, lịch sử sự kiện và tiếp nhận cảnh báo, thống kê hiệu năng AI, trang cấu hình.
4. Mở rộng hỗ trợ luồng camera IP/RTSP khi có nhu cầu kiểm thử.
5. Thiết lập GitHub Actions CI và tài liệu hóa Docker ở giai đoạn mở rộng.

---

## 5. Yêu cầu chức năng (Functional Requirements)

| Mã | Yêu cầu chức năng | Nhóm | Giai đoạn |
| :--- | :--- | :--- | :--- |
| FR-01 | Đọc luồng khung hình từ video `.mp4` (theo timeline gốc) và webcam laptop (chỉ khi người dùng cho phép, `CAMERA_AUTOSTART=false`), có `camera_session_id` riêng và xử lý lỗi mất kết nối | MVP | Phase 1.3 & 1.5 |
| FR-02 | Chạy single-pass `YOLOv8n-Pose` + `ByteTrack` (`model.track(persist=True)`) trích xuất 17 keypoints COCO và `Track ID` tạm thời, reset tracker khi đổi nguồn/phiên và xử lý an toàn trường hợp chưa có `Track ID` | MVP | Phase 1.4 |
| FR-03 | Vẽ bounding box, skeleton, `Track ID`, trạng thái và chỉ số hiệu năng đo thực tế lên khung hình | MVP | Phase 1–2 |
| FR-04 | Tính bộ đặc trưng động học theo `dt` thực tế (Body Angle, Aspect Ratio, Hip Position, Vertical Velocity, Keypoint Confidence, Posture Duration) trên `TemporalBuffer` giới hạn có dọn track hết hạn | MVP | Phase 2 |
| FR-05 | Vận hành State Machine 5 trạng thái (`NORMAL`, `SUSPECTED`, `FALL`, `RECOVERY`, `UNKNOWN`) tách bạch với Event Lifecycle (`OPEN`, `UNRESOLVED_TRACK_LOST`, `POSTURE_RECOVERED`) và trạng thái tiếp nhận cảnh báo | MVP | Phase 2 |
| FR-06 | Chống cảnh báo lặp bằng Event Lifecycle + `event_id` (cooldown chỉ hỗ trợ), xử lý ID switch / ID reuse và không tự động gộp sự kiện hai người khi thiếu bằng chứng | MVP | Phase 2 |
| FR-07 | Chuẩn hóa dataset theo thứ tự Group Split trước khi tạo sliding window nhân quả, đánh giá Baseline ở mức Frame/Clip/Event (trọng tâm Event-level) trên Train/Validation | MVP | Phase 3 |
| FR-08 | Huấn luyện & so sánh ML (`Random Forest`, `SVM`) và nghiên cứu DL (`LSTM`/`GRU` nếu phù hợp) trên Train/Validation; chỉ chạy tập Test sau khi khóa toàn bộ quyết định mô hình/ngưỡng | Nâng cao | Phase 4 |
| FR-09 | Tách AI Worker độc lập (1 pipeline/nguồn video) khỏi FastAPI event loop; xuất Annotated Frames qua Video Stream (Bounded Buffer) và đẩy trạng thái/metrics/metadata qua WebSocket | MVP | Phase 5 |
| FR-10 | Lưu metadata sự kiện & trạng thái tiếp nhận vào SQLite (ghi nhận lỗi DB trung thực, không báo thành công giả) và cung cấp REST API | MVP | Phase 5 |
| FR-11 | Gửi cảnh báo văn bản metadata bất đồng bộ qua Telegram Bot API khi được cấu hình & cấp quyền, cô lập hoàn toàn lỗi mạng khỏi AI Worker | MVP | Phase 5 |
| FR-12 | Xây dựng Web Dashboard tiếng Việt gồm Live Monitoring (Video Stream + trạng thái), Event History (xác nhận tiếp nhận), Analytics và Settings | Nâng cao | Phase 6 |
| FR-13 | Hỗ trợ cấu hình đầu vào RTSP/IP camera thông qua tệp cấu hình | Mở rộng | Phase 5–6 |

---

## 6. Yêu cầu phi chức năng (Non-Functional Requirements)

1. **Hiệu năng (Performance — CPU-first):**
   - Pipeline AI phải chạy ổn định trên CPU Intel Core i7-1355U (16 GB RAM) không yêu cầu GPU bắt buộc.
   - Mọi con số FPS mục tiêu (ví dụ hướng tới 8–15 FPS trên CPU tùy độ phân giải) **chỉ là mục tiêu thử nghiệm** — phải đo benchmark thực tế kèm đầy đủ cấu hình (phần cứng, phiên bản model, `imgsz`, nguồn video, tham số tracking) ở Phase 1.6 trước khi kết luận hiệu năng. Không công bố FPS chưa đo thực tế.
2. **Độ tin cậy, Quản lý bộ nhớ và Chống lỗi (Reliability):**
   - Một AI Worker dùng chung cho mọi client Dashboard; dùng Bounded Buffer để client chậm không làm tăng RAM không kiểm soát.
   - Lỗi Telegram không làm gián đoạn AI inference; lỗi SQLite phải được ghi log và báo lỗi minh bạch.
3. **Khả năng bảo trì và kiểm thử (Maintainability & Testability):**
   - Phân tách cấu hình YAML (thuật toán/ngưỡng) và `.env` (môi trường/secrets/override) theo thứ tự ưu tiên rõ ràng; đường dẫn runtime giải quyết theo `PROJECT_ROOT`.
   - Đầy đủ unit tests, integration tests và regression tests.
4. **Tính tái lập (Reproducibility):**
   - Ghim phiên bản thư viện rõ ràng trong `.venv` (Python 3.12.10), tắt cơ chế tự động cài đặt phụ thuộc lúc chạy của thư viện (`YOLO_AUTOINSTALL=False`), cố định `random_seed`.
5. **Bảo mật và quyền riêng tư (Security & Privacy):**
   - `CAMERA_AUTOSTART=false`, xử lý cục bộ, không tự động lưu video/ảnh thô hoặc ảnh vào log debug, redact secrets trong log/URL/lỗi API, kiểm tra WebSocket `Origin`, không coi CORS hay localhost là cơ chế xác thực đầy đủ.
6. **Tính minh bạch khoa học:**
   - Không gọi heuristic score là xác suất; không gọi `RECOVERY` là phục hồi sức khỏe; không nhầm Pose `mAP` với Fall Detection `F1`; báo cáo trung thực coverage và tỷ lệ `UNKNOWN`.

---

## 7. Các tình huống biên (Edge Cases) và Hạn chế của hệ thống

### 7.1. Các tình huống dễ gây nhầm lẫn cần phân tích và kiểm thử
- **Người mới xuất hiện đang nằm sẵn trong khung hình:** Phải khởi tạo `UNKNOWN`, không mặc định là `NORMAL` cũng không vội kết luận `FALL` khi chưa đủ dữ liệu chuyển động.
- **Ngồi xuống ghế / ngồi xổm:** Hạ thấp độ cao hông nhưng thân trên gần thẳng đứng (`Body Angle` nhỏ), không nằm ngang kéo dài.
- **Cúi người nhặt đồ:** Góc thân tăng nhanh nhưng thời lượng ngắn, đứng dậy ngay trước ngưỡng xác nhận `FALL`.
- **Nằm xuống giường/sàn có chủ đích:** Tư thế nằm ngang nhưng vận tốc hạ thấp có kiểm soát (chậm hơn té ngã đột ngột).
- **Tập thể dục (chống đẩy, gập bụng, yoga):** Cần kiểm thử riêng và ghi nhận trung thực trong phân tích lỗi.
- **Che khuất một phần cơ thể & Mất dấu đối tượng:** Nếu đang ở trạng thái bình thường thì chuyển `UNKNOWN`; nếu đang có sự kiện `FALL` mở (`OPEN`), giữ sự kiện ở trạng thái `UNRESOLVED_TRACK_LOST` (không đóng sự kiện).
- **ID switch / ID reuse & Nhiều người cùng xuất hiện:** Tách trạng thái theo `camera_session_id + track_instance_id`, không gộp sự kiện hai người khi thiếu bằng chứng.
- **Sự kiện té ngã kéo dài vượt quá thời gian cooldown:** Không tạo cảnh báo mới trùng lặp cho cùng `event_id` đang `OPEN`.
- **Ánh sáng yếu hoặc góc camera bất lợi:** Ghi nhận tỷ lệ khung `UNKNOWN` và giới hạn độ chính xác.

### 7.2. Hạn chế tổng quát
- Không phát hiện được té ngã xảy ra ngoài vùng quan sát của camera hoặc bị che khuất hoàn toàn.
- Dữ liệu công khai có kích thước nhỏ (như UR Fall) và chủ yếu do tình nguyện viên trẻ diễn tập; không được ngoại suy kết quả nghiên cứu thành độ tin cậy lâm sàng thực tế.
- Thông báo Telegram phụ thuộc kết nối Internet và dịch vụ bên thứ ba.
