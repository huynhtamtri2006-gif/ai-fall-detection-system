# KIẾN TRÚC HỆ THỐNG VÀ SƠ ĐỒ LUỒNG — FALLGUARD AI

Tài liệu này mô tả kiến trúc phần mềm, quy trình xử lý AI/Computer Vision, thiết kế State Machine & Event Lifecycle, luồng Video Stream / WebSocket, quy tắc cấu hình và 8 sơ đồ luồng Mermaid chính thức của dự án **FallGuard AI** (cập nhật đồng bộ triển khai và hiệu chỉnh Video Pipeline MP4 tại **Phase 1.3, 1.3A, 1.3A.1 và 1.3B.1**).

---

## 1. Nguyên tắc thiết kế kiến trúc

1. **Modular Architecture & Separation of Concerns:** Tách rời rõ 16 thành phần chức năng (từ thu nhận video, AI inference, State Machine, quản lý sự kiện đến lưu trữ, cảnh báo và giao diện), giúp kiểm thử độc lập từng tầng.
2. **Configuration-driven Development & Thứ tự ưu tiên cấu hình:**
   - **Tệp YAML (`configs/*.yaml`):** Lưu cấu hình thuật toán, siêu tham số, ngưỡng State Machine, thông số tracking và benchmark.
   - **Tệp `.env`:** Lưu cấu hình môi trường chạy, bí mật (`secrets`) và các biến ghi đè (override) được định nghĩa tường minh.
   - **Thứ tự ưu tiên khi trùng khóa cấu hình:** `Tham số dòng lệnh / Biến môi trường cấp tiến trình` > `.env` > `configs/*.yaml` > `Giá trị mặc định an toàn trong mã nguồn`.
   - **Giải quyết đường dẫn theo Project Root:** Mọi đường dẫn runtime (database, model, cache, config) phải được giải quyết theo thư mục gốc dự án (`PROJECT_ROOT`), tuyệt đối không phụ thuộc tùy tiện vào thư mục làm việc hiện hành (`CWD`).
3. **CPU-first & Không over-engineering:** Thiết kế kiến trúc đơn khối mô-đun (Modular Monolith) gọn nhẹ, chạy ổn định trên laptop phổ thông; không sử dụng microservices hay Kubernetes khi chưa có lý do kỹ thuật rõ ràng.
4. **Reproducibility & Testability:** Bộ trích xuất đặc trưng, bộ đệm thời gian và State Machine được thiết kế thuần túy (deterministic) theo timestamp nguồn để dễ viết unit test và tái lập thực nghiệm.
5. **Secure & Privacy by Default:** Xử lý cục bộ mặc định, tắt tự động mở camera (`CAMERA_AUTOSTART=false`), tắt lưu video/ảnh thô, tắt gửi ảnh Telegram và bind máy chủ tại `127.0.0.1`.

---

## 2. Thiết kế kiến trúc AI & Computer Vision

### 2.1. So sánh YOLO Object Detection và YOLO Pose Estimation

| Tiêu chí | YOLO Detection (chỉ Bounding Box) | YOLO Pose (`YOLOv8n-Pose` — 17 COCO Keypoints) |
| :--- | :--- | :--- |
| **Thông tin thu được** | Chỉ có khung hình chữ nhật `[x1, y1, x2, y2]` | Khung bao + tọa độ `(x, y)` và độ tin cậy của 17 khớp cơ thể (đầu, vai, khuỷu, cổ tay, hông, gối, cổ chân) |
| **Phân biệt tư thế dễ nhầm lẫn** | Kém: người cúi xuống hoặc ngồi xổm có aspect ratio gần vuông/ngang giống người ngã | Tốt hơn rõ rệt: tính được góc trục thân người (vai–hông), độ cao hông và đầu, vận tốc rơi theo khớp |
| **Độ nhạy với che khuất** | Hộp bao co rút bất thường làm sai lệch tỷ lệ | Có độ tin cậy từng khớp (`keypoint_conf`), giúp phát hiện vùng bị che khuất và xử lý trạng thái `UNKNOWN` |
| **Tài nguyên tính toán** | Nhẹ nhất | Bản Nano (`yolov8n-pose`, 3.3M tham số, 9.2B FLOPs) phù hợp chiến lược CPU-first |

**Kết luận:** Chọn **`YOLOv8n-Pose`** làm nền tảng chính. Lưu ý: Chỉ số `mAP_pose` trên COCO của `YOLOv8n-Pose` chỉ đánh giá chất lượng ước lượng điểm khớp, **không phải** độ chính xác hay F1-score của bài toán phát hiện té ngã.

### 2.2. Tối ưu YOLO Pose và Tracking (`ByteTrack`) — Một lần suy luận trên mỗi khung hình

1. **Nguyên tắc Single-Pass Inference:** Chỉ chạy **một lần suy luận mô hình duy nhất** trên mỗi khung hình. Tuyệt đối **không** gọi `model.predict()` rồi tiếp tục gọi `model.track()` trên cùng một frame gây nhân đôi chi phí CPU.
2. **Sử dụng API `model.track()` tích hợp `ByteTrack`:**
   - Nghiên cứu và cố định cách gọi `model.track(frame, persist=True, tracker="bytetrack.yaml", ...)` tương ứng với phiên bản `ultralytics` được ghim ở Phase 1.
   - Duy trì trạng thái tracker (`persist=True`) xuyên suốt các frame liên tiếp của **cùng một nguồn video / phiên camera**.
   - **Bắt buộc reset tracker và toàn bộ `TemporalBuffer`** khi chuyển đổi nguồn video, mở lại video mới hoặc bắt đầu một phiên camera mới (mỗi phiên camera có `camera_session_id` riêng biệt).
3. **Xử lý trường hợp thiếu `Track ID`:** Nếu khung hình có detection người nhưng bộ tracking chưa gán `Track ID` (ví dụ `boxes.id is None` ở khung khởi tạo hoặc ngưỡng track chưa thỏa), xử lý an toàn mà không crash; không cập nhật nhầm vào buffer của người khác.
4. **Giới hạn thực tế của `ByteTrack` và ý nghĩa của `Track ID`:**
   - **Không khẳng định `ByteTrack` luôn duy trì chính xác ID khi bị che khuất nặng** — hiện tượng `ID switch` (đổi mã theo dõi) hoặc `ID reuse` (tái sử dụng mã) vẫn có thể xảy ra trong thực tế.
   - **`ByteTrack` không bảo đảm loại bỏ mọi False Positive** — nếu mô hình Pose nhận diện nhầm một cấu trúc nền (như thân cây) qua nhiều khung hình liên tiếp, tracker vẫn có thể cấp Track ID cho đối tượng giả đó; cần phân tách rõ trách nhiệm giữa chất lượng phát hiện, theo dõi chuỗi thời gian và xác minh nghiệp vụ.
   - **`Track ID` chỉ là mã theo dõi tạm thời trong phiên xử lý video**, hoàn toàn **không phải danh tính con người hay nhận diện sinh trắc học**.

### 2.3. Chuẩn hóa Timestamp và Phân tích chuỗi thời gian (Temporal Analysis)

Hệ thống bắt buộc tách bạch **4 loại mốc thời gian khác nhau**:

| Loại thời gian | Ý nghĩa | Nguồn lấy dữ liệu | Mục đích sử dụng |
| :--- | :--- | :--- | :--- |
| **1. Video Timeline Timestamp (`source_pts_sec`)** | Mốc thời gian trên dòng thời gian gốc của tệp video `.mp4` hoặc chuỗi ảnh dataset | Metadata khung hình (`CAP_PROP_POS_MSEC` / `frame_idx / source_fps` hoặc tệp sync dataset) | Tính `dt` cho vận tốc, thời lượng tư thế và Event Detection Latency khi chạy video/offline. **Tuyệt đối không dùng tốc độ vòng lặp CPU thay cho thời gian video.** |
| **2. Webcam Capture Timestamp (`capture_monotonic_sec`, `capture_utc_ts`)** | Thời điểm thực tế khung hình được thu từ webcam | `time.monotonic()` (đơn điệu, chống nhảy giờ hệ thống) cho `dt`; `UTC` cho ghi log/DB | Tính `dt` thực tế và thời lượng tư thế khi chạy webcam trực tiếp. |
| **3. Inference Processing Time (`inference_ms`)** | Thời lượng CPU/AI xử lý xong 1 khung hình | Hiệu `time.perf_counter()` trước và sau suy luận | Đo hiệu năng hệ thống (Inference Latency, FPS). |
| **4. Notification Dispatch Timing (`alert_created_monotonic`, `alert_sent_monotonic`, `alert_sent_utc_ts`)** | Thời điểm tạo sự kiện và hoàn tất phát thông báo trên từng kênh cảnh báo | `time.monotonic()` / `time.perf_counter()` để đo độ trễ; `UTC` để lưu log/DB | Đo riêng **Notification Latency** cho từng kênh (WebSocket vs Telegram). **Không lấy timestamp video MP4 trừ trực tiếp cho timestamp hệ thống.** |

- **Tính vận tốc theo `dt` thực tế:** Mọi đặc trưng vận tốc dọc (`Vertical Velocity`) và tốc độ biến thiên góc thân đều tính theo `dt > 0` từ timeline nguồn (có ngưỡng chặn khi `dt` bất thường hoặc mất khung hình kéo dài).
- **Quản lý `TemporalBuffer` có giới hạn:** Mỗi track chỉ giữ cửa sổ lịch sử giới hạn theo thời lượng/số khung hình cấu hình trong YAML; tự động dọn dẹp các track hết hạn (`track_ttl_sec`) để tránh rò rỉ bộ nhớ RAM.

### 2.3.1. Kiến trúc triển khai thực tế của Video Pipeline MP4 (Phase 1.3 – 1.3B.1)

Ở Phase 1.3 cùng các đợt hiệu chỉnh Phase 1.3A, 1.3A.1 và 1.3B.1, đường ống xử lý video MP4 cục bộ (chưa tích hợp Tracking và Fall Detection) được triển khai theo 4 mô-đun tách biệt rõ trách nhiệm, phân tách minh bạch 3 khái niệm: **(1) dự đoán thô của mô hình**, **(2) chất lượng kỹ thuật của dữ liệu Pose (`Pose du du lieu` / `sufficient`)**, và **(3) đối tượng có thực sự là người hay không (cần ground truth hoặc xác minh thực tế)**:

1. **`backend/core/pose_utils.py`:** Tách tối thiểu các tiện ích dùng chung cho cả `scripts/smoke_test_pose.py` lẫn `VideoPosePipeline`:
   - **Bảo mật đường dẫn, cấu hình Boolean & môi trường trước `.resolve()`:** Kiểm soát `YOLO_AUTOINSTALL=False`; xác thực chuỗi thư mục không chứa symlink hay Windows junction **trước** khi gọi `.resolve()` cho cả đầu ra (`results/`, `results/tmp/`), các thư mục cache con (`.cache/`, `.cache/ultralytics/`, `.cache/torch/` — không bao giờ fallback sang cache không an toàn), lẫn đường dẫn trọng số mô hình (giữ đường dẫn chưa resolve qua `join_project_path()` để `validate_approved_model_path()` kiểm tra cả đường dẫn gốc lẫn chuẩn hóa cuối cùng phải nằm **trực tiếp** tại `models/yolov8n-pose.pt`, chặn `models/other/yolov8n-pose.pt`, symlink và bí danh); xác thực kiểu Boolean nghiêm ngặt (`_require_strict_bool`) cho `runtime.save_outputs`, `visualization.show_bbox`, `visualization.show_skeleton` (từ chối chuỗi `"false"`, số, `null`); mặc định cấm ghi đè bất kỳ tệp nào đã tồn tại (`FileExistsError` + `os.path.samefile`).
   - **Cấu hình mặc định tạm thời & Kiểm soát chất lượng Pose (`PoseQualityConfig` & `inspect_pose_result`):** Chốt cấu hình mặc định tạm thời `imgsz=768`, `confidence=0.40`, `keypoint_confidence_threshold=0.40` cho pipeline MP4 (giữ `--imgsz 640` làm phương án nhẹ đối chiếu khi triển khai webcam). Kiểm tra `NaN`, `Inf`, `bool`, kiểu dữ liệu và giới hạn tham số cấu hình ngay khi khởi tạo. Khi thiếu `keypoints.conf` (`None`), luôn phân loại `low_quality` (tuyệt đối không gán `sufficient`) nhưng vẫn giữ nguyên raw detection. Đồng nhất điều kiện tọa độ điểm khớp hợp lệ trong biên ảnh `[0, width) x [0, height)` giữa bước kiểm định và bước vẽ (kèm `_round_point_clamped()` chống làm tròn vượt biên pixel). Giữ nguyên an toàn cho người nằm ngang, bất động, ngồi hoặc bị che khuất một phần.
   - **Hiển thị overlay rõ nghĩa (`render_annotated_image`):** Nhãn `Phat hien #N (conf)` có nền tương phản, giữ gọn trong khung hình, dịch vị trí giảm chồng chéo, độ dày nét thích ứng; gắn chú thích `[Can xac minh]` hoặc `[Chua co conf khop | Can xac minh]` khi thiếu dữ liệu khớp và vẽ vòng tròn rỗng khi không có confidence khớp.
2. **`backend/core/video_source.py` (`MP4VideoSource`):** Đọc tuần tự từng khung hình tệp `.mp4` cục bộ bằng `cv2.VideoCapture` (không nạp toàn bộ video vào RAM, từ chối camera index/URL/RTSP, không tự động mở webcam khi lỗi). Xác định timestamp theo thứ tự ưu tiên: `CAP_PROP_POS_MSEC` khả dụng -> ước tính `frame_index / fps` (chỉ khi FPS metadata hợp lệ và đánh dấu `timestamp_is_estimated=True`) -> `None` (`unavailable`), và luôn gọi `cap.release()` qua context manager/`finally`.
3. **`backend/core/video_pipeline.py` (`VideoPosePipeline`):** Nạp mô hình đúng 1 lần mỗi phiên, chạy suy luận 1 lần/frame trên CPU, tổng hợp thống kê trực tuyến với bộ nhớ $O(1)$ theo độ dài video tách bạch lượt phát hiện thô / `Pose du du lieu` (`sufficient`) / thiếu khớp (`low_quality`) / hình học lỗi (`invalid_geometry`), vẽ HUD minh bạch `Frame: X | t=... | Phat hien tho: N | Pose du du lieu: M | Chua co Track ID` (không gán nhãn `NORMAL`/`FALL`, không gọi là `dat chuan` gây hiểu nhầm thành người thật), hỗ trợ chế độ chẩn đoán `diagnostic_raw`, tùy chọn `--preview` và ghi `cv2.VideoWriter` an toàn trong `results/tmp/`, luôn giải phóng toàn bộ tài nguyên khi kết thúc, nhấn `Q`, `Ctrl+C` hoặc ngoại lệ.
4. **`scripts/demo_video.py` & `scripts/smoke_test_pose.py`:** Hai giao diện dòng lệnh dùng chung `pose_utils.py` và cùng `config.pose_quality`; `demo_video.py` hỗ trợ `--video`, `--config`, `--max-frames`, `--preview`, `--save-output`, `--confidence`, `--keypoint-confidence`, `--imgsz`, `--diagnostic-raw`; `smoke_test_pose.py` bổ sung `--keypoint-confidence` và bắt `FileExistsError` nhất quán, mặc định không mở preview và không lưu tệp đầu ra.

### 2.4. State Machine 5 trạng thái và Vòng đời sự kiện (Event Lifecycle)

Hệ thống tách bạch rõ **3 tầng trạng thái độc lập** để tránh xung đột logic giữa AI và nghiệp vụ vận hành:

1. **Tầng 1 — Trạng thái AI phát hiện tư thế (`AI Pose State`, theo từng `camera_session_id + track_instance_id`):**
   - `NORMAL`: Hoạt động sinh hoạt bình thường có đủ dữ liệu chuyển động xác thực.
   - `SUSPECTED`: Có dấu hiệu chuyển động/tư thế bất thường nghi ngờ té ngã, đang chờ xác nhận theo thời lượng.
   - `FALL`: Xác nhận sự kiện té ngã dựa trên chuỗi chuyển động và thời lượng nằm bất động/bất thường.
   - `RECOVERY`: **Phục hồi tư thế quan sát được** (đối tượng đã tự đứng dậy/ngồi ổn định lại theo khung xương quan sát được — **tuyệt đối không gọi là "phục hồi sức khỏe"**).
   - `UNKNOWN`: Không đủ dữ liệu keypoint, bị che khuất, mất dấu hoặc đối tượng mới xuất hiện chưa đủ lịch sử chuyển động để kết luận.
2. **Tầng 2 — Trạng thái vòng đời sự kiện (`Event Lifecycle State`, gắn với `event_id`):**
   - `OPEN`: Sự kiện té ngã đang diễn ra (đã xác nhận `FALL`, chưa có bằng chứng kết thúc).
   - `UNRESOLVED_TRACK_LOST`: Sự kiện đang mở nhưng bị mất `Track ID` (đối tượng bị che khuất/rời khung hình) — **không được đóng sự kiện như thể sự cố đã kết thúc**.
   - `POSTURE_RECOVERED`: Ghi nhận đối tượng đã phục hồi tư thế quan sát được (`RECOVERY -> NORMAL`), kết thúc giai đoạn té ngã hiện tại của `event_id`.
   - `CLOSED_SESSION_END`: Đóng bản ghi kỹ thuật khi phiên camera kết thúc (vẫn giữ dấu hiệu chưa xác nhận kết thúc nếu trước đó ở `UNRESOLVED_TRACK_LOST`).
3. **Tầng 3 — Trạng thái nghiệp vụ tiếp nhận cảnh báo (`Alert Acknowledgement State`, lưu trong SQLite):**
   - `UNACKNOWLEDGED` (Chưa xác nhận) -> `ACKNOWLEDGED` (Người giám sát đã xem/xác nhận) -> `RESOLVED` (Đã xử lý) hoặc `FALSE_ALARM` (Đánh dấu báo động giả).

#### Các quy tắc an toàn bắt buộc của State Machine & Event Manager:
- **Khởi tạo an toàn:** Người mới xuất hiện trong khung hình ở **tư thế nằm sẵn** tuyệt đối **không** mặc định là `NORMAL`; khởi tạo ở `UNKNOWN` cho đến khi có đủ dữ liệu chuyển động và bối cảnh theo quy định.
- **Mất `Track ID` không đóng sự kiện:** Nếu đang có sự kiện `OPEN` và mất dấu đối tượng, chuyển trạng thái AI của track sang `UNKNOWN` và cập nhật vòng đời sự kiện sang `UNRESOLVED_TRACK_LOST` (tiếp tục ghi nhận sự kiện chưa xác nhận kết thúc).
- **Xử lý ID switch, ID reuse và track hết hạn:** Kết hợp `camera_session_id` + `internal_track_instance_id` (tăng đơn điệu khi một `Track ID` bị mất quá `track_ttl_sec` rồi xuất hiện lại) để tránh trộn dữ liệu của hai lượt xuất hiện khác nhau.
- **Không tự động gộp sự kiện của hai người:** Khi có nhiều `Track ID` hoặc nghi ngờ `ID switch`, **không tự động gộp** sự kiện giữa hai track khi chưa có bằng chứng hình học/thời gian chặt chẽ; lưu riêng và ghi chú rõ trong metadata.
- **Chống cảnh báo lặp bằng Event Lifecycle & `event_id`:**
  - Mỗi sự kiện té ngã (`event_id`) chỉ phát cảnh báo khởi tạo **một lần duy nhất** khi chuyển vào trạng thái `OPEN`.
  - **Một sự kiện té ngã kéo dài tuyệt đối không được tạo cảnh báo mới chỉ vì đã hết thời gian cooldown.**
  - `Cooldown` chỉ đóng vai trò cơ chế hỗ trợ chống dao động trạng thái ngắn (anti-flapping) giữa hai sự kiện liên tiếp sau khi sự kiện trước đã thực sự kết thúc (`POSTURE_RECOVERED`).

### 2.5. Lộ trình 3 cấp độ phương pháp phát hiện té ngã
1. **Level 1 — Rule-based Baseline + State Machine (Bắt buộc — MVP):** Sử dụng các đặc trưng động học chuẩn hóa theo `dt` thực tế (`Body Angle`, `Bounding Box Aspect Ratio`, `Hip Position`, `Vertical Velocity`, `Keypoint Confidence`, `Temporal Movement`, `Posture Duration`). Không gọi heuristic score là "xác suất té ngã".
2. **Level 2 — Machine Learning cổ điển (`Random Forest`, `SVM`):** Huấn luyện trên vector đặc trưng cửa sổ trượt nhân quả (causal sliding window) từ tập dữ liệu chuẩn.
3. **Level 3 — Deep Learning chuỗi thời gian (`LSTM` / `GRU` — Nghiên cứu nâng cao có điều kiện):** Chỉ triển khai nếu dữ liệu và phần cứng đáp ứng; không bắt buộc phải triển khai và không mặc định phải tốt hơn Baseline/ML.

---

## 3. Kiến trúc Backend và Luồng Video Stream (Phase 5–6)

Để đảm bảo hệ thống vận hành mượt trên CPU-first và an toàn bộ nhớ khi có Dashboard kết nối:

1. **Một AI Worker duy nhất cho mỗi nguồn video (`Single Producer — Multi Consumer`):**
   - Chỉ duy nhất một pipeline đọc camera/video và chạy suy luận `YOLOv8n-Pose + ByteTrack` cho mỗi nguồn video (`camera_session_id`).
   - **Tuyệt đối không khởi tạo mô hình AI riêng cho từng người dùng/tab mở Web Dashboard.**
2. **Tách biệt AI Inference khỏi FastAPI Event Loop:**
   - AI Worker chạy trên luồng/tiến trình độc lập (worker thread hoặc worker process) để suy luận CPU không làm nghẽn vòng lặp bất đồng bộ (`asyncio`) phục vụ REST API và WebSocket.
3. **Phân tách rõ kênh Video Stream và kênh WebSocket:**
   - **Video Stream (`Camera -> AI Worker -> Annotated Frames -> Video Stream -> Dashboard`):** AI Worker xuất khung hình đã vẽ overlay (`Annotated Frames`) vào bộ đệm đầu ra để phát qua endpoint HTTP streaming (đề xuất **MJPEG** hoặc giao thức phù hợp sẽ chốt chính thức ở Phase 5).
   - **WebSocket:** Ưu tiên truyền **trạng thái thời gian thực, chỉ số hiệu năng (FPS, latency) và metadata sự kiện JSON** gọn nhẹ, không đẩy dữ liệu ảnh/video nặng qua WebSocket.
4. **Bộ đệm có giới hạn (Bounded Buffer):** Sử dụng hàng đợi/bộ đệm cố định kích thước (`maxsize`, chính sách giữ khung mới nhất / drop-oldest) cho cả Video Stream và WebSocket broadcast để client mạng chậm không bao giờ làm phình RAM không kiểm soát.
5. **Cô lập lỗi Telegram và trung thực lỗi Database:**
   - Lỗi kết nối/timeout Telegram được xử lý bất đồng bộ, ghi log rõ ràng và **không bao giờ làm gián đoạn AI Worker**.
   - Lỗi ghi SQLite phải được bắt ngoại lệ tường minh, ghi log lỗi chi tiết và phản hồi trạng thái lỗi thực tế — **tuyệt đối không báo lưu thành công giả**.

---

## 4. Phân tách trách nhiệm 16 thành phần phần mềm

| STT | Thành phần | Trách nhiệm chính |
| :---: | :--- | :--- |
| 1 | **Camera Input** | Kết nối tệp video MP4, webcam laptop (và RTSP mở rộng), quản lý `camera_session_id`, tắt autostart mặc định. |
| 2 | **Video Processing** | Chuẩn hóa kích thước khung hình, gắn đúng `source_pts_sec` (MP4) hoặc `capture_monotonic_sec` (webcam). |
| 3 | **Pose Estimation** | Chạy `YOLOv8n-Pose` trả về bounding box và 17 keypoints COCO kèm độ tin cậy (tích hợp single-pass với tracking). |
| 4 | **Object Tracking** | Chạy `ByteTrack` qua `model.track(persist=True)` gán `Track ID` tạm thời, reset khi đổi phiên, xử lý detection chưa có ID. |
| 5 | **Feature Extraction** | Chuẩn hóa tọa độ theo kích thước cơ thể, tính góc thân, tỷ lệ hộp bao, độ cao hông, vận tốc dọc theo `dt` thực tế và chất lượng khớp. |
| 6 | **Fall Detection Engine** | Quản lý `TemporalBuffer` giới hạn theo track, chạy Rule-based / ML và `State Machine` 5 trạng thái độc lập tầng AI. |
| 7 | **Event Management** | Quản lý `Event Lifecycle` (`event_id`, `OPEN`, `UNRESOLVED_TRACK_LOST`, `POSTURE_RECOVERED`), chống cảnh báo lặp theo lifecycle + cooldown hỗ trợ. |
| 8 | **Notification Service** | Gửi cảnh báo văn bản metadata bất đồng bộ qua Telegram Bot API, cô lập lỗi mạng, mặc định tắt gửi ảnh. |
| 9 | **Database** | Lưu trữ metadata sự kiện, trạng thái tiếp nhận nghiệp vụ (`UNACKNOWLEDGED`/`ACKNOWLEDGED`) và metrics trong SQLite; báo lỗi trung thực khi ghi thất bại. |
| 10 | **Backend API & Video Stream** | FastAPI cung cấp REST API, WebSocket (trạng thái/metadata) và Video Stream (MJPEG annotated frames) đọc từ Bounded Buffer của AI Worker. |
| 11 | **Frontend Dashboard** | Giao diện React + TypeScript + Vite hiển thị Video Stream trực tiếp, lịch sử sự kiện, thống kê hiệu năng và cấu hình. |
| 12 | **Data Processing** | Tạo Dataset Manifest, chia Group Split trước khi trích xuất đặc trưng/cửa sổ trượt, phân biệt xử lý offline và online nhân quả. |
| 13 | **Model Training** | Huấn luyện & tinh chỉnh `Random Forest`, `SVM` (và cân nhắc `LSTM`/`GRU`) bằng Group Cross-Validation trong `Pipeline` chống leakage. |
| 14 | **Model Evaluation** | Đánh giá Frame/Clip/Event-level (1–1 matching, coverage/UNKNOWN rate, 3 loại latency, bảo vệ tuyệt đối tập Test). |
| 15 | **Testing** | Unit tests, integration tests, regression tests và kịch bản biên (ID switch, mất dấu khi sự kiện đang mở, lỗi DB/Telegram). |
| 16 | **Configuration** | Quản lý YAML (thuật toán/ngưỡng) và `.env` (môi trường/secrets/override) với thứ tự ưu tiên rõ ràng và đường dẫn theo `PROJECT_ROOT`. |

---

## 5. Hệ thống 8 sơ đồ luồng Mermaid

### 5.1. Sơ đồ 1 — Kiến trúc tổng thể hệ thống (Cập nhật luồng AI Worker & Video Stream)

```mermaid
flowchart TD
    subgraph NguonDuLieu["Tầng đầu vào Video (Mỗi nguồn 1 phiên riêng)"]
        MP4["Tệp Video MP4 (Timeline video gốc)"]
        CAM["Webcam Laptop (Tắt tự động mở mặc định)"]
        RTSP["Camera IP / RTSP (Mở rộng)"]
    end

    subgraph AIWorker["AI Worker Độc Lập (1 Pipeline / Nguồn Video — Tách khỏi FastAPI Loop)"]
        VP["Video Processing & Gắn Timestamp nguồn"]
        PT["Single-Pass Pose & Tracking (YOLOv8n-Pose model.track + ByteTrack persist=True)"]
        FE["Feature Extraction (dt thực tế) & Temporal Buffer giới hạn"]
        SM["Fall Detection Engine (Rule-based / ML + State Machine 5 trạng thái)"]
        ANN["Tạo Annotated Frames (BBox, Skeleton, Track ID, State)"]
    end

    subgraph BackendLayer["Tầng Backend FastAPI & Lưu trữ (127.0.0.1)"]
        BUF["Bounded Frame Buffer (Giữ khung mới nhất)"]
        VS["Video Stream Endpoint (MJPEG / Phù hợp Phase 5)"]
        EM["Event Manager (Event Lifecycle + event_id + Cooldown hỗ trợ)"]
        DB["SQLite Database (Metadata sự kiện & Trạng thái tiếp nhận)"]
        TG["Telegram Notification Service (Bất đồng bộ, cô lập lỗi)"]
        WS["FastAPI REST API & WebSocket (Trạng thái, Metrics, Metadata)"]
    end

    subgraph FrontendLayer["Tầng Giao diện người dùng"]
        UI["React + TypeScript Dashboard (Nhiều client dùng chung 1 AI Worker)"]
    end

    CFG["Tầng Cấu hình (YAML thuật toán & .env môi trường/secrets theo PROJECT_ROOT)"]

    MP4 --> VP
    CAM --> VP
    RTSP --> VP
    VP --> PT --> FE --> SM
    PT --> ANN
    SM --> ANN
    ANN --> BUF --> VS --> UI
    SM --> EM
    EM --> DB
    EM --> TG
    EM --> WS
    DB --> WS
    WS <--> UI
    CFG -.-> VP
    CFG -.-> SM
    CFG -.-> WS
    CFG -.-> TG
```

### 5.2. Sơ đồ 2 — Luồng hoạt động dự án (Phase 0 đến Phase 7)

```mermaid
flowchart LR
    P0["Phase 0 & 0.1: Khởi tạo, Review & Hoàn thiện tài liệu"] --> P1["Phase 1 (1.1–1.7): Môi trường .venv, Pose & Tracking"]
    P1 --> P2["Phase 2: Fall Engine, State Machine & Event Lifecycle"]
    P2 --> P3["Phase 3: Dataset, Group Split & Đánh giá Baseline (Val)"]
    P3 --> P4["Phase 4 (Nâng cao): ML/DL & So sánh (Khóa mô hình trước Test)"]
    P4 --> P5["Phase 5: Backend FastAPI, Video Stream, SQLite & Telegram"]
    P5 --> P6["Phase 6: Web Dashboard (React/TS)"]
    P6 --> P7["Phase 7: Kiểm thử E2E, Bảo mật, CI & Portfolio"]
```

### 5.3. Sơ đồ 3 — Luồng xử lý AI một lần suy luận trên từng khung hình

```mermaid
flowchart LR
    F["Khung hình RGB + Timestamp nguồn (pts / monotonic)"] --> P["Tiền xử lý (Resize / Kiểm tra frame lỗi)"]
    P --> PT["Single-Pass model.track(persist=True, bytetrack.yaml)"]
    PT --> IDQ{"Có Track ID hợp lệ?"}
    IDQ -- "Chưa có ID" --> SKIP["Bỏ qua cập nhật track (Không crash, ghi log debug)"]
    IDQ -- "Có Track ID" --> KPQ{"Độ tin cậy Keypoint đạt ngưỡng?"}
    KPQ -- "Không" --> U["Ghi nhận khung thiếu dữ liệu (UNKNOWN)"]
    KPQ -- "Có" --> E["Trích xuất đặc trưng theo dt thực tế"]
    E --> W["Cập nhật Temporal Buffer giới hạn theo Track Instance"]
    U --> W
    W --> C["Bộ phân loại (Rule-based / ML)"]
    C --> S["Cập nhật State Machine 5 trạng thái"]
    S --> EV["Cập nhật Event Lifecycle (Event Manager)"]
    S --> O["Xuất Annotated Frame -> Bounded Buffer"]
```

### 5.4. Sơ đồ 4 — Sơ đồ trạng thái AI (State Machine) và liên kết Event Lifecycle

```mermaid
stateDiagram-v2
    [*] --> UNKNOWN: Track mới xuất hiện (Chưa đủ lịch sử chuyển động hoặc đang nằm sẵn)

    UNKNOWN --> NORMAL: Đủ lịch sử hợp lệ ở tư thế đứng/ngồi/đi bình thường
    UNKNOWN --> SUSPECTED: Khôi phục keypoints kèm dấu hiệu ngã bất thường

    NORMAL --> SUSPECTED: Vận tốc rơi đột ngột (theo dt thực) + góc thân / tỷ lệ BBox bất thường
    NORMAL --> UNKNOWN: Mất detection / thiếu keypoints / hết hạn track

    SUSPECTED --> FALL: Tư thế nằm/bất thường duy trì đủ thời lượng xác nhận (Mở event_id -> OPEN)
    SUSPECTED --> NORMAL: Đứng dậy hoặc ngồi ổn định trước ngưỡng xác nhận
    SUSPECTED --> UNKNOWN: Mất dấu đột ngột (Không kết luận an toàn)

    FALL --> RECOVERY: Quan sát thấy đối tượng đứng dậy ổn định (Phục hồi tư thế — KHÔNG phải phục hồi sức khỏe)
    FALL --> UNKNOWN: Mất dấu đối tượng khi event_id đang OPEN (Giữ sự kiện UNRESOLVED_TRACK_LOST)

    RECOVERY --> NORMAL: Duy trì tư thế bình thường ổn định (Đóng giai đoạn té ngã -> POSTURE_RECOVERED)
    RECOVERY --> SUSPECTED: Tái xuất hiện chuyển động té ngã bất thường
    RECOVERY --> UNKNOWN: Mất keypoints / che khuất trong lúc đứng dậy
```

### 5.5. Sơ đồ 5 — Luồng tiền xử lý dữ liệu chuẩn chống Data Leakage (Dataset Pipeline)

```mermaid
flowchart TD
    MAN["Dataset Manifest (Xác minh giấy phép, metadata & danh sách chuỗi)"] --> SPLIT["Group Split theo Subject ID hoặc Sequence ID (Trước khi tạo cửa sổ)"]
    SPLIT --> TR_RAW["Tập Train (Danh sách chuỗi độc lập)"]
    SPLIT --> VA_RAW["Tập Validation (Danh sách chuỗi độc lập)"]
    SPLIT --> TE_RAW["Tập Test (Khóa kín — Chỉ chạy sau khi chốt toàn bộ mô hình)"]
    TR_RAW --> POSE["Trích xuất Pose (YOLOv8n-Pose cấu hình đồng nhất)"]
    VA_RAW --> POSE
    TE_RAW --> POSE
    POSE --> SEQ["Tiền xử lý độc lập từng sequence (Phân biệt Offline vs Online nhân quả — không nhìn tương lai)"]
    SEQ --> WIN["Tạo Sliding Window nội bộ từng sequence (Không vượt ranh giới video/split)"]
    WIN --> FEAT["Feature Engineering (Đặc trưng động học & thống kê theo dt thực)"]
    FEAT --> OUT["Huấn luyện / Đánh giá (Scaler/Imputer chỉ fit trên Train từng fold)"]
```

### 5.6. Sơ đồ 6 — Luồng huấn luyện Machine Learning & Deep Learning

```mermaid
flowchart TD
    TR["Tập Train (Đã tách theo Group Split)"] --> CV["Group Cross-Validation (GroupKFold / StratifiedGroupKFold)"]
    CV --> PIPE["Sklearn Pipeline (Fit Imputer + Scaler + Feature Selection chỉ trên Train fold)"]
    PIPE --> M1["Random Forest"]
    PIPE --> M2["SVM (RBF / Linear)"]
    PIPE --> M3["LSTM / GRU (Nghiên cứu nâng cao — Chỉ chạy nếu dữ liệu & phần cứng đáp ứng)"]
    M1 --> VAL["Đánh giá, chọn mô hình & tinh chỉnh ngưỡng trên Validation"]
    M2 --> VAL
    M3 --> VAL
    VAL --> CMP["So sánh công bằng với Rule-based Baseline trên Validation"]
    CMP --> LOCK["Khóa quyết định mô hình, preprocessing & threshold trước khi chạm tập Test"]
```

### 5.7. Sơ đồ 7 — Luồng đánh giá mô hình và bảo vệ tập Test

```mermaid
flowchart TD
    LOCK["Mô hình, Preprocessing & Threshold đã KHÓA từ Validation"] --> TEST["Tập Test cố định (Chạy 1 lần — Không quay lại tinh chỉnh)"]
    TEST --> INF["Suy luận với ghi nhận đầy đủ cấu hình (HW, model, imgsz, tracker)"]
    INF --> LV1["Frame-level (Precision, Recall, F1, Coverage & tỷ lệ UNKNOWN)"]
    INF --> LV2["Clip-level (Confusion Matrix, TP/FP/TN/FN từng chuỗi)"]
    INF --> LV3["Event-level — Trọng tâm (Ghép 1–1 đúng sequence, TP/FP/FN, Suppressed count, không dùng TN tùy tiện)"]
    LV3 --> FAH["False Alarms per Hour (Kèm tổng thời lượng ADL)"]
    INF --> LAT["Đo 3 loại độ trễ (Inference / Event Detection / Notification Latency) & FPS thực đo"]
    LV1 --> RPT["Báo cáo so sánh trung thực & Phân tích lỗi (Error Analysis)"]
    LV2 --> RPT
    FAH --> RPT
    LAT --> RPT
```

### 5.8. Sơ đồ 8 — Luồng cảnh báo, vòng đời sự kiện và xử lý lỗi

```mermaid
sequenceDiagram
    participant AI as AI Worker (State Machine)
    participant EM as Event Manager
    participant DB as SQLite Database
    participant WS as FastAPI WebSocket
    participant TG as Telegram Bot API
    participant UI as React Dashboard

    AI->>EM: Báo chuyển trạng thái -> FALL (camera_session_id, track_instance_id, source_ts)
    EM->>EM: Kiểm tra Event Lifecycle (Track đang có event_id OPEN? Hay đang trong anti-flapping cooldown?)
    alt Sự kiện đang OPEN hoặc bị chặn chống lặp
        EM-->>AI: Suppress cảnh báo trùng lặp (Ghi nhận bộ đếm suppressed, KHÔNG tạo event mới)
    else Tạo sự kiện té ngã mới (event_id, status=OPEN, ack=UNACKNOWLEDGED)
        EM->>DB: Ghi metadata sự kiện (KHÔNG chứa ảnh thô mặc định)
        alt Ghi DB thành công
            DB-->>EM: Xác nhận lưu thành công
        else Lỗi Database
            DB-->>EM: Báo ngoại lệ DB (Ghi log lỗi rõ ràng, KHÔNG báo lưu thành công giả)
        end
        par Đẩy metadata thời gian thực
            EM->>WS: Broadcast JSON metadata (event_id, state, db_saved, timestamp)
            WS-->>UI: Cập nhật cảnh báo & lịch sử tức thời
        and Gửi cảnh báo Telegram bất đồng bộ (Nếu TELEGRAM_ENABLED=true)
            EM->>TG: Gửi tin nhắn văn bản metadata (Không gửi ảnh mặc định)
            alt Gửi thành công
                TG-->>EM: HTTP 200 OK (Ghi nhận notification_latency & trạng thái sent)
            else Lỗi mạng / Timeout
                TG-->>EM: Ghi log lỗi đã redact secrets (Không làm gián đoạn AI Worker)
            end
        end
    end
```

---

## 6. Cấu trúc thư mục mục tiêu

*(Lưu ý: Đây là cấu trúc mục tiêu cho toàn bộ vòng đời dự án. Trong Phase 0 và Phase 0.1 chỉ duy trì đúng 15 tệp tài liệu/cấu hình cần thiết, **không** tạo trước thư mục hay tệp mã nguồn rỗng.)*

```text
<PROJECT_ROOT>\
├── AGENTS.md                  # Quy định bắt buộc cho AI Agent & quy trình phát triển
├── README.md                  # Tài liệu giới thiệu dự án tiếng Việt
├── progress.md                # Theo dõi tiến độ, quyết định kỹ thuật & checkpoint
├── .gitignore                 # Loại trừ secrets, .venv, runtime data, cache, datasets, weights
├── .env.example               # Mẫu biến môi trường (không chứa thông tin thật)
├── pyproject.toml             # Cấu hình dự án Python, Ruff, Pytest (tạo ở Phase 1)
├── requirements.txt           # Danh sách thư viện ghim phiên bản (tạo ở Phase 1)
├── .venv/                     # Môi trường ảo Python 3.12 riêng biệt (Phase 1.1, không commit)
├── .cache/                    # Cache cục bộ (pip, torch, ultralytics) giới hạn trong dự án (không commit)
├── data/                      # Dữ liệu runtime cục bộ (SQLite DB + WAL/SHM, không commit)
├── backend/                   # Mã nguồn AI Engine & FastAPI Backend (Phase 1–5)
│   ├── app/                   # FastAPI app, routers, schemas, websockets, stream, services
│   ├── core/                  # Camera input, single-pass Pose+Track, Feature Extraction, State Machine, Event Manager
│   └── db/                    # SQLite models, repository & error handling
├── frontend/                  # Ứng dụng Web Dashboard React + TypeScript + Vite (Phase 6)
├── configs/                   # Tệp cấu hình YAML cho thuật toán, ngưỡng & benchmark (Phase 1–2)
├── datasets/                  # Manifest, split JSON & tài liệu dataset; raw/processed bị gitignore (Phase 3)
├── models/                    # Trọng số mô hình cục bộ (bị gitignore weights)
├── notebooks/                 # Jupyter Notebooks cho EDA, huấn luyện & so sánh mô hình (Phase 4)
├── scripts/                   # Kịch bản CLI chạy smoke test, demo MP4, benchmark, huấn luyện (Phase 1–4)
├── tests/                     # Unit tests, integration tests và fixtures kiểm thử an toàn (Phase 1–7)
├── results/                   # Báo cáo thực nghiệm, biểu đồ, bảng kết quả (loại trừ ảnh riêng tư)
├── docs/                      # Toàn bộ tài liệu dự án tiếng Việt
├── .agents/                   # Custom skills cấp workspace (chỉ tạo khi được phê duyệt)
└── .github/                   # GitHub Actions workflows (CI lint & test — Phase 7)
```
