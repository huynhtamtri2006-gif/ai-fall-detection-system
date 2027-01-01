# PHƯƠNG PHÁP ĐÁNH GIÁ VÀ BẢO VỆ TẬP TEST — FALLGUARD AI

*(Cập nhật hoàn thiện tại Phase 0.1 — Bổ sung quy tắc ghép sự kiện nghiêm ngặt, báo cáo coverage/UNKNOWN, 3 loại độ trễ và kỷ luật bảo vệ tập Test)*

> **Nguyên tắc trung thực khoa học:** Không tạo benchmark giả, không công bố FPS hoặc chỉ số chất lượng chưa đo thực tế, không sao chép số liệu từ dự án/bài báo khác, và **tuyệt đối không dùng kết quả tập Test để quay lại chọn hoặc tinh chỉnh mô hình/ngưỡng**.

---

## 1. Ba cấp độ đánh giá (Event-level là trọng tâm)

| Cấp độ | Đơn vị đánh giá | Ý nghĩa & Mục đích sử dụng | Lưu ý kỹ thuật bắt buộc |
| :--- | :--- | :--- | :--- |
| **1. Frame-level Evaluation** | Từng khung hình (`frame_t`) | Gỡ lỗi bộ trích xuất đặc trưng, State Machine và mô hình phân loại ML theo từng thời điểm. | **Không loại bỏ tùy tiện các frame `UNKNOWN`.** Bắt buộc báo cáo song song **Coverage** (% frame đủ dữ liệu pose hợp lệ) và **Tỷ lệ `UNKNOWN`** (%). |
| **2. Clip-level Evaluation** | Từng chuỗi video (`sequence_id`) | Kiểm tra khả năng phân biệt chuỗi có té ngã (`Fall clip`) và chuỗi sinh hoạt bình thường (`ADL clip`). | Phù hợp báo cáo `Confusion Matrix` (TP, FP, TN, FN) ở cấp chuỗi, nhưng không phản ánh độ trễ phát hiện hay số lần báo giả lặp trong cùng chuỗi. |
| **3. Event-level Evaluation** *(Trọng tâm hệ thống)* | Từng sự kiện cảnh báo (`FALL event`) | Đánh giá sát nhất hành vi hệ thống cảnh báo thời gian thực: phát đúng lúc, không bỏ sót và không gây báo động giả. | Báo cáo số đếm thực tế **`TP`, `FP`, `FN`**; **KHÔNG sử dụng `TN` một cách tùy tiện ở Event-level** (vì chuỗi video liên tục không có số đếm "phi sự kiện" tự nhiên). |

---

## 2. Quy tắc ghép sự kiện (Event-level Matching Rules)

Giữa tập các cảnh báo thực sự phát ra (`emitted_alerts`) và tập sự kiện té ngã nhãn thật (`gt_events`), áp dụng bộ quy tắc bắt buộc:

1. **Điều kiện cùng phạm vi (Scope Matching):** Chỉ được phép ghép một cảnh báo dự đoán với một `gt_event` nằm trong **cùng một `sequence_id`** (và **cùng `subject_id`/`object_id`** nếu dataset có nhãn đối tượng đa người).
2. **Cửa sổ dung sai thời gian (Tolerance Window):**
   - Một cảnh báo `FALL` phát ra tại thời điểm trên timeline nguồn $t_{\text{pred}}$ được xem là ứng viên hợp lệ cho `gt_event` có khoảng $[t_{\text{start}}, t_{\text{end}}]$ nếu:
     $$t_{\text{start}} \le t_{\text{pred}} \le t_{\text{end}} + \Delta_{\text{post}}$$
     (trong đó $\Delta_{\text{post}}$, ví dụ `3.0 giây`, được chốt cố định trên Validation trước khi khóa đánh giá tập Test).
3. **Nguyên tắc ghép Một–Một (Strict One-to-One Matching):**
   - Mỗi `gt_event` chỉ được ghép tối đa với **1 cảnh báo hợp lệ** (ưu tiên cảnh báo sớm nhất rơi vào cửa sổ dung sai) và tính là **1 TP**.
   - Mỗi cảnh báo chỉ được ghép tối đa với **1 `gt_event`**.
4. **Tính False Positive (FP) & False Negative (FN) nghiêm ngặt:**
   - **Mọi cảnh báo thực sự phát ra nhưng không ghép hợp lệ** (bao gồm cảnh báo trên chuỗi ADL, cảnh báo ngoài cửa sổ dung sai, hoặc **cảnh báo thừa thứ 2 trở đi** trên cùng một cú ngã nếu Event Lifecycle để lọt) đều bị tính là **FP**.
   - Mọi `gt_event` không được ghép với cảnh báo hợp lệ nào đều bị tính là **FN**.
5. **Theo dõi riêng cảnh báo bị chặn chống lặp (`Suppressed Alerts`):**
   - Hệ thống ghi nhận riêng bộ đếm **`suppressed_alert_count`** (các tín hiệu bị Event Lifecycle hoặc cooldown chặn không phát ra) để kiểm chứng hiệu quả chống spam mà không làm sai lệch số liệu `TP`/`FP` của cảnh báo thực sự phát ra.

---

## 3. Bộ chỉ số đánh giá và xử lý trường hợp mẫu số bằng 0

### 3.1. Chỉ số chất lượng & quy tắc mẫu số bằng 0
- **Báo cáo đầy đủ số đếm thực tế:** Luôn in kèm bảng số nguyên `TP`, `FP`, `FN` (và `TN` chỉ ở Frame-level / Clip-level, **không dùng ở Event-level**), cùng `suppressed_alert_count`, `pose_coverage_pct` và `unknown_frame_pct`.
- **Precision:** $\text{Precision} = \frac{TP}{TP + FP}$. Nếu $TP + FP = 0 \Rightarrow$ báo cáo tường minh là **`N/A (mẫu số 0: TP=0, FP=0)`**, không tự thay bằng `0` hay `1` một cách âm thầm.
- **Recall:** $\text{Recall} = \frac{TP}{TP + FN}$. Nếu $TP + FN = 0 \Rightarrow$ báo cáo tường minh là **`N/A (mẫu số 0: TP=0, FN=0)`**.
- **F1-score (công thức trực tiếp, nhất quán với Precision và Recall):**
  $$F_1 = \frac{2TP}{2TP + FP + FN}$$
  - Nếu mẫu số $2TP + FP + FN > 0$: tính trực tiếp theo công thức trên, **bao gồm trường hợp $TP = 0$ và $FP + FN > 0$ cho kết quả $F_1 = 0.0$** (khi đó Precision và/hoặc Recall bằng `0.0` hoặc `N/A`, còn $F_1$ vẫn xác định bằng `0.0` và nhất quán hoàn toàn với công thức tương đương khi cả Precision và Recall đều xác định).
  - Nếu mẫu số $2TP + FP + FN = 0$ (tức đồng thời $TP = 0$, $FP = 0$, $FN = 0$): báo cáo tường minh **`N/A (mẫu số 0: TP=0, FP=0, FN=0)`**.
- **False Alarms per Hour (FA/h):**
  $$\text{FA/h} = \frac{\text{Tổng số } FP \text{ trên các chuỗi ADL}}{\text{Tổng thời lượng video ADL (giờ)}}$$
  - **Bắt buộc ghi rõ tổng thời lượng video ADL (phút/giờ)** đi kèm kết quả `FA/h` (vì trên tập nhỏ như UR Fall, tổng thời lượng ADL chỉ vài phút nên việc ngoại suy theo giờ có sai số rất lớn — cần diễn giải trung thực). Nếu thời lượng ADL bằng 0 $\Rightarrow$ `N/A`.

### 3.2. Phân biệt 3 loại độ trễ (Latency) và hiệu năng phần cứng
Hệ thống tách bạch rõ 3 chỉ số độ trễ khác nhau (báo cáo mean, median và p95), **tuyệt đối không lấy timestamp trên timeline video MP4 trừ trực tiếp cho timestamp đồng hồ hệ thống**:
1. **Inference Latency (`inference_ms`):** Thời gian suy luận và xử lý AI trên mỗi khung hình, đo bằng đồng hồ monotonic (`time.perf_counter()`), tách riêng thời gian `model.track()` single-pass, trích xuất đặc trưng và cập nhật State Machine/ML.
2. **Event Detection Latency (`event_detection_latency_sec`):** Độ trễ phát hiện theo **timeline nguồn video** từ lúc sự kiện té ngã bắt đầu đến lúc State Machine xác nhận `FALL`: $t_{\text{fall\_confirmed}} - t_{\text{fall\_start}}$ (cả hai mốc phải nằm trên cùng hệ quy chiếu timeline nguồn).
3. **Notification Latency (`notification_latency_ms`):** Thời gian thực tế (wall-clock processing/delivery time) từ lúc sự kiện `FALL` được tạo trong Event Manager đến lúc hoàn tất phát thông báo, **đo bằng đồng hồ monotonic** (`time.monotonic()` / `time.perf_counter()`):
   - **Nếu có nhiều kênh cảnh báo, bắt buộc đo và báo cáo riêng từng kênh** (ví dụ tách riêng `ws_notification_latency_ms` cho WebSocket và `telegram_notification_latency_ms` cho Telegram Bot API), không gộp chung hoặc cộng trừ chéo với timestamp của tệp video MP4.

### 3.3. Yêu cầu hồ sơ cấu hình bắt buộc khi Benchmark (Reproducible Benchmark Card)
Mọi kết quả FPS và độ trễ công bố từ Phase 1.6 trở đi **bắt buộc** đi kèm đầy đủ ngữ cảnh đo:
- Cấu hình phần cứng thực tế (CPU, RAM, thiết bị chạy `cpu` hay khác).
- Phiên bản thư viện và trọng số mô hình (`ultralytics`, `torch`, `yolov8n-pose.pt`, `imgsz`, `conf`, `iou`).
- Tham số tracking (`tracker="bytetrack.yaml"`, `persist=True`, bộ giải tracking thực tế và phiên bản `lap`/`lapx` nếu phiên bản Ultralytics sử dụng yêu cầu).
- Thông tin nguồn video kiểm thử (độ phân giải, FPS gốc, thời lượng, headless hay có vẽ overlay/hiển thị cửa sổ).
- **Mọi mục tiêu FPS trước khi đo chỉ là mục tiêu thử nghiệm; không công bố số liệu chưa đo thực tế.**
- **Ghi chú tách bạch tại Phase 1.3 – 1.3B.1 (Kiểm thử kỹ thuật Video MP4, Thực nghiệm `confidence` / `imgsz` & Đối chiếu review độc lập trên dữ liệu phát triển):**
  - Thời gian suy luận trung bình và tổng thời gian xử lý quan sát được khi chạy `scripts/demo_video.py` trên `video_test_1.mp4` và `video_test_2.mp4` chỉ là **số liệu quan sát vận hành pipeline** (có hoặc không kèm mã hóa `VideoWriter`), **KHÔNG phải benchmark FPS chính thức** (sẽ chuẩn hóa và đo có kiểm soát ở Phase 1.6).
  - Hai video MP4 trên và ảnh tĩnh `bus.jpg` chỉ là **dữ liệu phát triển và kiểm tra kỹ thuật**, **KHÔNG phải tập Test độc lập**; tuyệt đối **không công bố Precision, Recall, mAP hay F1** khi chưa có ground truth phù hợp.
  - **Phân biệt chất lượng Pose kỹ thuật với xác minh đối tượng là người:** Trạng thái `sufficient` (`Pose du du lieu`) chỉ cho biết dữ liệu khung xương đủ số điểm hợp lệ và confidence khớp đạt ngưỡng, **không** khẳng định đối tượng chắc chắn là người thật (thực tế tại Video 02 với `imgsz=640, conf=0.40`, `YOLOv8n-Pose` vẫn nhận diện nhầm thân cây ở 14 frame với 11–13/17 khớp giả đạt ngưỡng).
  - **Tóm tắt thực nghiệm `imgsz` (Phase 1.3A.1) & Kết quả review độc lập chốt tại Phase 1.3B.1 (`conf=0.40, kpt_conf=0.40`):**
    - 4 video đầu ra Phase 1.3A.1 có SHA-256 khớp báo cáo; Video 01 đọc đủ `196` frame và Video 02 đọc đủ `345` frame ở cả hai cấu hình `640` và `768`.
    - `imgsz=640` *(Cấu hình nhẹ đối chiếu qua `--imgsz 640`)*: `bus.jpg` `4` người, Video 01 `196/196` (`0` low_q), Video 02 có `14` frame nhận diện nhầm vùng cây (tại frame `276` nhận diện `3` người thật và nhầm `1` cây), Video 02 kèm `VideoWriter` mất `30,62` giây (`70.02 ms/frame`).
    - `imgsz=768` *(Cấu hình mặc định tạm thời cho pipeline MP4 từ Phase 1.3B.1; chưa xác minh tối ưu cho webcam)*: `bus.jpg` giữ nguyên `4` người, Video 01 `196/196` (`0` low_q), Video 02 không thấy khung nhận diện nhầm vùng cây qua kiểm tra video đầu ra (tại frame `276` nhận diện `6` người thật), nhưng review độc lập ghi nhận tại frame `112` và `304` vẫn có trường hợp `768` bỏ sót người mà `640` phát hiện được, một số người ngồi hoặc ở xa vẫn chưa được nhận diện, và thời gian xử lý Video 02 kèm `VideoWriter` tăng từ `30,62` lên `37,80` giây (khoảng `+23,4%`; chạy headless tại Phase 1.3B.1 đạt `32.92s`, `90.40 ms/frame`). **Không khẳng định hệ thống đã loại bỏ mọi False Positive.**
    - `imgsz=960` *(Không chọn)*: Không thấy FP cây nhưng làm giảm `bus.jpg` từ `4 -> 3` người và tạo `3` lượt nhiễu `low_q` thừa trên Video 01 (`229.45 ms/frame`).
  - **Ghi nhận về thứ tự detection & Tracking (Phase 1.4):** Nhãn `Phat hien #N` đổi giữa các frame vì chưa có Tracking; tổng lượt phát hiện thô không bằng số người duy nhất. Tích hợp `ByteTrack` ở Phase 1.4 sẽ giải quyết bài toán duy trì `Track ID` tạm thời nhưng **không bảo đảm loại bỏ mọi False Positive** nếu vật thể nền bị nhận diện lặp qua nhiều frame.

---

## 4. Kỷ luật bảo vệ tập Test giữa Phase 3 và Phase 4

Để ngăn tuyệt đối rò rỉ thông tin (test-set overfitting / p-hacking):

1. **Trong Phase 3 (Xây dựng & phân tích Baseline):**
   - Chỉ sử dụng tập **Train / Validation** để thiết kế đặc trưng, hiệu chỉnh ngưỡng Rule-based Baseline và phân tích lỗi (Error Analysis).
   - **Không chạm vào tập Test ở Phase 3** nếu dự án tiếp tục sang Phase 4 để so sánh và chọn mô hình.
2. **Trong Phase 4 (Huấn luyện, tinh chỉnh & so sánh mô hình AI):**
   - Sử dụng **Train / Validation** và **Group Cross-Validation** (`GroupKFold` / `StratifiedGroupKFold`) để huấn luyện `Random Forest`, `SVM` (và `LSTM`/`GRU` nếu đủ điều kiện), tinh chỉnh siêu tham số và chọn mô hình ứng viên tốt nhất so với Baseline.
   - **Khóa toàn bộ quyết định (Model Freeze):** Chốt cố định phiên bản mô hình, pipeline preprocessing, siêu tham số và ngưỡng quyết định trên Validation trước khi mở tập Test.
   - **Đánh giá trên tập Test đúng một lần:** Chạy so sánh Baseline đã khóa và mô hình đã khóa trên tập Test để ghi nhận báo cáo cuối cùng. **Tuyệt đối không dùng kết quả tập Test để quay lại đổi mô hình hay điều chỉnh ngưỡng.**
3. **Phương án dự phòng nếu Phase 4 bị chặn:**
   - Nếu Phase 4 bị chặn bởi hạn chế dữ liệu hoặc phần cứng và người dùng phê duyệt giữ **Rule-based Baseline** làm mô hình chính, tiến hành **khóa toàn bộ cấu hình Baseline** rồi mới chạy đánh giá tổng kết một lần trên tập Test trước khi chuyển sang Phase 5.

---

## 5. Kịch bản kiểm thử tình huống biên (Edge-Case Test Suite)

1. **Người mới xuất hiện đang nằm sẵn:** Khởi tạo `UNKNOWN`, không mặc định `NORMAL`.
2. **Ngồi xuống ghế / ngồi xổm và đứng dậy:** Không phát `FALL`.
3. **Cúi gập người nhặt đồ:** Không xác nhận `FALL`.
4. **Nằm xuống chậm có chủ đích & tập thể dục:** Kiểm thử và ghi nhận trung thực trong Error Analysis.
5. **Che khuất nặng / mất `Track ID` khi đang `NORMAL`:** Chuyển `UNKNOWN`, không báo an toàn giả.
6. **Mất `Track ID` khi sự kiện `FALL` đang `OPEN`:** Chuyển track sang `UNKNOWN` và giữ vòng đời sự kiện ở `UNRESOLVED_TRACK_LOST` (không đóng sự kiện).
7. **ID switch / ID reuse & nhiều người đồng thời:** Không trộn buffer, không tự động gộp sự kiện hai người khi thiếu bằng chứng.
8. **Sự kiện té ngã kéo dài vượt thời gian cooldown:** Chỉ phát đúng 1 cảnh báo khởi tạo cho `event_id`; không tạo cảnh báo mới khi hết cooldown; ghi nhận riêng `suppressed_alert_count`.
9. **Phục hồi tư thế (`FALL -> RECOVERY -> NORMAL`):** Ghi nhận `POSTURE_RECOVERED` (chỉ phục hồi tư thế quan sát được, không gọi là phục hồi sức khỏe).
10. **Lỗi ghi SQLite & lỗi mạng Telegram:** Ghi nhận lỗi DB rõ ràng (không báo thành công giả); lỗi Telegram không làm gián đoạn AI Worker.
