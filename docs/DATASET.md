# NGHIÊN CỨU DATASET VÀ KẾ HOẠCH TIỀN XỬ LÝ — FALLGUARD AI

*(Cập nhật hoàn thiện tại Phase 0.1 — Tách bạch thông tin đã xác minh và chưa xác minh; chuẩn hóa thứ tự pipeline chống rò rỉ dữ liệu)*

> **Quy định Phase 0 & Phase 0.1:** Tuyệt đối **không tải dataset** trong giai đoạn lập kế hoạch và **không yêu cầu người dùng thực hiện các cú ngã nguy hiểm** để thu thập dữ liệu.

---

## 1. Xác minh chi tiết các nguồn Dataset chính thức

### 1.1. UR Fall Detection Dataset (URFD) — **NGUỒN ƯU TIÊN CHÍNH**
- **Nguồn phát hành:** Interdisciplinary Centre for Computational Modelling, University of Rzeszów (Ba Lan) — tác giả Bogdan Kwolek & Michal Kępski.
- **Đường dẫn chính thức:** `https://fenix.ur.edu.pl/mkepski/ds/uf.html`
- **Bài báo trích dẫn bắt buộc:** Bogdan Kwolek, Michal Kepski, *"Human fall detection on embedded platform using depth maps and wireless accelerometer"*, Computer Methods and Programs in Biomedicine, Vol. 117, Issue 3, Dec 2014, pp. 489–501.

#### Bảng đối chiếu trạng thái xác minh UR Fall (trước khi tải ở Phase 3)

| Hạng mục kiểm tra | Trạng thái xác minh | Thông tin ghi nhận từ nguồn chính thức & tài liệu trích dẫn |
| :--- | :---: | :--- |
| **Quy mô công bố** | `VERIFIED` (từ trang gốc & bài báo) | Công bố tổng 70 chuỗi (30 chuỗi Fall: `fall-01`..`fall-30`, 40 chuỗi ADL: `adl-01`..`adl-40`); Camera 0 đặt song song sàn cho cả Fall và ADL, Camera 1 gắn trần chỉ có cho Fall. Quy ước tên gói RGB Camera 0: `fall-XX-cam0-rgb.zip`, `adl-XX-cam0-rgb.zip`. |
| **Danh sách đủ 70 gói RGB Camera 0 thực sự tải được** | **`UNVERIFIED`** | **Không khẳng định đủ 70 tệp RGB Camera 0 đang sẵn sàng tải về** cho đến khi kiểm tra trực tiếp HTTP status từng liên kết trong bước tạo Manifest ở Phase 3. |
| **Dung lượng thực tế các gói RGB Camera 0** | **`UNVERIFIED` (Ước tính)** | Trang tổng quan không công bố một con số tổng byte cố định cho riêng nhánh RGB Camera 0; ước tính sơ bộ từ vài trăm MB đến ~1–2 GB — phải đo chính xác ở Phase 3 trước khi tải hàng loạt. |
| **Định dạng timestamp & đồng bộ** | `VERIFIED` (nguyên lý) / `PARTIAL` (schema chi tiết) | Theo trang gốc `fenix.ur.edu.pl`, các luồng cảm biến (Kinect depth/RGB và gia tốc kế) ghi độc lập (không khóa phần cứng), đi kèm tệp đồng bộ ghi chỉ số khung hình và thời gian tính bằng **mili-giây (ms)** kể từ đầu chuỗi, ghép theo **mốc thời gian gần nhất (nearest timestamp)**. Cấu trúc chính xác từng cột của tệp sync cần kiểm chứng trực tiếp trên tệp thật ở Phase 3. |
| **Định dạng nhãn & cách đồng bộ nhãn từ Depth sang RGB** | `VERIFIED` (nguyên lý) / **`UNVERIFIED` (lệch khung thực tế)** | Các tệp `urfall-cam0-falls.csv` và `urfall-cam0-adls.csv` chứa đặc trưng và nhãn tư thế trích xuất từ chuỗi **depth Camera 0** (các giá trị rời rạc như `-1`, `0`, `1` phân biệt chưa ngã/đang chuyển trạng thái/đang nằm trên sàn). Khi ánh xạ sang ảnh **RGB Camera 0**, phải kiểm chứng độ khớp theo số khung hình / timestamp thực tế trên dữ liệu thật ở Phase 3 (tránh giả định số lượng khung RGB và Depth luôn bằng nhau tuyệt đối). |
| **Subject ID (Mã định danh người tham gia)** | **`UNVERIFIED` / Không có sẵn đầy đủ** | Tài liệu gốc không cung cấp bảng `subject_id` công khai cho toàn bộ 70 chuỗi. Do đó, với UR Fall **chỉ được tuyên bố `sequence-independent split`**, tuyệt đối **không tuyên bố `subject-independent split`**. |
| **Điều kiện giấy phép** | `VERIFIED` | **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** — chỉ dùng nghiên cứu/học thuật phi thương mại, bắt buộc trích dẫn bài báo gốc. **Tuyệt đối không đẩy dữ liệu gốc lên GitHub repository của dự án.** |

- **Hạn chế quan trọng của UR Fall (phải báo cáo trung thực):** Quy mô **rất nhỏ (tối đa 70 chuỗi)**, chủ yếu 1 người/khung hình, bối cảnh phòng lặp lại và là cú ngã diễn tập. Do cỡ mẫu nhỏ, kết quả đánh giá trên tập Test (khoảng ~14 chuỗi) sẽ có phương sai cao (1 chuỗi sai ảnh hưởng lớn tới Precision/Recall) và không đủ để khẳng định khả năng tổng quát hóa ngoài môi trường thực tế.

### 1.2. UP-Fall Detection Dataset — **NGUỒN BỔ SUNG CHỌN LỌC**
- **Nguồn phát hành:** Faculty of Engineering, Universidad Panamericana (Mexico City, Mexico) — Lourdes Martínez-Villaseñor et al.
- **Đường dẫn chính thức:** `https://sites.google.com/up.edu.mx/har-up` và bài báo gốc *Sensors* 2019, 19(9), 1988 (`https://doi.org/10.3390/s19091988`).
- **Thông tin đã xác minh từ bài báo gốc (*Sensors* 2019):**
  - **17 tình nguyện viên khỏe mạnh** (9 nam, 8 nữ, tuổi 18–24), có `subject_id` rõ ràng; mỗi người thực hiện **3 lượt (trials)** cho **11 hoạt động** (6 ADL, 5 Fall).
  - **2 camera RGB** (`640×480`, tốc độ ~`18 Hz`), kèm IMU, EEG và cảm biến hồng ngoại.
  - **Dung lượng theo bài báo gốc *Sensors* 2019:** Tổng dữ liệu thô thu thập đa phương thức công bố là **>850 GB**, trong đó tập hợp nhất sau đồng bộ khoảng **~812 GB** và tập đặc trưng trích xuất bổ sung khoảng **~171 GB**.
  - **Dung lượng riêng nhánh RGB chọn lọc theo từng subject/camera:** **`UNVERIFIED`** (chưa tải, chưa kiểm tra trực tiếp từng tệp trên Google Drive/portal của nhóm tác giả ở Phase 0.1).
  - **Giấy phép:** Công bố mở phục vụ nghiên cứu học thuật, yêu cầu trích dẫn bài báo gốc; **không phân phối lại dữ liệu trên repository dự án**.
- **Phương án sử dụng:** **Tuyệt đối không tải trọn bộ dữ liệu thô (>850 GB / ~812 GB)** vì vượt xa dung lượng trống ổ `D:\` (124.79 GB). Nếu cần kiểm thử chéo (Cross-Dataset) hoặc mở rộng dữ liệu ở Phase 3–4, chỉ kiểm tra dung lượng và xin phê duyệt tải một tập con nhỏ camera RGB theo `subject_id`.

### 1.3. Le2i Fall Detection Dataset — **KHÔNG ƯU TIÊN**
- **Nguồn gốc:** Phòng thí nghiệm Le2i (CNRS, Université de Bourgogne, Pháp) — Charfi et al., *JEI* 2013 (~191–220 video RGB 25 FPS, 9 đối tượng, 4 bối cảnh).
- **Trạng thái nguồn & pháp lý:** Trang gốc `le2i.cnrs.fr` không còn truy cập ổn định; các bản sao cộng đồng không kèm giấy phép chuẩn hóa rõ ràng → **không chọn làm dataset chính**.

---

## 2. Thứ tự chuẩn của Dataset Pipeline (Chống Data Leakage tuyệt đối)

Pipeline chuẩn hóa dữ liệu từ Phase 3 trở đi bắt buộc tuân thủ đúng trình tự sau (đồng bộ với Sơ đồ 5 trong [ARCHITECTURE.md](ARCHITECTURE.md)):

```text
Dataset Manifest
  -> Group Split theo Subject ID hoặc Sequence ID
  -> Tách riêng Train / Validation / Test
  -> Trích xuất Pose (YOLOv8n-Pose cấu hình đồng nhất)
  -> Tiền xử lý độc lập theo từng sequence
  -> Tạo Sliding Window nội bộ từng sequence
  -> Feature Engineering (chỉ dùng dữ liệu nhân quả cho đánh giá realtime)
  -> Training / Evaluation (Scaler / Imputer / Feature Selection chỉ fit trên Train từng fold)
```

### Các quy tắc kỹ thuật bắt buộc trong Dataset Pipeline:
1. **Chia nhóm TRƯỚC khi tạo cửa sổ thời gian:** Tuyệt đối chia Train / Validation / Test ở cấp `sequence_id` (UR Fall) hoặc `subject_id` (UP-Fall nếu dùng) **trước** bước tạo `Sliding Window` và `Feature Engineering`.
2. **Cửa sổ thời gian không bao giờ vượt ranh giới:** Mọi `Sliding Window` phải nằm trọn vẹn trong **một sequence đơn lẻ** và **một split đơn lẻ**; tuyệt đối không nối ghép hai chuỗi khác nhau và không chia ngẫu nhiên từng frame (`frame-level random split`).
3. **Trung thực về loại phân chia:**
   - Với UR Fall (không có đủ `subject_id`): chỉ ghi nhận và tuyên bố **`sequence-independent split`** (tỷ lệ dự kiến 60% Train / 20% Validation / 20% Test, stratified theo nhãn Fall/ADL, cố định `random_seed = 42` lưu trong `datasets/splits/urfd_split_v1.json`).
   - Chỉ được tuyên bố **`subject-independent split`** trên bộ dữ liệu có đầy đủ `subject_id` được xác minh (như UP-Fall).
4. **Fit tiền xử lý bên trong từng Fold:** Mọi bước `SimpleImputer`, `StandardScaler` và `Feature Selection` (nếu có) phải đặt trong `sklearn.pipeline.Pipeline` và **chỉ `fit` trên tập Train của từng fold** trong quá trình Group Cross-Validation (`GroupKFold` / `StratifiedGroupKFold`).
5. **Phân biệt Tiền xử lý Offline và Xử lý Online nhân quả (Causal Processing):**
   - **Tiền xử lý Offline (chỉ phục vụ khám phá EDA, làm sạch manifest, đối chiếu nhãn):** Có thể duyệt toàn bộ chuỗi để kiểm tra thiếu ảnh, đối chiếu nhãn depth-RGB và thống kê chất lượng chuỗi.
   - **Xử lý Online / Đặc trưng đánh giá hệ thống Realtime:** **Tuyệt đối không sử dụng các frame tương lai ($t' > t$)** — không dùng nội suy hai chiều (bidirectional interpolation), không dùng bộ lọc làm mượt không nhân quả (zero-phase/centered moving average) và không dùng cửa sổ trượt có tâm nhìn sang tương lai. Mọi đặc trưng tại thời điểm $t$ chỉ được tính từ lịch sử $[t - W, t]$ đúng như vận hành thời gian thực.
6. **Kiểm thử tự động chống rò rỉ dữ liệu:** Viết unit test xác minh tập giao `sequence_id` (và `subject_id` nếu có) giữa Train, Validation và Test bằng rỗng (`∅`), và kiểm tra không có cửa sổ nào vắt ngang hai chuỗi.
