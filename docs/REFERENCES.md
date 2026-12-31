# TÀI LIỆU VÀ NGUỒN THAM KHẢO CHÍNH THỨC — FALLGUARD AI

Danh mục tài liệu kỹ thuật, bài báo khoa học, bộ dữ liệu và nguồn công cụ đã đối chiếu cho dự án **FallGuard AI** (cập nhật đồng bộ tại **Bước 01.2B**).

- **Ngày truy cập và đối chiếu thực tế:** 31/12/2026

---

## 1. AI, Computer Vision và Theo dõi đối tượng

### 1.1. Ultralytics YOLOv8-Pose & Lưu ý diễn giải thông số
1. **Ultralytics YOLOv8 Models & Pose Estimation Documentation**
   - **Đường dẫn chính thức:** `https://docs.ultralytics.com/tasks/pose/` và `https://docs.ultralytics.com/models/yolov8/`
   - **Trạng thái xác minh:** `VERIFIED` (31/12/2026).
   - **Thông số chính thức của `yolov8n-pose` (COCO-Pose Benchmark):**
     - Kích thước đầu vào (`imgsz`): `640`
     - Số điểm khớp: `17 COCO keypoints`
     - Độ chính xác **Pose Estimation trên COCO-Pose**: `mAP_pose (50-95) = 49.7`, `mAP_pose (50) = 79.7`
     - Quy mô mô hình: `3.3M` tham số, `9.2B` FLOPs
     - Tốc độ tham chiếu từ bảng Ultralytics: `CPU ONNX ~131.8 ms` *(đo trên phần cứng benchmark tham chiếu của Ultralytics với định dạng ONNX; tốc độ thực tế trên PyTorch CPU laptop Intel Core i7-1355U có thể khác biệt đáng kể và bắt buộc phải benchmark cục bộ ở Phase 1.6)*.
   - **Cảnh báo kỹ thuật bắt buộc:** **Tuyệt đối không nhầm lẫn `mAP_pose` của bài toán ước lượng điểm khớp (Pose Estimation) trên COCO với `F1-score`, `Precision` hay `Recall` của bài toán phát hiện té ngã (Fall Detection).**

2. **Ultralytics Multi-Object Tracking (`model.track`, `persist=True`, `ByteTrack`) & Kiểm soát Auto-Install**
   - **Đường dẫn chính thức:** `https://docs.ultralytics.com/modes/track/` và `https://docs.ultralytics.com/usage/cfg/`
   - **Trạng thái xác minh:** `VERIFIED` (31/12/2026).
   - **Nội dung tham khảo:**
     - Sử dụng `model.track(frame, persist=True, tracker="bytetrack.yaml")` để thực hiện suy luận Pose + Tracking trong **1 lần suy luận duy nhất mỗi khung hình**.
     - Các phiên bản Ultralytics trước đây từng yêu cầu `lap` hoặc `lapx` (kèm cơ chế `check_requirements` tự gọi `pip install` nếu thiếu). Tuy nhiên, qua kiểm tra mã nguồn trực tiếp phiên bản **`ultralytics==8.4.268`** cài ở Phase 1.1 (`trackers/utils/matching.py`, `utils/ops.py`), phiên bản này sử dụng bộ giải tuyến tính thuần NumPy tích hợp sẵn (`ultralytics.utils.ops.linear_sum_assignment`) nên hiện chưa cần `lap`/`lapx`. Không khái quát cho mọi phiên bản Ultralytics: vẫn giữ `YOLO_AUTOINSTALL=False`, kiểm chứng toàn bộ ByteTrack ở Phase 1.4 và kiểm tra lại nếu thay đổi phiên bản Ultralytics.
     - Biến `YOLO_CONFIG_DIR` dùng để định hướng thư mục cấu hình/cache của Ultralytics vào phạm vi workspace (`.cache/ultralytics`).

3. **Ultralytics Licensing (GNU AGPL-3.0 & Enterprise License)**
   - **Đường dẫn chính thức:** `https://www.ultralytics.com/license`, `https://docs.ultralytics.com/help/FAQ/` và `https://github.com/ultralytics/ultralytics/blob/main/LICENSE`
   - **Trạng thái xác minh:** `VERIFIED` (31/12/2026).
   - **Nội dung tham khảo:** Toàn bộ thư viện `ultralytics`, các trọng số tiền huấn luyện (như `yolov8n-pose.pt`, GitHub Releases `ultralytics/assets` tag `v8.4.0`) và sản phẩm dẫn xuất mã nguồn mở chịu điều chỉnh của **GNU AGPL-3.0** (hoặc Enterprise License). Là căn cứ để FallGuard AI áp dụng `AGPL-3.0-only` cho mã nguồn dự án từ Bước 01.2B.

4. **ByteTrack Foundational Paper (ECCV 2022)**
   - **Trích dẫn:** Yifu Zhang, Peize Sun, Yi Jiang, Dongdong Yu, Fucheng Weng, Zehuan Yuan, Ping Luo, Wenyu Liu, Xinggang Wang, *"ByteTrack: Multi-Object Tracking by Associating Every Detection Box"*, ECCV 2022 (`https://arxiv.org/abs/2110.06864`, mã nguồn gốc MIT: `https://github.com/ifzhang/ByteTrack`).
   - **Trạng thái xác minh:** `VERIFIED` (31/12/2026).
   - **Nội dung tham khảo:** Cơ chế ghép nối 2 giai đoạn giúp cải thiện độ bền theo dõi khi detection có điểm tin cậy thấp, nhưng vẫn có khả năng xảy ra `ID switch` / `ID reuse` khi che khuất nặng.

5. **PyTorch & Torchvision Official Documentation (CPU Wheels & Python 3.12)**
   - **Đường dẫn chính thức:** `https://pytorch.org/get-started/locally/` và `https://pytorch.org/docs/stable/index.html`
   - **Trạng thái xác minh:** `VERIFIED` (31/12/2026).
   - **Nội dung tham khảo:** Tương thích Python 3.12, nguồn cài wheel CPU chính thức (`https://download.pytorch.org/whl/cpu`) đồng bộ cặp `torch` + `torchvision`, và làm rõ wheel PyTorch CUDA mang kèm runtime riêng (việc thiếu `nvcc` cục bộ không tự động nghĩa là PyTorch không thể dùng GPU).

6. **OpenCV & Scikit-learn Official Documentation**
   - **Đường dẫn chính thức:** `https://docs.opencv.org/` và `https://scikit-learn.org/stable/`
   - **Trạng thái xác minh:** `VERIFIED` (31/12/2026).
   - **Nội dung tham khảo:** Đọc luồng MP4/webcam, lấy timestamp video (`CAP_PROP_POS_MSEC`), `Pipeline`, `GroupKFold`, `StratifiedGroupKFold`, `RandomForestClassifier`, `SVC`.

---

## 2. Bộ dữ liệu phát hiện té ngã (Tách bạch Đã xác minh vs Chưa xác minh)

7. **UR Fall Detection Dataset (URFD) — University of Rzeszów**
   - **Đường dẫn chính thức:** `https://fenix.ur.edu.pl/mkepski/ds/uf.html`
   - **Bài báo gốc:** Bogdan Kwolek, Michal Kepski, *"Human fall detection on embedded platform using depth maps and wireless accelerometer"*, Computer Methods and Programs in Biomedicine, Vol. 117, Issue 3, Dec 2014, pp. 489–501.
   - **Trạng thái `VERIFIED` (31/12/2026):** 70 chuỗi (30 Fall, 40 ADL); Camera 0 (song song sàn) có cả Fall và ADL, Camera 1 (trần) chỉ có Fall; giấy phép **CC BY-NC-SA 4.0**; cảm biến ghi độc lập và đồng bộ theo mốc thời gian gần nhất (ms); có các tệp CSV trích xuất từ depth `urfall-cam0-falls.csv` và `urfall-cam0-adls.csv` chứa nhãn tư thế rời rạc (`-1`, `0`, `1`).
   - **Trạng thái `UNVERIFIED` (chưa tải trong Phase 0.1, cần xác minh trực tiếp ở Phase 3):** Khả năng tải thành công đủ 70 liên kết `cam0-rgb.zip` hiện tại; tổng dung lượng byte chính xác của nhánh RGB Camera 0; độ khớp tuyệt đối từng khung hình khi ánh xạ nhãn depth CSV sang ảnh RGB; và danh sách đầy đủ `subject_id` (không giả định có `subject_id`).

8. **UP-Fall Detection Dataset — Universidad Panamericana**
   - **Đường dẫn chính thức:** `https://sites.google.com/up.edu.mx/har-up`
   - **Bài báo gốc:** Lourdes Martínez-Villaseñor, Hiram Ponce, Jorge Brieva, Ernesto Moya-Albor, José Núñez-Martínez, Carlos Peñafort-Asturiano, *"UP-Fall Detection Dataset: A Multimodal Approach"*, *Sensors* 2019, 19(9), 1988 (`https://doi.org/10.3390/s19091988`).
   - **Trạng thái `VERIFIED` (từ bài báo gốc *Sensors* 2019, 31/12/2026):** 17 tình nguyện viên (9 nam, 8 nữ, 18–24 tuổi) có `subject_id`, 11 hoạt động (6 ADL, 5 Fall) × 3 lượt, 2 camera RGB `640×480` ~`18 Hz`, tổng quy mô thô đa phương thức công bố `>850 GB` (tập hợp nhất sau đồng bộ khoảng `~812 GB`, tập đặc trưng trích xuất thêm khoảng `~171 GB`), công bố cho nghiên cứu học thuật yêu cầu trích dẫn.
   - **Trạng thái `UNVERIFIED` (chưa tải ở Phase 0.1):** Dung lượng chính xác của từng gói nhỏ chỉ chứa ảnh RGB theo từng subject/camera và tính khả dụng hiện thời của từng liên kết tải trực tiếp.

9. **Le2i Fall Detection Dataset (Tham khảo phụ — Không ưu tiên)**
   - **Bài báo gốc:** I. Charfi, J. Mitéran, J. Dubois, M. Atri, R. Tourki, *"Optimised spatio-temporal descriptors for real-time fall detection: comparison of SVM and Adaboost based classification"*, Journal of Electronic Imaging, Vol. 22, Issue 4, Oct 2013.
   - **Trạng thái xác minh:** `PARTIAL` / **`UNVERIFIED` giấy phép phân phối** (trang lưu trữ gốc `le2i.cnrs.fr` không ổn định; các bản mirror cộng đồng thiếu điều khoản bản quyền rõ ràng).

---

## 3. Backend, Frontend, Cảnh báo và Chất lượng mã nguồn

10. **FastAPI Official Documentation (REST API, WebSocket & Testing)**
    - **Đường dẫn chính thức:** `https://fastapi.tiangolo.com/`
    - **Trạng thái xác minh:** `VERIFIED` (31/12/2026).
11. **SQLite WAL Mode & Durability Documentation**
    - **Đường dẫn chính thức:** `https://www.sqlite.org/wal.html`
    - **Trạng thái xác minh:** `VERIFIED` (31/12/2026) — Cơ sở bổ sung loại trừ tệp phụ `-wal`, `-shm`, `-journal` vào `.gitignore`.
12. **Telegram Bot API Official Documentation**
    - **Đường dẫn chính thức:** `https://core.telegram.org/bots/api`
    - **Trạng thái xác minh:** `VERIFIED` (31/12/2026).
13. **React, TypeScript, Vite, Ruff & Pytest Official Documentation**
    - **Đường dẫn chính thức:** `https://react.dev/`, `https://www.typescriptlang.org/docs/`, `https://vite.dev/`, `https://docs.astral.sh/ruff/`, `https://docs.pytest.org/`
    - **Trạng thái xác minh:** `VERIFIED` (31/12/2026).

---

## 4. Công cụ IDE, Giấy phép & Quy chuẩn Git

14. **Open VSX Registry & Extension Compatibility (BasedPyright, Ruff, SQLite Viewer)**
    - **Đường dẫn chính thức:** `https://open-vsx.org/`, `https://open-vsx.org/extension/detachhead/basedpyright`, `https://open-vsx.org/extension/charliermarsh/ruff`, `https://open-vsx.org/extension/qwtel/sqlite-viewer`
    - **Trạng thái xác minh:** `VERIFIED` (31/12/2026) — Xác nhận lý do thay `Pylance` (độc quyền VS Code) bằng `BasedPyright` (MIT, Open VSX) trên Antigravity IDE.
15. **Conventional Commits Specification**
    - **Đường dẫn chính thức:** `https://www.conventionalcommits.org/`
    - **Trạng thái xác minh:** `VERIFIED` (31/12/2026).
16. **GNU Affero General Public License v3.0 (FSF, OSI & SPDX)**
    - **Đường dẫn chính thức:** `https://www.gnu.org/licenses/agpl-3.0.txt`, `https://opensource.org/license/agpl-3-0`, `https://spdx.org/licenses/AGPL-3.0-only.html` và GitHub Licenses API `https://api.github.com/licenses/agpl-3.0`
    - **Trạng thái xác minh:** `VERIFIED` (31/12/2026) — Đã xác minh định danh `AGPL-3.0-only` và nghĩa vụ Điều 13 (Remote Network Interaction). Lưu ý kỹ thuật: khi truy cập trực tiếp `gnu.org/licenses/agpl-3.0.txt` bằng client tự động (`python-requests`) gặp HTTP `403`, nên bản toàn văn tiếng Anh trong tệp `LICENSE` được tải trực tiếp từ GitHub Licenses API (`https://api.github.com/licenses/agpl-3.0`, 34.523 byte, 661 dòng) và đối chiếu trùng khớp byte-for-byte với bản `LICENSE` đi kèm gói `ultralytics-platform`/`ultralytics-thop` cùng đối chiếu nội dung với `ultralytics`.
