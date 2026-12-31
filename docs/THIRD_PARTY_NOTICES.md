# THÔNG BÁO THÀNH PHẦN BÊN THỨ BA VÀ TÀI SẢN MÔ HÌNH — FALLGUARD AI

*(Cập nhật tại Bước 01.2B — Ghi nhận minh bạch các thư viện, trọng số mô hình và nguồn dữ liệu liên quan trong môi trường Python 3.12.10 CPU-first của FallGuard AI)*

---

## 1. Phạm vi áp dụng giấy phép của FallGuard AI

- **Mã nguồn dự án FallGuard AI** (tác giả: **Huỳnh Tâm Trí**) được phát hành theo giấy phép **GNU Affero General Public License v3.0** với định danh SPDX **`AGPL-3.0-only`** (toàn văn pháp lý tiếng Anh tại [LICENSE](../LICENSE)).
- Giấy phép `AGPL-3.0-only` **chỉ áp dụng cho mã nguồn do tác giả FallGuard AI biên soạn** và không áp dụng hồi tố cho bất kỳ dự án độc lập nào khác, cũng không thay đổi giấy phép gốc của các thư viện, trọng số mô hình, ảnh kiểm thử hay bộ dữ liệu bên thứ ba.
- **Tuyên bố miễn trừ trách nhiệm:** FallGuard AI là **nguyên mẫu nghiên cứu (Research Prototype)** phục vụ học tập, thực nghiệm AI Engineering và portfolio; **không phải thiết bị y tế**, không phải hệ thống an toàn đã được chứng nhận và không thay thế sự giám sát trực tiếp của con người.

---

## 2. Các thư viện trực tiếp (Direct Dependencies — 8 gói)

Thông tin phiên bản và giấy phép dưới đây được đối chiếu trực tiếp từ metadata gói (`importlib.metadata` và tệp giấy phép trong `*.dist-info/`) cài đặt thực tế trong môi trường `.venv` của dự án (Python `3.12.10`, Windows CPU-first):

| Thành phần | Phiên bản thực tế | Giấy phép (Metadata / Tệp LICENSE) | Nguồn chính thức | Vai trò trong dự án | Nghĩa vụ & Lưu ý khi phân phối |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **ultralytics** | `8.4.268` | `AGPL-3.0` (classifier: `AGPLv3+`; hoặc Enterprise License) | `https://github.com/ultralytics/ultralytics` (`https://www.ultralytics.com/license`) | Suy luận Pose Estimation (`YOLOv8n-Pose`) và nền tảng Tracking (`ByteTrack`, kiểm chứng đầy đủ tại Phase 1.4) | Copyleft mạnh. Tích hợp vào mã nguồn công khai hoặc dịch vụ mạng phải tuân thủ AGPL-3.0 (kể cả Section 13 khi tương tác qua mạng) trừ khi có Enterprise License. |
| **torch** | `2.16.0+cpu` | `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib` | `https://pytorch.org` (`https://github.com/pytorch/pytorch`) | Khung tính toán tensor và thực thi suy luận mô hình AI trên CPU | Tương thích AGPL-3.0. Không phân phối lại wheel trong Git repo; giữ thông báo bản quyền nếu đóng gói phân phối lại. |
| **torchvision** | `0.29.2+cpu` | `BSD-3-Clause` (metadata: `BSD`) | `https://github.com/pytorch/vision` | Phép toán thị giác máy tính phụ trợ đồng bộ với PyTorch CPU | Tương thích AGPL-3.0. Giữ thông báo bản quyền `BSD-3-Clause` nếu phân phối lại. |
| **opencv-python** | `5.1.0.95` | Wrapper `opencv-python`: `MIT`; thư viện OpenCV nhị phân đi kèm: `Apache-2.0` (kèm `LICENSE-3RD-PARTY.txt`) | `https://github.com/opencv/opencv-python` (`https://opencv.org`) | Xử lý ảnh, đọc khung hình và vẽ minh họa bounding box/skeleton | Tương thích AGPL-3.0. Lưu ý phân biệt giấy phép `MIT` của wrapper và `Apache-2.0` + danh sách bên thứ ba của OpenCV khi đóng gói nhị phân. |
| **numpy** | `2.5.5` | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` | `https://numpy.org` (`https://github.com/numpy/numpy`) | Tính toán mảng số học, xử lý tọa độ keypoints và kiểm thử ảnh giả lập | Tương thích AGPL-3.0. Giữ thông báo bản quyền nếu phân phối lại. |
| **PyYAML** | `6.0.5` | `MIT` | `https://pyyaml.org/` (`https://github.com/yaml/pyyaml`) | Đọc tệp cấu hình dự án an toàn (`yaml.safe_load`) | Tương thích AGPL-3.0. Giữ thông báo bản quyền MIT nếu phân phối lại. |
| **pytest** *(dev)* | `9.2.0` | `MIT` | `https://docs.pytest.org/` (`https://github.com/pytest-dev/pytest`) | Công cụ chạy bộ kiểm thử cấu hình, đơn vị và tích hợp | Chỉ dùng trong phát triển/kiểm thử; tương thích AGPL-3.0. |
| **ruff** *(dev)* | `0.17.8` | `MIT` | `https://docs.astral.sh/ruff/` (`https://github.com/astral-sh/ruff`) | Công cụ kiểm tra lint và định dạng mã Python | Chỉ dùng trong phát triển/kiểm thử; tương thích AGPL-3.0. |

---

## 3. Các thư viện bắc cầu và công cụ môi trường (30 gói trong `.venv`)

### 3.1. Nhóm bắc cầu trọng yếu cần theo dõi bản quyền

| Thành phần | Phiên bản thực tế | Giấy phép (Metadata thực tế) | Nguồn chính thức | Vai trò (Phụ thuộc từ) | Lưu ý tuân thủ |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **ultralytics-platform** | `0.2.28` | `AGPL-3.0-only` | `https://github.com/ultralytics/sdk` | Phụ thuộc bắc cầu của `ultralytics` | Cùng hệ sinh thái AGPL-3.0 của Ultralytics. |
| **ultralytics-thop** | `2.2.7` | `AGPL-3.0` (classifier: `AGPLv3+`) | `https://github.com/ultralytics/thop` | Tính toán FLOPs mô hình (phụ thuộc của `ultralytics`) | Cùng hệ sinh thái AGPL-3.0 của Ultralytics. |
| **certifi** | `2026.11.20` | `MPL-2.0` | `https://github.com/certifi/python-certifi` | Kho chứng chỉ CA gốc (phụ thuộc của `requests`) | Giấy phép copyleft mức tệp (`MPL-2.0`); tương thích khi dùng làm phụ thuộc chuẩn trong dự án AGPL-3.0 (không sửa đổi mã nguồn `certifi`). |
| **requests** | `2.34.2` | `Apache-2.0` (kèm tệp `NOTICE`) | `https://github.com/psf/requests` | Giao tiếp HTTP (phụ thuộc của `ultralytics`) | Bảo tồn tệp `NOTICE` nếu phân phối lại nhị phân/gói tích hợp. |
| **pillow** | `13.0.0` | `MIT-CMU` | `https://github.com/python-pillow/Pillow` | Xử lý hình ảnh (phụ thuộc của `torchvision` & `ultralytics`) | Tương thích AGPL-3.0; giữ thông báo bản quyền PIL/Pillow khi phân phối lại. |
| **httpx2** | `2.18.4` | `BSD-3-Clause AND MIT` | `https://github.com/pydantic/httpx2` | HTTP client (phụ thuộc của `ultralytics-platform`) | Tương thích AGPL-3.0. |
| **httpcore2** | `2.18.4` | `BSD-3-Clause` | `https://github.com/pydantic/httpx2` | Lớp truyền tải HTTP lõi của `httpx2` | Tương thích AGPL-3.0. |
| **nvidia-ml-py** | `13.620.70` | `BSD` (NVIDIA Corporation) | `https://forums.developer.nvidia.com` | Truy vấn thông tin thiết bị (phụ thuộc của `ultralytics-platform`, không bật GPU trong cấu hình CPU-first) | Tương thích AGPL-3.0. Không có tệp `LICENSE` riêng trong `.dist-info`, ghi nhận theo metadata gói. |
| **psutil** | `7.2.2` | `BSD-3-Clause` | `https://github.com/giampaolo/psutil` | Giám sát tài nguyên tiến trình (phụ thuộc của `ultralytics`) | Tương thích AGPL-3.0. |
| **sympy** | `1.14.0` | `BSD` | `https://github.com/sympy/sympy` | Tính toán ký hiệu (phụ thuộc của `torch`) | Tương thích AGPL-3.0. |
| **networkx** | `3.7` | `BSD-3-Clause` | `https://github.com/networkx/networkx` | Đồ thị tính toán (phụ thuộc của `torch`) | Tương thích AGPL-3.0. |
| **Jinja2** | `3.1.6` | `BSD-3-Clause` (classifier: `BSD License`) | `https://jinja.palletsprojects.com/` | Template nội bộ (phụ thuộc của `torch`) | Tương thích AGPL-3.0. |
| **fsspec** | `2026.9.0` | `BSD-3-Clause` | `https://github.com/fsspec/filesystem_spec` | Giao diện hệ thống tệp (phụ thuộc của `torch`) | Tương thích AGPL-3.0. |

### 3.2. Các gói bắc cầu và công cụ nền còn lại (17 gói)

| Thành phần | Phiên bản | Giấy phép | Nguồn chính thức |
| :--- | :---: | :--- | :--- |
| `anyio` | `4.17.0` | `MIT` | `https://github.com/agronholm/anyio` |
| `charset-normalizer` | `3.5.3` | `MIT` | `https://github.com/jawah/charset_normalizer` |
| `colorama` | `0.4.6` | `BSD-3-Clause` (`BSD License`) | `https://github.com/tartley/colorama` |
| `filelock` | `4.6.1` | `MIT` | `https://github.com/tox-dev/filelock` |
| `h11` | `0.16.0` | `MIT` | `https://github.com/python-hyper/h11` |
| `idna` | `3.22` | `BSD-3-Clause` | `https://github.com/kjd/idna` |
| `iniconfig` | `2.3.1` | `MIT` | `https://github.com/pytest-dev/iniconfig` |
| `MarkupSafe` | `3.0.3` | `BSD-3-Clause` | `https://github.com/pallets/markupsafe/` |
| `mpmath` | `1.3.0` | `BSD` | `https://github.com/fredrik-johansson/mpmath` |
| `packaging` | `26.4` | `Apache-2.0 OR BSD-2-Clause` | `https://github.com/pypa/packaging` |
| `pip` | `25.0.1` | `MIT` | `https://github.com/pypa/pip` |
| `pluggy` | `1.7.0` | `MIT` | `https://github.com/pytest-dev/pluggy` |
| `Pygments` | `2.21.1` | `BSD-2-Clause` | `https://github.com/pygments/pygments` |
| `setuptools` | `78.1.0` | `MIT` | `https://github.com/pypa/setuptools` |
| `truststore` | `0.10.5` | `MIT` | `https://github.com/sethmlarson/truststore` |
| `typing_extensions` | `4.16.0` | `PSF-2.0` | `https://github.com/python/typing_extensions` |
| `urllib3` | `2.8.1` | `MIT` | `https://github.com/urllib3/urllib3` |

### 3.3. Thông báo bản quyền bên thứ ba được bảo tồn (Tóm lược tiêu biểu)

Repository FallGuard AI **không** đóng gói hay phân phối lại mã nguồn/wheel của các thư viện trên (chỉ khai báo phiên bản trong `requirements*.txt` và `pyproject.toml`). Để minh bạch ghi nhận bản quyền theo điều khoản các gói trực tiếp và trọng yếu:

```text
- Ultralytics YOLO (ultralytics, ultralytics-platform, ultralytics-thop):
  GNU Affero General Public License v3.0 (https://www.ultralytics.com/license)
- PyTorch (torch):
  Copyright (c) 2016- Facebook, Inc (Adam Paszke), Copyright (c) 2014- Facebook, Inc (Soumith Chintala),
  and PyTorch Contributors (BSD-3-Clause & bundled third-party licenses)
- Torchvision:
  Copyright (c) Soumith Chintala 2016, BSD 3-Clause License
- opencv-python / OpenCV:
  opencv-python wrapper: Copyright (c) Olli-Pekka Heinisuo (MIT License);
  OpenCV library: Apache License 2.0 (see OpenCV LICENSE & LICENSE-3RD-PARTY.txt)
- NumPy:
  Copyright (c) 2005-2025, NumPy Developers (BSD-3-Clause & bundled licenses)
- PyYAML:
  Copyright (c) 2017-2021 Ingy döt Net; Copyright (c) 2006-2016 Kirill Simonov (MIT License)
- Pillow (PIL fork):
  Copyright (c) 1997-2011 Secret Labs AB; Copyright (c) 1995-2011 Fredrik Lundh and contributors (MIT-CMU)
- Requests (NOTICE):
  Requests — Copyright 2019 Kenneth Reitz (Apache License 2.0)
- Pytest:
  Copyright (c) 2004 Holger Krekel and others (MIT License)
- Ruff:
  Copyright (c) 2022 Charles Marsh; Copyright (c) 2025-2026 Astral Software Inc.; Copyright (c) 2026 OpenAI (MIT License)
```

---

## 4. Trọng số mô hình (`yolov8n-pose.pt`)

Repository GitHub **KHÔNG** phân phối tệp trọng số `.pt` (đã loại trừ bằng `.gitignore`). Người dùng tự tải trực tiếp từ nguồn phát hành chính thức của Ultralytics:

- **Tên tệp:** `yolov8n-pose.pt`
- **Đường dẫn cục bộ trong dự án:** `models/yolov8n-pose.pt`
- **Nguồn phát hành chính thức:** GitHub Releases của Ultralytics (`ultralytics/assets`)
- **Release tag:** `v8.4.0` (phát hành ngày `2026-01-13T22:56:46Z`)
- **URL tải chính thức:** `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-pose.pt`
- **Dung lượng xác minh:** `6,832,633 bytes` (`6.52 MB`)
- **SHA-256 đã xác minh tại Phase 1.2 (khớp `digest` chính thức từ GitHub Releases API):**
  ```text
  c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212
  ```
- **Giấy phép mô hình:** **GNU AGPL-3.0** (hoặc Ultralytics Enterprise License — xem `https://www.ultralytics.com/license`). Theo tuyên bố cấp phép chính thức của Ultralytics, các trọng số YOLO và sản phẩm dẫn xuất sử dụng khung Ultralytics dưới dạng mã nguồn mở chịu sự điều chỉnh của AGPL-3.0.

### Hướng dẫn tải lại và kiểm tra toàn vẹn cục bộ

Tại thư mục gốc `<PROJECT_ROOT>` (sau khi đã cài `.venv` theo [docs/ENVIRONMENT.md](ENVIRONMENT.md)):

```powershell
New-Item -ItemType Directory -Force -Path models | Out-Null
Invoke-WebRequest -Uri "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-pose.pt" -OutFile "models\yolov8n-pose.pt"
Get-FileHash -Algorithm SHA256 "models\yolov8n-pose.pt"
```

Chỉ sử dụng tệp trọng số sau khi xác nhận giá trị `Hash` khớp chính xác `c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212`.

---

## 5. Bộ dữ liệu và Ảnh kiểm thử

- **Ảnh kiểm thử tĩnh Test B (`bus.jpg`):** Sử dụng trực tiếp ảnh kiểm thử đi kèm trong gói `ultralytics` đã cài cục bộ (`.venv`), **không** sao chép hoặc đẩy lên repository GitHub. Ảnh kết quả vẽ minh họa `results/tmp/smoke_test_pose_bus.jpg` nằm trong thư mục bị `.gitignore` loại trừ.
- **Bộ dữ liệu nghiên cứu dự kiến cho Phase 3 (chưa tải, không phân phối trong Git repo):**
  - **UR Fall Detection Dataset (URFD):** Giấy phép **CC BY-NC-SA 4.0** (phi thương mại, yêu cầu ghi công và chia sẻ tương tự — xem [docs/DATASET.md](DATASET.md)).
  - **UP-Fall Detection Dataset:** Phát hành cho mục đích nghiên cứu học thuật, yêu cầu trích dẫn bài báo gốc (*Sensors* 2019).
- **Lưu ý ranh giới bản quyền:** Không áp dụng `AGPL-3.0-only` lên dữ liệu hoặc ảnh bên thứ ba.

---

## 6. Đánh giá nghĩa vụ tuân thủ hiện tại và Các hạng mục cần theo dõi ở giai đoạn sau

> **Cảnh báo minh bạch:** Việc tạo tệp `LICENSE` và tài liệu `docs/THIRD_PARTY_NOTICES.md` **không tự động bảo đảm tuân thủ pháp lý toàn diện** cho mọi hình thức đóng gói hoặc triển khai trong tương lai. Tài liệu này là ghi nhận kỹ thuật từ nguồn chính thức và metadata gói, không thay thế tư vấn pháp lý chuyên nghiệp.

1. **Phạm vi Checkpoint 03 (hiện tại):** Repository chỉ công khai mã nguồn FallGuard AI (`configs/default.yaml`, `scripts/smoke_test_pose.py`, `tests/test_smoke_test_pose.py`), cấu hình và tài liệu thiết kế dưới giấy phép `AGPL-3.0-only`; **không** phân phối nhị phân thư viện bên thứ ba, **không** phân phối trọng số mô hình, **không** phân phối ảnh mẫu hay dataset, và **chưa** vận hành máy chủ mạng/giao diện web công khai. Không phát hiện xung đột giấy phép cản trở việc công bố mã nguồn hiện tại.
2. **Nghĩa vụ cần tiếp tục xử lý khi phát triển Phase 5–7:**
   - **AGPL-3.0 Section 13 (Remote Network Interaction) & Section 5(d) (Appropriate Legal Notices):** Khi triển khai Backend FastAPI và Frontend Web Dashboard (Phase 5–6) có người dùng tương tác qua mạng, giao diện và dịch vụ phải hiển thị rõ thông báo bản quyền, giấy phép `AGPL-3.0-only` và cung cấp liên kết/phương thức cho phép người dùng tải toàn bộ mã nguồn tương ứng (*Corresponding Source*) miễn phí.
   - **Phân phối trọng số mô hình hoặc đóng gói ứng dụng (Docker/Binary):** Nếu ở giai đoạn sau có huấn luyện mô hình riêng hoặc phân phối gói đóng gói sẵn, **không** được chỉ dựa vào liên kết tải bên ngoài để kết luận đã tuân thủ; phải rà soát riêng nghĩa vụ phân phối mã nguồn huấn luyện, trọng số theo Ultralytics AGPL-3.0 và tính tương thích với điều khoản phi thương mại (`CC BY-NC-SA 4.0`) của bộ dữ liệu huấn luyện (nếu sử dụng UR Fall).
   - **Thay đổi dependency mới ở các phase tiếp theo:** Mỗi khi bổ sung thư viện mới (ví dụ `fastapi`, `scikit-learn`, `pandas`, React/npm packages ở Phase 3–6, hoặc nếu đổi phiên bản `ultralytics` phát sinh `lap`/`lapx`), phải cập nhật lại bảng đối chiếu giấy phép trong tài liệu này.
