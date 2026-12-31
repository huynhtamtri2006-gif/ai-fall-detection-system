# THEO DÕI TIẾN ĐỘ DỰ ÁN — FALLGUARD AI (`progress.md`)

- **Cập nhật lần cuối:** 31/12/2026
- **Workspace:** `<PROJECT_ROOT>` (thư mục gốc độc lập của dự án `ai-fall-detection-system`)
- **Repository GitHub:** `https://github.com/huynhtamtri2006-gif/ai-fall-detection-system` (Chế độ: `Public` — theo xác nhận của người dùng)
- **Nhánh chính:** `main`
- **Giai đoạn hiện tại:** `Bước 00.3 — Phê duyệt Commit, Push và Xác minh Checkpoint GitHub đầu tiên`
- **Trạng thái tại thời điểm tạo checkpoint:** `Đã được người dùng phê duyệt — Sẵn sàng thực hiện commit đầu tiên cho 15 tệp tài liệu/cấu hình nền` *(**Phase 1.1 CHƯA bắt đầu**; trạng thái commit hash và đồng bộ push được xác minh trực tiếp bằng Git sau khi chạy lệnh và ghi nhận trong báo cáo nghiệm thu Bước 00.3)*

---

## 1. Trạng thái các giai đoạn

| Giai đoạn | Nội dung chính | Trạng thái tại thời điểm tạo checkpoint |
| :--- | :--- | :---: |
| **Phase 0** | Khởi tạo, kiểm tra môi trường chế độ đọc, kiểm kê công cụ, nghiên cứu và tạo 15 tệp nền | `COMPLETED` |
| **Phase 0.1** | Review độc lập và hoàn thiện toàn bộ 15 tệp tài liệu/cấu hình | `COMPLETED` |
| **Bước 00.2** | Hiệu chỉnh F1-score, Notification Latency, rà soát portable/quyền riêng tư, khởi tạo Git cục bộ & stage 15 tệp | `COMPLETED` |
| **Bước 00.3** | Thiết lập Git identity cục bộ, thực hiện commit & push checkpoint tài liệu đầu tiên | `APPROVED — Đang thực thi tạo checkpoint` |
| **Phase 1.1** | Thiết lập môi trường Python `.venv` độc lập và dependency AI (CPU-first) | `NOT STARTED` |

---

## 2. Xác nhận cấu hình và phạm vi Bước 00.3

- **Chế độ Repository:** `Public` (theo xác nhận chính thức của người dùng; không thay đổi chế độ visibility và không tạo repository mới).
- **Cấu hình Git identity (chỉ cấp Local Repository `--local`, không sửa Git global):**
  - Tên tác giả (`user.name`): `Huỳnh Tâm Trí`
  - Email tác giả (`user.email`): sử dụng địa chỉ **GitHub noreply** đã được người dùng xác minh (không dùng email cá nhân).
- **Quyết định giấy phép tại checkpoint đầu tiên:** **Chưa tạo tệp `LICENSE`.** Checkpoint này chỉ công khai bộ tài liệu thiết kế và cấu hình mẫu (chưa công khai mã nguồn ứng dụng, model weights hay dataset). Kế hoạch rà soát giấy phép (`AGPL-3.0` đối với Ultralytics và từng dependency/dataset liên quan) vẫn giữ nguyên trước khi công khai mã nguồn ứng dụng.
- **Commit message chính thức:** `docs: hoàn thiện đặc tả và kiến trúc dự án FallGuard AI`

---

## 3. Kết quả kiểm tra trước commit

- **Thư mục gốc Git & nhánh:** Đúng workspace FallGuard AI, nhánh `main`, `0` commit trước khi tạo checkpoint (`PASS`).
- **Remote `origin`:** Đúng `https://github.com/huynhtamtri2006-gif/ai-fall-detection-system.git`; kiểm tra `git ls-remote origin` xác nhận remote trống (`0` refs, chưa có lịch sử xung đột) (`PASS`).
- **Kiểm tra bảo mật & quyền riêng tư trên 15 tệp staged:** `0` secrets, `0` token, `0` email cá nhân, `0` đường dẫn chứa thông tin máy cá nhân; `.gitignore` bảo vệ đầy đủ `.env`, `.venv`, `.cache/`, `data/`, SQLite `-wal`/`-shm`/`-journal`, datasets, model weights, video/ảnh và logs; `.env.example` giữ đủ 6 cấu hình mặc định an toàn (`CAMERA_AUTOSTART=false`, `AI_DEVICE=cpu`, `TELEGRAM_ENABLED=false`, `TELEGRAM_SEND_SNAPSHOT=false`, `SAVE_RAW_VIDEO=false`, `SAVE_EVENT_SNAPSHOT=false`) (`PASS`).
- **Kiểm tra chất lượng staging (`git diff --cached --check`):** Thoát mã `0`, không lỗi khoảng trắng thừa hay xung đột (`PASS`).
- **Cách ly hệ thống & dự án khác:** Không tác động tới **TIỆM NGÀY XƯA**, **AI LOCAL**, Git global config, Python/Miniconda/Ollama/Node.js/`PATH` hay cấu hình hệ thống Windows (`PASS`).

---

## 4. Danh sách 15 tệp được phép commit

1. `.env.example`
2. `.gitignore`
3. `AGENTS.md`
4. `README.md`
5. `progress.md`
6. `docs/ARCHITECTURE.md`
7. `docs/DATASET.md`
8. `docs/ENVIRONMENT.md`
9. `docs/EVALUATION.md`
10. `docs/GITHUB_PLAN.md`
11. `docs/PROJECT_SPEC.md`
12. `docs/REFERENCES.md`
13. `docs/ROADMAP.md`
14. `docs/SECURITY_PRIVACY.md`
15. `docs/TOOLING.md`

---

## 5. Hướng dẫn xác minh trạng thái đồng bộ bằng Git và tiếp tục dự án

Để xác minh độc lập trạng thái đồng bộ giữa cục bộ và GitHub sau khi thực hiện commit và push (không cần sửa thêm tệp làm bẩn working tree):

```powershell
git status -sb
git branch -vv
git log -1 --oneline
git rev-parse HEAD
git ls-remote origin refs/heads/main
```

Tiêu chí đồng bộ hợp lệ: `git rev-parse HEAD` trùng khớp hoàn toàn với hash của `refs/heads/main` trên `origin` và `git status -sb` không còn tệp chưa commit.

**Bước tiếp theo đề xuất (chỉ thực hiện sau khi có phê duyệt mới của người dùng):**
`Phase 1.1 — Thiết lập môi trường Python độc lập và dependency AI theo hướng CPU-first.`
