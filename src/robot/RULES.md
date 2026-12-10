# Quy tắc Day 26 · K5 L3L4 · Track 4 · Nhánh Robot

Quy tắc chung nằm ở [../../RULES.md](../../RULES.md). Dưới đây là phần riêng của nhánh Robot.

## Bài cá nhân và kết quả thực nghiệm

- Sửa `robot_lab/solution.py` để làm các TODO. Có thể dùng script vẽ biểu đồ trên máy cá nhân. Giữ script đó ngoài commit nộp và ghi kết quả liên quan vào báo cáo.
- Không sửa `run_all.py`, `verify.py`, `../report_eval.py`, `tests/` hay các file "given": `robot_lab/world.py`, `experiments.py`, `extras.py`, `arm_bridge.py`, `robot_lab/sim/`. Không đổi lưới quét (`TAUS`, `MARGINS`, `ARM_SETTINGS`, `D_TAUS`, `G_EXEC`, `FAULT_RATE`), số seed hay quy tắc `choose`.
- Muốn thử thêm (ví dụ τ khác, tỉ lệ lỗi khác) thì gọi `robot_lab.experiments` trong một script riêng, ghi lệnh và số vào báo cáo, ghi rõ đó là thí nghiệm thêm.
- Ghi dự đoán bằng `run_all.py predict` trước khi chạy thí nghiệm. Không xoá hay viết lại `results.json` để đổi dự đoán.
- Chọn cấu hình trên seed tuning, báo số trên seed eval. Chạy lại một thí nghiệm sau khi đã xem kết quả eval thì phải ghi lý do trong báo cáo. `results/runs.csv` lưu thứ tự các lệnh.
- `verify.py` kiểm `results.json`, `results/*.csv` và `results/runs.csv` với nhau và với `solution.py` hiện tại (qua mã hash). Sửa `solution.py` sau khi có kết quả thì [chạy lại](SUBMISSION.md#chạy-lại-sau-khi-sửa-code). Khi chấm, coach chạy lại bài trong một bản sạch.
- `run_episode` chỉ dùng `ep.rng` và các hàm truyền vào, không dùng `np.random` toàn cục hay `random`, để `verify.py --rerun` ra cùng kết quả.
- Guard và policy chỉ được nhìn thứ một runtime thật nhìn thấy: `ep.perceived`, đích đã quan sát, chunk và tuổi quan sát. Không đọc `ep.obstacles`, đích thật hay `oracle` trong code của bạn. `experiments.judge` chạy lại đường đi trên thế giới thật và tự tính trạng thái, nên khai sai trạng thái sẽ bị phát hiện.

## Mô phỏng

- **2D** (`world.py`): một điểm đầu công cụ trong hình vuông đơn vị, vật cản tròn, chunk 8 bước chạy vòng hở, 50 Hz. Policy là `toy_vla` lấy mẫu có nhiễu và lỗi bơm vào; expert là bộ lập kế hoạch script an toàn.
- **Tay máy** (`arm_bridge.py`, `sim/`): MuJoCo, Franka Panda từ Menagerie, camera RGB-D nhìn từ trên, detector ngưỡng màu. "VLA" là kế hoạch của teacher script cộng nhiễu và lỗi.
- Không có policy vision-language-action thật, không có người thật, độ trễ không đo trên robot. Khi viết báo cáo, mô tả đúng như vậy và không suy kết quả ra robot thật.

## Dùng AI và trao đổi bài

Làm theo thông báo của Key Coach về phạm vi dùng AI và mức trao đổi được phép. Ghi phần hỗ trợ đã dùng vào mục "Ghi nhận hỗ trợ" của báo cáo. Bạn phải giải thích được mọi dòng trong `solution.py`.

## Nộp bài

Theo [SUBMISSION.md](SUBMISSION.md). Hạn mặc định **23:59 ngày 12/12/2026 (UTC+7)**, trừ khi Key Coach thông báo mốc khác. Không commit token, mật khẩu hay khoá API.
