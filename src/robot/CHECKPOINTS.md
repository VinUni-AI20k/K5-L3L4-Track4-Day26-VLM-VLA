# Checkpoint Day 26 · K5 L3L4 · Track 4 · Nhánh Robot (3 giờ)

Chạy mọi lệnh từ `src/robot/`, trong `.venv` của lab. Lệnh chi tiết ở [README](README.md).

## 0:00–0:10 · Cài đặt

- Tạo `.venv`, cài `requirements.txt`, chạy `python run_all.py fetch-models` (một lần, cần mạng).
- `python run_all.py check` in phiên bản Python, NumPy, trạng thái TODO và xác nhận import được các thư viện của TN C.
- `python -m pytest -q`: test TODO báo `NotImplementedError`, test bonus `skip`. Đó là trạng thái đúng của bản đề.

## 0:10–0:50 · Guard · TODO 1–4

- `python -m pytest -q -k "todo1_ or todo2 or todo3 or todo4"` PASS.
- Vẽ nháp được một chunk mà mọi waypoint đều ngoài vật cản nhưng đoạn nối giữa hai waypoint cắt qua vật cản. Đó là lý do TODO 3 kiểm theo đoạn quét.
- Giải thích được vì sao chunk sai hợp đồng trả **đúng** `["contract"]`, không thêm lý do khác.

## 0:50–1:30 · Bất định và vòng kín · TODO 5–6

- `python -m pytest -q -k "todo5 or todo6"` PASS.
- Chỉ ra được thứ tự trong `run_episode`: độ bất định > τ, rồi guard, rồi chạy `n_exec` bước. Nói được vì sao guard nhìn `ep.perceived` chứ không nhìn `ep.obstacles`.

## 1:30–1:50 · TN A và B

- Đã ghi `predict A`, chạy `tau`; ghi `predict B`, chạy `margin`.
- Đọc được τ và biên được chọn trên seed tuning, số takeover/lần trên seed eval.

## 1:50–2:10 · TN C trên tay Panda

- Đã ghi `predict C` và chạy `arm`. Dành vài phút cho TN C/C2, tuỳ máy.
- Đọc được vì sao guard điểm vẫn để tay chạm cột, và C2 `resume` so với `replan` khi khối bị dời 4 cm.

## 2:10–2:35 · Trao quyền và dữ liệu · TODO 8–9 · TN E

- `python -m pytest -q -k "todo8 or todo9"` PASS.
- Đã ghi `predict E`, chạy `handback`. So được `resume` và `replan` khi đích dời, cộng đối chứng đích không dời.
- TODO 7, 10 và bonus D, F, G làm sau buổi nếu chưa kịp.

## 2:35–3:00 · Báo cáo và kiểm tra

- Chép [mẫu Robot](../../report/individual/ROBOT-template.md) thành `report/individual/<MSSV>_<HoTen>.md`. Điền hết các chỗ `<điền ...>` bằng số đo.
- Mọi so sánh có metric và điều kiện; mục giới hạn nêu đủ 4 phần mô phỏng.
- `python verify.py --rerun`: mọi mục PASS.
