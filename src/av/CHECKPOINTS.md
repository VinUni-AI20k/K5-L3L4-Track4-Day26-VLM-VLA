# Checkpoint Day 26 · K5 L3L4 · Track 4 · Nhánh AV (3 giờ)

Chạy mọi lệnh từ `src/av/`, trong `.venv` của lab. Lệnh chi tiết ở [README](README.md).

## 0:00–0:05 · Cài đặt

- Tạo `.venv`, cài `requirements.txt` (chỉ numpy và pytest).
- `python run_all.py check --mssv 2xxxxxxx` in phiên bản numpy và trạng thái TODO.
- `python -m pytest -q`: test TODO báo `NotImplementedError`, test bonus `skip`. Đó là trạng thái đúng của bản đề.

## 0:05–0:50 · Guard · TODO 1–5

- `python -m pytest -q -k "todo1 or todo2 or todo3 or todo4 or todo5"` PASS.
- Nói được vì sao `no_lane` trả một mình, còn `lane_occupied` chỉ xét khi đề xuất đổi làn.
- Giải thích được vì sao đề xuất sai hợp đồng trả **đúng** `["contract"]`, không thêm lý do khác.

## 0:50–1:35 · Vòng kín và trao quyền · TODO 6–7

- `python -m pytest -q -k "todo6 or todo7"` PASS.
- Chỉ ra được thứ tự trong `run_episode`: đề xuất mới về → cổng τ → guard → nhận; mỗi bước kiểm lại đề xuất đang chạy; takeover giữ `HOLD_S`; hết takeover gọi `hand_back`.
- Nói được vì sao guard đọc `obs` chứ không đọc xe thật, và không đọc `_fault`.

## 1:35–2:00 · TN A, B, C

- Đã ghi `predict A`, chạy `tau`; `predict B`, chạy `guard`; `predict C`, chạy `stale`.
- Đọc được τ và guard được chọn trên seed tuning, số takeover/lần trên seed eval, và AUROC theo loại lỗi.
- Đọc được ở độ trễ nào cổng tuổi bắt đầu đổi kết quả.

## 2:00–2:35 · Dữ liệu · TODO 8–9 · TN E

- `python -m pytest -q -k "todo8 or todo9"` PASS.
- Đã ghi `predict E`, chạy `handback`. So được `resume` và `replan` ở lúc bận và lúc vắng, cộng đối chứng không ép. Mở `results/frames.csv` xem cột `authority` và `is_takeover`.
- TODO 10 và bonus làm sau buổi nếu chưa kịp.

## 2:35–3:00 · Báo cáo và kiểm tra

- Chép [mẫu AV](../../report/individual/AV-template.md) thành `report/individual/<MSSV>_<HoTen>.md`. Điền hết các chỗ `<điền ...>` bằng số đo.
- Mọi so sánh có metric và điều kiện; mục giới hạn nêu đủ 4 phần mô phỏng.
- `python verify.py --rerun`: mọi mục PASS.
