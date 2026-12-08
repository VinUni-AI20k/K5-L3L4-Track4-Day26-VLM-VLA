# Báo cáo cá nhân Day 26

1. Chép mẫu của nhánh đã làm ([Robot](ROBOT-template.md) hoặc [AV](AV-template.md)) vào thư mục này, đặt tên `<MSSV>_<HoTen>.md`. Ví dụ `2A20260001_NguyenVanAn.md`. Họ tên không dấu, viết liền; MSSV giống giá trị `--mssv`.
2. Điền hết các chỗ `<điền ...>` bằng số từ `results.json` và `results/*.csv` của nhánh (`src/robot/` hoặc `src/av/`).
3. Chạy `python verify.py --rerun` từ thư mục nhánh. Bộ kiểm cần đúng một tệp báo cáo theo MSSV, ít nhất 8 con số, không còn chỗ `<điền ...>`, có chữ "mô phỏng", và trích ít nhất 2 chỉ số eval (`takeovers_mean` của TN A, B hoặc E; nhánh AV nhận cả `rejects_after_handback_mean` của TN E).
