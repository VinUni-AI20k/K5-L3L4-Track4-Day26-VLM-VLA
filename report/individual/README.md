# Báo cáo cá nhân Day 26

1. Chép mẫu của nhánh đã làm ([Robot](ROBOT-template.md) hoặc [AV](AV-template.md)) vào thư mục này, đặt tên `<MSSV>_<HoTen>.md`. Ví dụ `2A20260001_NguyenVanAn.md`. Họ tên không dấu, viết liền; MSSV giống giá trị `--mssv`.
2. Điền hết các chỗ `<điền ...>` bằng số từ `results.json` và `results/*.csv` của nhánh (`src/robot/` hoặc `src/av/`).
3. Điền ít nhất 2 chỉ số eval ở đúng dòng hoặc cột trong mẫu. Với TN A và B, điền số takeover/lần trên dòng kết quả eval của cấu hình được chọn. Với TN E, dùng cột Takeover/lần theo điều kiện. AV nhận thêm cột Reject sau hand-back. Robot tính hai điều kiện expert có đích dời và nhận thêm cột Số bước nếu bạn thêm cột này. Số nguyên như `7` có thể viết thành `7,0` hoặc `7.0`.
4. Chạy `python verify.py --rerun` từ thư mục nhánh. Bộ kiểm cần đúng một tệp báo cáo theo MSSV, ít nhất 8 con số, chữ "mô phỏng" và số liệu eval đã điền. Điền hoặc bỏ các chỗ `<điền ...>` còn lại theo hướng dẫn trong mẫu.
