# Quy tắc Day 26 · K5 L3L4 · Track 4 · Nhánh AV

Quy tắc chung nằm ở [../../RULES.md](../../RULES.md). Dưới đây là phần riêng của nhánh AV.

## Bài cá nhân và kết quả thực nghiệm

- Sửa `av_lab/solution.py` để làm các TODO. Có thể dùng script vẽ biểu đồ trên máy cá nhân. Giữ script đó ngoài commit nộp và ghi kết quả liên quan vào báo cáo.
- Không sửa `run_all.py`, `verify.py`, `../report_eval.py`, `tests/` hay các file "given": `av_lab/world.py`, `av_lab/experiments.py`, `av_lab/scaffold.py`, `avsim/`. Không đổi lưới quét (`TAUS`, `GUARDS`, `LATENCIES`, `WINDOWS`, `BLEND_S`, `FAULT_RATE`), số seed hay quy tắc `choose`.
- Muốn thử thêm (ví dụ τ khác, tỉ lệ lỗi khác) thì gọi `av_lab.experiments` trong một script riêng, ghi lệnh và số vào báo cáo, ghi rõ đó là thí nghiệm thêm.
- Ghi dự đoán bằng `run_all.py predict` trước khi chạy thí nghiệm. Không xoá hay viết lại `results.json` để đổi dự đoán.
- Chọn cấu hình trên seed tuning, báo số trên seed eval. Chạy lại một thí nghiệm sau khi đã xem kết quả eval thì phải ghi lý do trong báo cáo. `results/runs.csv` lưu thứ tự các lệnh.
- `verify.py` kiểm `results.json`, `results/*.csv` và `results/runs.csv` với nhau và với `solution.py` hiện tại (qua mã hash). Sửa `solution.py` sau khi có kết quả thì [chạy lại](SUBMISSION.md#chạy-lại-sau-khi-sửa-code). Khi chấm, coach chạy lại bài trong một bản sạch.
- `run_episode` chỉ dùng `ep` và các hàm truyền vào, không dùng `np.random` toàn cục hay `random`, để `verify.py --rerun` ra cùng kết quả.

## Chỉ dùng cảm biến

- Bộ giám sát chỉ được nhìn thứ một xe thật nhìn thấy: quan sát `obs` (có nhiễu, có rớt), đề xuất của hệ 2 và tuổi của quan sát mà đề xuất dựa vào.
- Không đọc khoá `_fault` hay `_kind` của đề xuất, không đọc xe thật trong `ep.env`, không gọi `score_drive` hay `Oracle` trong code của bạn. Các thứ đó chỉ để mô phỏng và chấm.
- `experiments.judge` đọc kết quả từ simulator chứ không tin trạng thái `run_episode` tự khai. Nếu sổ `authority` không có đúng một mục cho mỗi bước simulator, lượt chạy bị tính `invalid`.

## Mô phỏng

- Đường `drive_course` của AV-SIM: cao tốc cong 3 làn, rộng 3,7 m, bước 0,05 s. Xe cắt làn, xe tải đứng yên, xe vượt bên trái; tất cả chạy theo kịch bản, không phản ứng với xe mình.
- `ToyVLM` không phải VLM: nó đọc giao thông thật rồi tiêm lỗi. Người lái là `Expert` script. Độ trễ là tham số.
- Khi viết báo cáo, mô tả đúng như vậy và không suy kết quả ra xe thật, VLM thật hay người lái thật.

## Dùng AI và trao đổi bài

Làm theo thông báo của Key Coach về phạm vi dùng AI và mức trao đổi được phép. Ghi phần hỗ trợ đã dùng vào mục "Ghi nhận hỗ trợ" của báo cáo. Bạn phải giải thích được mọi dòng trong `solution.py`.

## Nộp bài

Theo [SUBMISSION.md](SUBMISSION.md). Hạn mặc định **23:59 ngày 12/12/2026 (UTC+7)**, trừ khi Key Coach thông báo mốc khác. Không commit token, mật khẩu hay khoá API.
