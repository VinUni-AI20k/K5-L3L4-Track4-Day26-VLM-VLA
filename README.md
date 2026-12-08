# Day 26 · VLM/VLA có người giám sát · K5 L3L4 · Track 4

Lab cá nhân, 3 giờ, chạy trên CPU (không cần GPU). Bạn xây phần **runtime an toàn** quanh một policy kiểu VLA: đo độ bất định của đề xuất, guard, takeover của người, trao quyền lại (hand-back) và nhãn quyền điều khiển theo từng khung để dùng làm dữ liệu. Chọn **một** nhánh.

| Nhánh | Thư mục | Nội dung |
|---|---|---|
| Robot | [src/robot/](src/robot/README.md) | Mô phỏng 2D (numpy) và tay Franka Panda (MuJoCo), 10 TODO, 4 thí nghiệm bắt buộc, 3 bonus |
| AV | [src/av/](src/av/README.md) | Lái xe hai hệ (VLM chậm + bộ điều khiển nhanh) trên AI20K-AV-SIM của anh Mậu Dũng, chỉ cần numpy, 10 TODO, 4 thí nghiệm bắt buộc, 3 bonus |

## Bắt đầu

1. Fork repo này về tài khoản cá nhân, để **Public**, đặt tên theo [quy ước](SUBMISSION.md#tên-repo).
2. Clone fork, rồi làm theo README của nhánh đã chọn ([Robot](src/robot/README.md) hoặc [AV](src/av/README.md)) từ bước 0.
3. Đọc [RUBRIC.md](RUBRIC.md), [RULES.md](RULES.md) và [CHECKPOINTS.md](CHECKPOINTS.md) trước khi viết code.

## Tài liệu

- [Đọc thêm](docs/READING.md): VLA, chunk hành động, lái xe hai hệ, độ bất định, takeover và dữ liệu LeRobot.
- [Mẫu báo cáo](report/individual/README.md).
- [Nguồn và giấy phép](NOTICE.md).

Mọi kết quả trong lab là **mô phỏng**. Nhánh Robot: policy không phải VLA thật, detector là ngưỡng màu, người vận hành là bộ lập kế hoạch script. Nhánh AV: hệ 2 là VLM đồ chơi tiêm lỗi, người lái là expert script, giao thông chạy theo kịch bản. Độ trễ là số đặt sẵn, đo trên CPU hoặc lấy từ bài báo. Báo cáo của bạn phải nói rõ điều đó.
