# Ảnh và clip nhánh AV

Mọi tệp vẽ từ **một lượt của bản tham chiếu**: `drive_course` seed 1896718849, τ 0,4, guard mặc định, `handback="replan"`. Lượt này có 5 takeover. Đây là hình **mô phỏng** minh hoạ, không phải đáp án: seed của bạn sinh từ MSSV nên số sẽ khác.

| Tệp | Nội dung |
|---|---|
| `av_sim_takeover.mp4` | Trình xem 3D của AI20K-AV-SIM, camera bám theo, 1280×720. 310 khung từ t = 2 s tới t = 33 s, tua 2×. Lớp phủ: ai đang lái, đề xuất đang chạy, lý do guard từ chối hoặc cổng τ, tốc độ, thanh quyền cả lượt |
| `av_sim_takeover.gif` | 60 khung đầu của clip trên (t = 2–14 s), rộng 600 px: guard từ chối «sang phải» vì không có làn, rồi K mẫu bất đồng vượt τ |
| `av_sim_still.png` | Một khung lúc guard từ chối (t = 3,4 s) |
| `av_timeline.png` | Cả lượt: dải quyền, tốc độ kèm các lần guard từ chối, độ bất đồng K mẫu của từng đề xuất so với τ, tô theo loại lỗi được tiêm |

## Cách tạo lại (chỉ coach, cần bản tham chiếu)

- `av_timeline.png`: `python3 coach/render_av_media.py`.
- Clip AV-SIM: `coach/render_av_viewer.py` dựng trang trình xem có lớp phủ từ bản dựng `dist/av-sim.embed.js` của AI20K-AV-SIM, rồi chụp từng khung bằng trình duyệt và ghép bằng `ffmpeg`. Hướng dẫn trong docstring đầu tệp.

## Nguồn

Trình xem và mô phỏng: [AI20K-AV-SIM](https://github.com/VinUni-AI20k/AI20K-AV-SIM), tác giả anh Mậu Dũng, giấy phép MIT. Lớp phủ do lab Day 26 vẽ thêm, không sửa AV-SIM.
