# Ảnh và clip nhánh AV

Mọi tệp vẽ từ lượt chạy của **bản tham chiếu** (τ 0,4, guard mặc định, `handback="replan"`). Đây là hình **mô phỏng** minh hoạ, không phải đáp án: seed của bạn sinh từ MSSV nên số sẽ khác.

- `av_closedloop.*`: `drive_course` seed 7. Lượt có giám sát tới đích với 7 takeover; cùng seed chạy không giám sát (không cổng τ, không guard) va chạm lúc 13,6 s.
- `av_sim_*`, `av_timeline.png`: `drive_course` seed 1896718849, 5 takeover.

| Tệp | Nội dung |
|---|---|
| `av_closedloop.mp4` | Trình xem 3D của AI20K-AV-SIM, camera bám theo, 1280×720, 12 fps. 152 khung từ t = 1,8 s tới t = 17 s, tua 2×. Lớp phủ: ai đang lái, K = 5 mẫu của hệ 2 và u so với τ, checklist guard đọc cảm biến, ảnh nhìn từ trên theo toạ độ làn (làn bị từ chối tô đỏ, đường kế hoạch), xe ma không giám sát (so sánh gốc của AV-SIM), banner sự kiện, thanh quyền |
| `av_closedloop.gif` | Cùng clip, rộng 600 px, 6 fps |
| `av_closedloop_still.png` | Khung lúc t = 13,8 s: hệ 2 lái, guard qua hết, xe ma vừa va chạm |
| `av_sim_takeover.mp4` | Trình xem 3D của AI20K-AV-SIM, camera bám theo, 1280×720. 310 khung từ t = 2 s tới t = 33 s, tua 2×. Lớp phủ: ai đang lái, đề xuất đang chạy, lý do guard từ chối hoặc cổng τ, tốc độ, thanh quyền cả lượt |
| `av_sim_takeover.gif` | 60 khung đầu của clip trên (t = 2–14 s), rộng 600 px: guard từ chối «sang phải» vì không có làn, rồi K mẫu bất đồng vượt τ |
| `av_sim_still.png` | Một khung lúc guard từ chối (t = 3,4 s) |
| `av_timeline.png` | Cả lượt: dải quyền, tốc độ kèm các lần guard từ chối, độ bất đồng K mẫu của từng đề xuất so với τ, tô theo loại lỗi được tiêm |

## Cách tạo lại (chỉ coach, cần bản tham chiếu)

- `av_timeline.png`: `python3 coach/render_av_media.py`.
- Clip vòng kín: `AVSIM_EMBED_JS=<đường dẫn av-sim.embed.js> python3 coach/render_av_closedloop.py /tmp/d26_media/d26cl.html`, mở trang qua server phụ nhận khung, gọi `d26.capture(d26.D.k0, d26.D.k1, 2)`, rồi ghép bằng `ffmpeg`. Chi tiết trong docstring đầu tệp.
- Clip AV-SIM cũ: `coach/render_av_viewer.py` dựng trang trình xem có lớp phủ từ bản dựng `dist/av-sim.embed.js` của AI20K-AV-SIM, rồi chụp từng khung bằng trình duyệt và ghép bằng `ffmpeg`. Hướng dẫn trong docstring đầu tệp.

## Nguồn

Trình xem và mô phỏng: [AI20K-AV-SIM](https://github.com/VinUni-AI20k/AI20K-AV-SIM), tác giả anh Mậu Dũng, giấy phép MIT. Lớp phủ do lab Day 26 vẽ thêm, không sửa AV-SIM.
