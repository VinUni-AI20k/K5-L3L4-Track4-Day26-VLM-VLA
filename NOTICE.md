# Nguồn và giấy phép

## Mã chép vào lab

| Thư mục / tệp | Nguồn | Ghi chú |
|---|---|---|
| `src/robot/robot_lab/sim/` | `track4-sim-resources` của Trần Đình Minh Vương (CAIR, lead mảng làm dữ liệu cho Imitation learning from Demonstrations) | Chép và rút gọn để học viên chạy được phần tay máy mà không cần quyền đọc repo gốc. Từng tệp ghi nguồn trong docstring đầu tệp |
| `sim/transforms.py` | `physics_replay/transforms.py` | Giữ nguyên |
| `sim/kinematics.py` | `physics_replay/kinematics.py` | Giữ nguyên |
| `sim/models.py` | `physics_replay/models.py` | Chỉ Panda; dùng `urllib` thay `curl` |
| `sim/scene.py` | `physics_replay/scene.py` | Chỉ Panda; thêm cột chặn màu xanh cho Day 26 |
| `sim/arm.py` | `robots/arm.py` | Chỉ Panda |
| `sim/rendering.py` | renderer của repo gốc | Giữ fallback CGL cho macOS offline |
| `sim/perception.py` | `labs/arm_perception/{camera,detect,grasp,dataset}.py` | Rút gọn; thêm `estimate_post` |
| `sim/teacher.py` | `labs/arm_vla/policy.py`, `labs/arm_perception/grasp.py`, `physics_replay/execute.py` | Rút gọn |

| `src/av/avsim/` | [AI20K-AV-SIM](https://github.com/VinUni-AI20k/AI20K-AV-SIM), tác giả anh Mậu Dũng, giấy phép MIT (© av-sim contributors, xem `src/av/avsim/LICENSE`) | Chép nguyên phần Python ở commit `e1486df`, không sửa. Không chép thư mục `reference/` (lời giải Day 25) |
| `src/av/av_lab/scaffold.py` | Lab AV Day 25 (anh Nguyễn Mậu Dũng) | Chỉ các hàm phụ: nhớ nhận thức, toạ độ Frenet, khoảng trống, ACC. Không có lời giải bộ điều khiển Day 25 |

Mọi phần khác trong `src/av/` (ToyVLM, Executor, Expert, thí nghiệm, test) viết mới cho Day 26.

## Model tải về khi chạy

Model Franka Emika Panda **không** nằm trong repo. `python run_all.py fetch-models` tải một lần từ [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Google DeepMind, Apache-2.0) ở commit `f054586a`, kiểm từng tệp theo git blob hash, lưu vào `src/robot/.cache/menagerie/`.

## Số liệu trích từ tài liệu

Nhánh Robot:

- Độ trễ SmolVLA trên Jetson Orin (`extras.LATENCY_PROFILES["smolvla_orin"]`) là số **báo cáo** trong arXiv 2611.36267, không đo trong lab.
- Ba loại lỗi của `SurrogateOperator` (nhiễu, trễ, phản ứng chậm) lấy theo IDA, arXiv 2409.15317.

Danh sách bài đọc: [docs/READING.md](docs/READING.md).
