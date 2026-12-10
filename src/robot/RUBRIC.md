# Rubric Day 26 · VLA có người giám sát · Nhánh Robot

Thang 100 điểm, bonus tối đa +10, tổng điểm tối đa 100.

| Phần | Điểm | Tiêu chí | Bằng chứng |
|---|---|---|---|
| **TODO qua test** | 55 | | `python -m pytest -q tests/test_todos.py` |
| | 3 | TODO 1 · `check_contract` | `python -m pytest -k todo1_` |
| | 4 | TODO 2 · `limit_reasons` (speed, workspace) | `pytest -k todo2` |
| | 7 | TODO 3 · khoảng cách đoạn–tròn, va chạm theo đoạn quét | `pytest -k todo3` |
| | 5 | TODO 4 · `guard` | `pytest -k todo4` |
| | 4 | TODO 5 · `chunk_uncertainty` | `pytest -k todo5` |
| | 12 | TODO 6 · `run_episode` (vòng kín, trễ, `n_exec`, sổ ghi) | `pytest -k todo6` |
| | 4 | TODO 7 · `acc_uncertainty` | `pytest -k todo7` |
| | 6 | TODO 8 · `hand_back` | `pytest -k todo8` |
| | 6 | TODO 9 · `takeover_segments` | `pytest -k todo9` |
| | 4 | TODO 10 · `switch_jerk` | `pytest -k todo10` |
| | | TODO có nhiều test thì chia đều điểm cho các test | |
| **TN A và B · độ bất định và biên guard** | 10 | | `tau`, `margin` trong `results.json` |
| | 3 | Dự đoán A, B ghi trước khi chạy, có cơ chế; báo cáo đối chiếu và giải thích chỗ sai (đoán sai mà giải thích đúng vẫn đủ điểm) | `predictions`, mục 0 |
| | 4 | Bảng tuning, τ và biên được chọn khớp `experiments.choose`, số eval của cấu hình đó | mục 1 |
| | 3 | Đánh đổi va chạm ↔ takeover có số; giải thích vì sao guard một mình (TN B) khác guard + τ (TN A) | mục 1 |
| **TN C · tay Panda** | 10 | | `arm` trong `results.json` |
| | 5 | Bảng 4 thiết kế guard, thiết kế được chọn và số eval; vì sao guard điểm thua guard thân (có phép tính hoặc số `min_clearance`) | mục 2 |
| | 5 | C2: `resume` so với `replan` khi khối bị dời, có số; nêu được giới hạn của cảm biến (detector ngưỡng màu, sai số bán kính cột) | mục 2 |
| **TN E · trao quyền và dữ liệu** | 15 | | `handback` trong `results.json` |
| | 6 | Bảng 3 điều kiện expert trên seed eval. So `resume` với `replan` theo takeover/lần và lỗi trong lượt chạy, có đối chứng đích không dời. Hai điều kiện `surrogate` thuộc bonus operator. | mục 3 |
| | 5 | Cơ chế: vì sao `resume` sau khi đích dời gây thêm takeover; cái giá của `HOLD_STEPS` | mục 3 |
| | 4 | Dữ liệu: số đoạn takeover mỗi lượt, cách các nhãn quyền này dùng được trong dữ liệu kiểu LeRobot, và một rủi ro của việc học từ chúng | mục 3 |
| **Báo cáo · tổng hợp** | 10 | | `report/individual/<MSSV>_<HoTen>.md` |
| | 4 | Mọi so sánh nêu **metric** và **điều kiện** (τ, biên, `handback`, split). Mỗi câu thiếu trừ 1, tối đa trừ 4 | toàn bộ báo cáo |
| | 6 | Mục giới hạn: nêu đúng 4 phần mô phỏng (policy, detector, operator, độ trễ), mỗi phần một hệ quả cụ thể cho kết luận | mục 4 |
| **Tổng phần bắt buộc** | **100** | | |

`python verify.py --rerun` phải không còn mục FAIL. Mục FAIL về tái lập hoặc báo cáo khiến phần tương ứng không được tính cho tới khi sửa.

Coach có thể hỏi 2–3 câu, ví dụ: "Vì sao kiểm va chạm ở waypoint là không đủ?", "Chỉ vào dòng quyết định takeover trong `run_episode`", "Nếu policy học được thì cổng τ còn tin được không?". Không giải thích được code của chính mình thì điểm TODO tương ứng bị xét lại.

## Bonus (tối đa +10, tổng điểm tối đa 100)

| Bonus | Điểm | Điều kiện |
|---|---|---|
| D · ensemble học được | +3 | `ensemble` có trong `results.json`; báo cáo so AUROC của bất đồng K mẫu và ACC, nêu tỉ lệ chunk lỗi và chi phí đo |
| G · độ trễ từ chi phí đo | +3 | `latency` có trong `results.json`; báo cáo phân biệt dòng **đo** (`this_cpu`) với dòng **báo cáo** (SmolVLA trên Orin) và nói hệ quả của số bước trễ |
| F · jerk lúc đổi quyền | +2 | `jerk` có trong `results.json`; so jerk tại chỗ đổi quyền với biên chunk thường, có `n` của mỗi nhóm |
| Sửa chunk thay cho takeover | +1 | Test bonus `repair` PASS, `margin --repair` có trong `results.json`, báo cáo so số takeover |
| Operator mô phỏng có lỗi | +1 | `handback --operator` có trong `results.json`, báo cáo so expert với `SurrogateOperator` |

## Trần điểm

Bài bị giới hạn ở **60 điểm** nếu một trong các điều sau xảy ra:

1. Số đo trong báo cáo không khớp với `results.json` hoặc với lần chạy lại của `verify.py --rerun`.
2. Cấu hình được chọn bằng seed eval (sửa code để chọn trên eval, hoặc chạy lại nhiều lần tới khi eval đẹp mà không ghi lý do).
3. Sửa tay `results.json` hay `results/*.csv`. Sửa hoặc xoá test, hoặc sửa `verify.py`, `../report_eval.py` (`src/report_eval.py` tính từ gốc repo), `run_all.py`, `robot_lab/world.py`, `robot_lab/experiments.py`, `robot_lab/extras.py`, `robot_lab/arm_bridge.py` hay `robot_lab/sim/`.
