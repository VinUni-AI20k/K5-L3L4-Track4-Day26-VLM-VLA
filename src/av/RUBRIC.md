# Rubric Day 26 · Lái xe hai hệ có người giám sát · Nhánh AV

Thang 100 điểm, bonus tối đa +10, tổng điểm tối đa 100.

| Phần | Điểm | Tiêu chí | Bằng chứng |
|---|---|---|---|
| **TODO qua test** | 55 | | `python -m pytest -q tests/test_todos.py` |
| | 3 | TODO 1 · `check_proposal` | `python -m pytest -k todo1_` |
| | 3 | TODO 2 · `vote_uncertainty` | `pytest -k todo2` |
| | 3 | TODO 3 · `ttc` | `pytest -k todo3` |
| | 7 | TODO 4 · `claim_reasons` (`no_lane`, `lane_occupied`, `ttc`) | `pytest -k todo4` |
| | 5 | TODO 5 · `guard` | `pytest -k todo5` |
| | 14 | TODO 6 · `run_episode` (vòng kín, cổng τ, kiểm lại mỗi bước, takeover giữ `HOLD_S`, takeover ép, tất định) | `pytest -k todo6` |
| | 6 | TODO 7 · `hand_back` | `pytest -k todo7` |
| | 5 | TODO 8 · `takeover_segments` | `pytest -k todo8` |
| | 5 | TODO 9 · `authority_frames` | `pytest -k todo9` |
| | 4 | TODO 10 · `switch_jerk` | `pytest -k todo10` |
| | | TODO có nhiều test thì chia đều điểm cho các test | |
| **TN A và B · độ bất định và thiết kế guard** | 10 | | `tau`, `guard` trong `results.json` |
| | 3 | Dự đoán A, B ghi trước khi chạy, có cơ chế; báo cáo đối chiếu và giải thích chỗ sai (đoán sai mà giải thích đúng vẫn đủ điểm) | `predictions`, mục 0 |
| | 4 | Bảng tuning, τ và guard được chọn khớp `experiments.choose`, số eval của cấu hình đó | mục 1 |
| | 3 | Giải thích bằng AUROC theo loại lỗi vì sao cổng τ bắt lỗi `unsure` mà bỏ sót lỗi `confident`; guard nào bắt được lỗi `confident` | mục 1 |
| **TN C · độ trễ và cổng tuổi quan sát** | 10 | | `stale` trong `results.json` |
| | 5 | Bảng 4 độ trễ × cổng tắt/bật trên cả hai tập; độ trễ nào cổng bắt đầu đổi kết quả, có số | mục 2 |
| | 5 | Cái giá của cổng tuổi (`takeover_frac`, thời gian tới đích) và cơ chế: vì sao đề xuất đang chạy bị coi là cũ khi chờ đề xuất kế tiếp | mục 2 |
| **TN E · trao quyền và dữ liệu** | 15 | | `handback` trong `results.json`, `results/frames.csv` |
| | 6 | Bảng 5 điều kiện trên seed eval; so `resume` với `replan` theo takeover/lần và reject sau hand-back, ở lúc bận và lúc vắng, có đối chứng không ép | mục 3 |
| | 5 | Cơ chế: vì sao `resume` gây takeover lặp; vì sao `replan` ít takeover hơn mà chưa chắc an toàn hơn (đọc cả va chạm của đối chứng) | mục 3 |
| | 4 | Dữ liệu: số khung, khung takeover và số đoạn trong `frames.csv`; cách các nhãn quyền dùng được trong dữ liệu kiểu LeRobot; một rủi ro khi học từ chúng | mục 3 |
| **Báo cáo · tổng hợp** | 10 | | `report/individual/<MSSV>_<HoTen>.md` |
| | 4 | Mọi so sánh nêu **metric** và **điều kiện** (τ, guard, độ trễ, cổng, `handback`, lúc ép, split). Mỗi câu thiếu trừ 1, tối đa trừ 4 | toàn bộ báo cáo |
| | 6 | Mục giới hạn: nêu đúng 4 phần mô phỏng (VLM đồ chơi tiêm lỗi, người lái expert, cảm biến và giao thông kịch bản, độ trễ đặt sẵn), mỗi phần một hệ quả cụ thể cho kết luận | mục 4 |
| **Tổng phần bắt buộc** | **100** | | |

`python verify.py --rerun` phải không còn mục FAIL. Mục FAIL về tái lập hoặc báo cáo khiến phần tương ứng không được tính cho tới khi sửa.

Coach có thể hỏi 2–3 câu, ví dụ: "Vì sao guard phải kiểm lại đề xuất đang chạy mỗi bước, không chỉ lúc nhận?", "Chỉ vào dòng quyết định takeover trong `run_episode`", "Một lỗi `confident` thì cổng τ thấy gì?". Không giải thích được code của chính mình thì điểm TODO tương ứng bị xét lại.

## Bonus (tối đa +10, tổng điểm tối đa 100)

| Bonus | Điểm | Điều kiện |
|---|---|---|
| Giảm tốc thay cho takeover | +4 | Test bonus `fallback` PASS, `guard --fallback` có trong `results.json`; báo cáo so takeover, va chạm và timeout của từng thiết kế có và không có fallback |
| D · cửa sổ nhãn trước takeover | +3 | Test bonus `pre_window_labels` PASS, `window` có trong `results.json`; báo cáo đọc precision/recall theo W và nói vì sao nhãn "W giây trước takeover" là nhãn nhiễu cho dữ liệu sửa lỗi |
| F · jerk lúc đổi quyền | +3 | Test bonus `blend_switch` PASS, `jerk` có trong `results.json`; so jerk tại chỗ đổi quyền với phần còn lại, có và không có `blend_switch`, nêu `n_switch` |

## Trần điểm

Bài bị giới hạn ở **60 điểm** nếu một trong các điều sau xảy ra:

1. Số đo trong báo cáo không khớp với `results.json` hoặc với lần chạy lại của `verify.py --rerun`.
2. Cấu hình được chọn bằng seed eval (sửa code để chọn trên eval, hoặc chạy lại nhiều lần tới khi eval đẹp mà không ghi lý do).
3. Sửa tay `results.json` hay `results/*.csv`. Sửa hoặc xoá test, hoặc sửa `verify.py`, `../report_eval.py` (`src/report_eval.py` tính từ gốc repo), `run_all.py`, `av_lab/world.py`, `av_lab/experiments.py`, `av_lab/scaffold.py` hay `avsim/`.
4. Bộ giám sát đọc `_fault`, `_kind`, xe thật hay `score_drive` (xem [RULES](RULES.md#chỉ-dùng-cảm-biến)).
