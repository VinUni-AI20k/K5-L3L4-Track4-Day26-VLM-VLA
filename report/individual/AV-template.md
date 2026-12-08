# Báo cáo Day 26 · Lái xe hai hệ có người giám sát · Nhánh AV

- Họ tên: <điền họ tên>
- MSSV: <điền MSSV>
- Repo: <điền link GitHub>

Lấy số đo từ `src/av/results.json` và `src/av/results/*.csv`. Mọi kết quả là mô phỏng trên AI20K-AV-SIM (ToyVLM tiêm lỗi, người lái expert, giao thông kịch bản). Khi so sánh, ghi rõ **metric** (tới đích/5, va chạm/5, timeout/5, takeover/lần, reject sau hand-back, `takeover_frac`) và **điều kiện** (τ, thiết kế guard, độ trễ, cổng tuổi, `handback`, lúc ép, split tuning/eval).

## 0. Dự đoán so với kết quả

| TN | Dự đoán (chép từ `results.json`) | Kết quả đo | Đúng / sai | Vì sao |
|---|---|---|---|---|
| A | <điền dự đoán A> | <điền> | <điền> | <điền> |
| B | <điền dự đoán B> | <điền> | <điền> | <điền> |
| C | <điền dự đoán C> | <điền> | <điền> | <điền> |
| E | <điền dự đoán E> | <điền> | <điền> | <điền> |

## 1. Độ bất định và thiết kế guard (TN A, B)

Seed tuning. Mỗi ô: tới đích / va chạm (trên 5), takeover/lần.

| τ | ∞ (tắt) | 0,6 | 0,4 | 0,2 |
|---|---|---|---|---|
| TN A | <điền> | <điền> | <điền> | <điền> |

| Guard | none | contract | lane | lane_ttc1.5 | lane_ttc3 | lane_ttc4.5 |
|---|---|---|---|---|---|---|
| TN B | <điền> | <điền> | <điền> | <điền> | <điền> | <điền> |

- τ được chọn: <điền>. Trên 5 seed eval: tới đích <điền>/5, va chạm <điền>/5, takeover/lần <điền>.
- Guard được chọn: <điền>. Trên 5 seed eval: tới đích <điền>/5, va chạm <điền>/5, takeover/lần <điền>.
- AUROC của độ bất đồng K mẫu (`tau.info`): chung <điền>, lỗi `unsure` <điền>, lỗi `confident` <điền>. Giải thích vì sao cổng τ thấy loại này mà không thấy loại kia: <điền>.
- Guard nào bắt được lỗi `confident`, và vì sao: <điền>.

## 2. Độ trễ và cổng tuổi quan sát (TN C)

Mỗi ô: tới đích / va chạm / timeout (trên 5), takeover/lần.

| Độ trễ | Tuning, cổng tắt | Tuning, cổng bật | Eval, cổng tắt | Eval, cổng bật |
|---|---|---|---|---|
| 0,25 s | <điền> | <điền> | <điền> | <điền> |
| 0,5 s | <điền> | <điền> | <điền> | <điền> |
| 1 s | <điền> | <điền> | <điền> | <điền> |
| 2 s | <điền> | <điền> | <điền> | <điền> |

- Độ trễ nào cổng tuổi bắt đầu đổi kết quả: <điền, có số>.
- Cái giá: `takeover_frac` và thời gian tới đích khi bật cổng: <điền>.
- Cơ chế: <điền vì sao đề xuất đang chạy bị coi là cũ khi độ trễ lớn hơn `STALE_S`>.

## 3. Trao quyền và dữ liệu (TN E)

Seed eval. Takeover ép 2 s.

| Lúc ép | `handback` | Tới đích / va chạm / timeout | Takeover/lần | Reject sau hand-back |
|---|---|---|---|---|
| không ép | replan | <điền> | <điền> | <điền> |
| bận | replan | <điền> | <điền> | <điền> |
| bận | resume | <điền> | <điền> | <điền> |
| vắng | replan | <điền> | <điền> | <điền> |
| vắng | resume | <điền> | <điền> | <điền> |

- So `resume` với `replan`, có đối chứng không ép: <điền>.
- Cơ chế: <điền vì sao `resume` gây takeover lặp; vì sao ít takeover hơn chưa có nghĩa an toàn hơn>.
- Dữ liệu (`frames.csv`): <điền số khung, khung takeover, số đoạn; cách dùng nhãn quyền trong dữ liệu kiểu LeRobot; một rủi ro khi học từ chúng>.

## 4. Giới hạn

Nêu 4 phần mô phỏng, mỗi phần một hệ quả cụ thể cho kết luận ở trên.

1. Hệ 2 (ToyVLM tiêm lỗi): <điền>
2. Người lái (expert script): <điền>
3. Cảm biến và giao thông kịch bản: <điền>
4. Độ trễ đặt sẵn: <điền>

## 5. Bonus

Chỉ giữ dòng bonus bạn đã làm. Xoá cả mục này nếu bỏ qua bonus.

- Giảm tốc thay cho takeover (`guard --fallback`): <điền so takeover, va chạm, timeout, fallback/lần theo từng guard>.
- D · cửa sổ nhãn: <điền precision/recall theo W và nhận xét>.
- F · jerk: <điền jerk tại chỗ đổi quyền và phần còn lại, có và không có `blend_switch`, `n_switch`>.

## Ghi nhận hỗ trợ

<điền: công cụ AI, bạn học, tài liệu đã dùng, và dùng cho phần nào. Ghi "Không" nếu không dùng.>
