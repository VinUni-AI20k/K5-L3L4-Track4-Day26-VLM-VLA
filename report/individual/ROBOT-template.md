# Báo cáo Day 26 · VLA có người giám sát · Nhánh Robot

- Họ tên: <điền họ tên>
- MSSV: <điền MSSV>
- Repo: <điền link GitHub>

Lấy số đo từ `src/robot/results.json` và `src/robot/results/*.csv`. Mọi kết quả là mô phỏng (2D numpy và MuJoCo Panda). Khi so sánh, ghi rõ **metric** (tới đích/5, va chạm/5, takeover/lần, `min_clearance`) và **điều kiện** (τ, biên, thiết kế guard, `handback`, đích có dời không, split tuning/eval).

## 0. Dự đoán so với kết quả

| TN | Dự đoán (chép từ `results.json`) | Kết quả đo | Đúng / sai | Vì sao |
|---|---|---|---|---|
| A | <điền dự đoán A> | <điền> | <điền> | <điền> |
| B | <điền dự đoán B> | <điền> | <điền> | <điền> |
| C | <điền dự đoán C> | <điền> | <điền> | <điền> |
| E | <điền dự đoán E> | <điền> | <điền> | <điền> |

## 1. Độ bất định và biên guard (TN A, B)

Seed tuning. Mỗi ô: tới đích / va chạm (trên 5), takeover/lần.

| τ | ∞ (tắt) | 0,05 | 0,02 | 0,01 |
|---|---|---|---|---|
| TN A | <điền> | <điền> | <điền> | <điền> |

| Biên (m) | 0 | 0,025 | 0,05 | 0,08 |
|---|---|---|---|---|
| TN B | <điền> | <điền> | <điền> | <điền> |

- τ được chọn: <điền>. Trên 5 seed eval: tới đích <điền>/5, va chạm <điền>/5, takeover/lần <điền>, `min_clearance` nhỏ nhất <điền> m.
- Biên được chọn: <điền>. Trên 5 seed eval: tới đích <điền>/5, takeover/lần <điền>.
- Đánh đổi va chạm ↔ takeover: <điền, có số>.
- Vì sao guard một mình (TN B) khác guard + τ (TN A): <điền, nói về loại lỗi mỗi cổng bắt được>.

## 2. Tay Panda (TN C)

Seed tuning. Mỗi ô: tới đích / va chạm (trên 5), takeover/lần.

| Thiết kế | `no_guard` | `point_guard` | `body_guard` | `body_guard_tau` |
|---|---|---|---|---|
| Kết quả | <điền> | <điền> | <điền> | <điền> |

- Thiết kế được chọn và số eval: <điền>.
- Vì sao guard điểm thua guard thân: <điền, có phép tính hoặc số `min_clearance`>.
- C2, khối dời 4 cm, seed eval: `replan` <điền>, `resume` <điền>. Giải thích: <điền>.
- Giới hạn của cảm biến (detector ngưỡng màu, sai số bán kính cột): <điền>.

## 3. Trao quyền và dữ liệu (TN E)

Ba điều kiện expert trên seed eval. Mỗi ô: tới đích/5, takeover/lần, lỗi trong lượt chạy (`faults_run_mean`).

| `handback` | Đích dời | Operator | Tới đích | Takeover/lần | Lỗi/lượt |
|---|---|---|---|---|---|
| replan | không | expert | <điền> | <điền> | <điền> |
| replan | có | expert | <điền> | <điền> | <điền> |
| resume | có | expert | <điền> | <điền> | <điền> |

- So `resume` với `replan` khi đích dời, có đối chứng đích không dời: <điền>.
- Cơ chế: <điền vì sao `resume` gây thêm takeover; cái giá của `HOLD_STEPS`>.
- Dữ liệu: <điền số đoạn takeover mỗi lượt, cách dùng nhãn quyền trong dữ liệu kiểu LeRobot, một rủi ro khi học từ chúng>.

## 4. Giới hạn

Nêu 4 phần mô phỏng, mỗi phần một hệ quả cụ thể cho kết luận ở trên.

1. Policy: <điền>
2. Detector: <điền>
3. Operator: <điền>
4. Độ trễ: <điền>

## 5. Bonus

Chỉ giữ dòng bonus bạn đã làm. Xoá cả mục này nếu bỏ qua bonus.

- D · ensemble: <điền AUROC của bất đồng K mẫu và ACC, tỉ lệ chunk lỗi, chi phí đo>.
- G · độ trễ: <điền dòng đo `this_cpu` và dòng báo cáo `smolvla_orin`, số bước trễ, hệ quả>.
- F · jerk: <điền jerk tại chỗ đổi quyền và ở biên chunk thường, `n` mỗi nhóm>.
- Sửa chunk: <điền so takeover có và không sửa>.
- Operator mô phỏng có lỗi: <điền so expert với `SurrogateOperator`>.

## Ghi nhận hỗ trợ

<điền: công cụ AI, bạn học, tài liệu đã dùng, và dùng cho phần nào. Ghi "Không" nếu không dùng.>
