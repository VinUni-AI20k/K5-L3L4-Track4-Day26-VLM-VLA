# Nộp bài Day 26 · K5 L3L4 · Track 4 · Nhánh Robot

Xem [quy ước tên fork và hạn nộp](../../SUBMISSION.md). Nộp URL fork GitHub **Public** cá nhân trên LMS.

## Tệp nộp

| Tệp | Nội dung |
|---|---|
| `src/robot/robot_lab/solution.py` | Code TODO 1–10 và bonus nếu làm. |
| `src/robot/results.json` | Do `run_all.py` sinh ra: dự đoán, `tau`, `margin`, `arm`, `handback` và các bonus đã chạy. |
| `src/robot/results/*.csv` | `tau.csv`, `margin.csv`, `arm.csv`, `arm_handback.csv`, `handback.csv`, `runs.csv` và CSV bonus nếu có. |
| `report/individual/<MSSV>_<HoTen>.md` | Một báo cáo theo [mẫu Robot](../../report/individual/ROBOT-template.md). [Cách đặt tên](../../report/individual/README.md). |

**Không commit** `.venv/`, `.cache/` (model Panda), `__pycache__/`, `MUJOCO_LOG.TXT`, token hay mật khẩu. `.gitignore` đã chặn các mục này.

## Chạy lại sau khi sửa code

Nếu đã sửa `solution.py` sau khi có kết quả, hoặc bộ kiểm báo lệch `solution_sha`, tạo lại kết quả. Khi đã ghi đủ bốn dự đoán A, B, C, E, chạy từ `src/robot/`:

```sh
python run_all.py all --mssv 2xxxxxxx
```

- Thêm `--repair`, `--operator`, `--bonus` cho các bonus đã chạy trước đó.
- Giữ nguyên dự đoán đã khoá và `results/runs.csv`. Ghi lý do chạy lại, cập nhật số trong báo cáo.

## Kiểm tra trước khi nộp

Từ `src/robot/`:

```sh
python -m pytest -q
python verify.py --rerun
```

Bộ kiểm in `[PASS]` hoặc `[FAIL]` cho mỗi mục. Sửa hết mục FAIL trước khi nộp. Bộ kiểm bỏ qua thời gian đo bằng đồng hồ (TN G) khi so lần chạy lại.

## Đẩy repo và gửi link

1. Về gốc fork (`cd ../..`).
2. Thay `2A20260001_NguyenVanAn.md` bằng tên báo cáo của bạn:

   ```sh
   git add -- src/robot/robot_lab/solution.py src/robot/results.json src/robot/results/ report/individual/2A20260001_NguyenVanAn.md
   git diff --cached --name-only
   git commit -m "Nộp bài Day 26 ROBOT"
   git push
   ```

3. [Kiểm quyền xem và nộp link trên LMS](../../SUBMISSION.md#gửi-link).
