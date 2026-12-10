# Nộp bài Day 26 · K5 L3L4 · Track 4 · Nhánh AV

Xem [quy ước tên fork và hạn nộp](../../SUBMISSION.md). Nộp URL fork GitHub **Public** cá nhân trên LMS.

## Tệp nộp

| Tệp | Nội dung |
|---|---|
| `src/av/av_lab/solution.py` | Code TODO 1–10 và bonus nếu làm. |
| `src/av/results.json` | Do `run_all.py` sinh ra: dự đoán, `tau`, `guard`, `stale`, `handback` và các bonus đã chạy. |
| `src/av/results/*.csv` | `tau.csv`, `guard.csv`, `stale.csv`, `handback.csv`, `frames.csv`, `runs.csv` và CSV bonus nếu có. |
| `report/individual/<MSSV>_<HoTen>.md` | Một báo cáo theo [mẫu AV](../../report/individual/AV-template.md). [Cách đặt tên](../../report/individual/README.md). |

**Không commit** `.venv/`, `__pycache__/`, token hay mật khẩu. `.gitignore` đã chặn các mục này.

## Chạy lại sau khi sửa code

Nếu đã sửa `solution.py` sau khi có kết quả, hoặc bộ kiểm báo lệch `solution_sha`, tạo lại kết quả. Khi đã ghi đủ bốn dự đoán A, B, C, E, chạy từ `src/av/`:

```sh
python run_all.py all --mssv MSSV_CUA_BAN
```

- Thay `MSSV_CUA_BAN` bằng MSSV thật. Nếu đã làm B+, thêm `--fallback` vào lệnh `all`. Sau đó chạy lại từng bonus đã làm bằng `python run_all.py window --mssv MSSV_CUA_BAN` (D) hoặc `python run_all.py jerk --mssv MSSV_CUA_BAN` (F). Cờ `--bonus` của `all` chạy cả D và F.
- Giữ nguyên dự đoán đã khoá và `results/runs.csv`. Ghi lý do chạy lại, cập nhật số trong báo cáo.

## Kiểm tra trước khi nộp

Từ `src/av/`, dùng môi trường Python đã [cài ở Bước 0](README.md#bước-0--cài-đặt-5-phút):

```sh
python -m pytest -q
python verify.py --rerun
```

Bộ kiểm in `[PASS]` hoặc `[FAIL]` cho mỗi mục. Sửa hết mục FAIL trước khi nộp.

## Đẩy repo và gửi link

1. Về gốc fork (`cd ../..`). Giữ script vẽ và script thử thêm trên máy cá nhân.
2. Thay `2A20260001_NguyenVanAn.md` bằng tên báo cáo của bạn:

   ```sh
   git add -- src/av/av_lab/solution.py src/av/results.json src/av/results/ report/individual/2A20260001_NguyenVanAn.md
   git diff --cached --name-only
   git commit -m "Nộp bài Day 26 AV"
   git push
   ```

3. [Kiểm quyền xem và nộp link trên LMS](../../SUBMISSION.md#gửi-link).
