# Day 26 · Nhánh AV · Lái xe hai hệ có người giám sát: guard, độ bất định và trao quyền

**CS11 VLM/VLA · Bài cá nhân · Chạy trên CPU laptop.** Simulator có sẵn trong repo. Cài NumPy và pytest theo [Bước 0](#bước-0--cài-đặt-5-phút). Hạn mặc định 23:59 12/12/2026 (UTC+7).

Xe chạy trên `drive_course` của **AI20K-AV-SIM** (tác giả: anh Mậu Dũng). Đường cao tốc cong 3 làn, có xe cắt làn, xe tải đứng yên và xe vượt bên trái. Hai hệ cùng lái một xe:

- **Hệ 2 (chậm):** `ToyVLM` đề xuất một meta-action `KEEP | LEFT | RIGHT | SLOW` khoảng 0,5 s một lần. Mỗi câu trả lời về muộn `latency` giây so với quan sát nó dựa vào, và kèm K = 5 mẫu.
- **Hệ 1 (nhanh):** `Executor` biến đề xuất đang chạy thành lái và ga ở 20 Hz. Nó không tự tránh gì.

Bạn viết **bộ giám sát** đứng giữa hai hệ:

1. **Guard** kiểm đề xuất trước khi nhận và kiểm lại mỗi bước khi đang chạy: hợp đồng dữ liệu, quan sát cũ, làn đích có tồn tại không, có bị chiếm không, TTC với xe trước.
2. **Cổng độ bất định**: khi K mẫu bất đồng quá ngưỡng τ, "người lái" (expert) cầm lái.
3. **Trao quyền lại (hand-back)**: hết takeover, chạy tiếp kế hoạch cũ (`resume`) hay hỏi lại hệ 2 và chờ đề xuất mới (`replan`)?
4. **Ghi dữ liệu**: mỗi khung có nhãn ai cầm lái; các đoạn takeover được cắt ra như dữ liệu kiểu LeRobot.

Bạn chọn cấu hình trên 5 seed tuning và báo số trên 5 seed eval.

<p align="center">
  <img src="docs/media/av_closedloop.gif" alt="AV-SIM vòng kín: K mẫu đề xuất của hệ 2 và độ bất đồng u so với τ, checklist guard đọc cảm biến, ảnh nhìn từ trên tô đỏ làn bị từ chối; người lái cầm lái rồi trả quyền. Xe ma xanh ngọc là cùng seed không giám sát và va chạm lúc 13,6 s" width="600">
</p>

<p align="center">
  <img src="docs/media/av_timeline.png" alt="Cả lượt chạy: dải quyền điều khiển, tốc độ với các lần guard từ chối, và độ bất đồng K mẫu của từng đề xuất so với τ" width="760">
</p>

Clip trên: vòng kín của bản tham chiếu (`drive_course` seed 7, τ 0,4, guard mặc định, `replan`) phát lại trong trình xem AI20K-AV-SIM, t = 1,8–17 s, tua 2×: [`av_closedloop.mp4`](docs/media/av_closedloop.mp4). Lớp phủ cho thấy K mẫu của hệ 2 và u so với τ, từng điều kiện guard đọc từ cảm biến, ảnh nhìn từ trên (làn bị từ chối tô đỏ), và xe ma xanh ngọc là cùng seed chạy không giám sát, va chạm lúc 13,6 s. Biểu đồ dưới là một lượt khác (seed 1896718849, cả lượt; clip cũ: [`av_sim_takeover.mp4`](docs/media/av_sim_takeover.mp4)): xanh là hệ 2 lái, cam là người lái; vạch đỏ là lần guard từ chối. Đây là hình **mô phỏng** minh hoạ, không phải đáp án: số của bạn theo seed MSSV sẽ khác.

## Phần nào là mô phỏng (ghi vào báo cáo)

| Thay thế | Trong lab | Vẫn chưa phải |
|---|---|---|
| Hệ 2 | `ToyVLM` đọc giao thông thật rồi **tiêm lỗi**: `unsure` (K mẫu bất đồng), `confident` (K mẫu cùng sai), `contract` (đề xuất hỏng). Tỉ lệ lỗi 25 % | Một vision-language model thật nhìn camera |
| Người lái | `Expert`: ACC và kiểm khoảng trống trước khi đổi làn, trên danh sách xe nhận thức được | Một người thật, có trễ phản xạ và sai sót |
| Cảm biến | Danh sách vật thể có nhiễu của AV-SIM, rớt 3 % số lần phát hiện | Camera, LiDAR, pipeline phát hiện thật |
| Giao thông | Xe khác chạy theo kịch bản, không phản ứng với xe mình | Người lái khác biết nhường hay chèn |
| Độ trễ | Tham số `latency` đặt sẵn (0,25–2 s) | Trễ đo trên phần cứng xe |

## Bước 0 · Cài đặt (5 phút)

Cần Python 3.10 trở lên. Mọi lệnh chạy từ `src/av/`.

macOS / Linux:

```sh
cd src/av
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py check
```

Windows PowerShell:

```powershell
cd src\av
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_all.py check
```

Nếu PowerShell chặn `Activate.ps1`, dùng `.\.venv\Scripts\python.exe` thay cho `python` trong mọi lệnh của nhánh, kể cả khi chạy test và bộ kiểm trước khi nộp. Mở terminal mới thì kích hoạt lại `.venv`.

Chỉ cần numpy và pytest. Mô phỏng AV-SIM đã chép sẵn vào `avsim/`, không cần mạng. `check` in phiên bản và TODO nào đã chạy được. Trên bản đề, mọi TODO báo "chưa làm": bình thường.

## TODO (sửa duy nhất `av_lab/solution.py`)

Mỗi TODO nằm giữa `# BEGIN TODO n` và `# END TODO n`. Docstring của từng hàm là đặc tả; test trong `tests/test_todos.py` kiểm đúng đặc tả đó.

| TODO | Hàm | Việc cần làm | Điểm test |
|---|---|---|---|
| 1 | `check_proposal` | Hợp đồng: kiểu và giá trị từng trường; không gì sai định dạng được lọt | 3 |
| 2 | `vote_uncertainty` | Độ bất đồng giữa K mẫu của một đề xuất | 3 |
| 3 | `ttc` | Thời gian tới va chạm với xe trước (vô cùng khi không đuổi kịp) | 3 |
| 4 | `claim_reasons` | Lời đề xuất có đúng trên giao thông nhận thức được: `no_lane` (trả một mình), `lane_occupied` (chỉ khi đổi làn), `ttc` | 7 |
| 5 | `guard` | Gộp lý do, sắp xếp; hỏng hợp đồng trả đúng `["contract"]`; thêm `stale` khi quan sát cũ hơn `STALE_S` | 5 |
| 6 | `run_episode` | Vòng kín: nhận đề xuất → cổng τ → guard → kiểm lại mỗi bước → takeover giữ `HOLD_S` → trao quyền; ghi sổ | 14 |
| 7 | `hand_back` | `resume` trả `(plan_before, False)`; `replan` gọi `vlm.restart()`, trả `(None, True)`; khác thì `ValueError` | 6 |
| 8 | `takeover_segments` | Cắt các đoạn liên tiếp người cầm lái, đầu mút phải không tính | 5 |
| 9 | `authority_frames` | Bản ghi theo khung: thời gian, nhãn quyền, cờ takeover, điều khiển | 5 |
| 10 | `switch_jerk` | Jerk lớn nhất quanh các lần đổi quyền so với phần còn lại | 4 |
| Bonus | `fallback_plan`, `blend_switch`, `pre_window_labels` | Giảm tốc trong làn thay vì gọi người; làm mượt lúc đổi quyền; gắn nhãn W giây trước takeover | xem [RUBRIC](RUBRIC.md#bonus-tối-đa-10-tổng-điểm-tối-đa-100) |

Chạy test của một TODO: `python -m pytest -q -k todo4`. Test bonus bị skip cho tới khi bạn viết.

## Các thí nghiệm

Mọi thí nghiệm nhận `--mssv`; seed sinh từ MSSV. A và B chọn cấu hình trên **5 seed tuning** rồi báo trên **5 seed eval**. C và E chạy mọi điều kiện trên cả hai tập. Trước mỗi thí nghiệm chính phải ghi dự đoán (ít nhất 40 ký tự); dự đoán bị khoá khi thí nghiệm đã có kết quả.

| TN | Lệnh | Câu hỏi | IL |
|---|---|---|---|
| A | `tau` | Guard bật, quét τ ∈ {∞; 0,6; 0,4; 0,2}. Cổng τ bắt được loại lỗi nào, bỏ sót loại nào? Có AUROC theo từng loại lỗi | P2 |
| B | `guard` | Tắt cổng τ, so 6 thiết kế guard: không guard, chỉ hợp đồng, làn, làn + TTC 1,5/3/4,5 s | P2 |
| C | `stale` | Độ trễ hệ 2 ∈ {0,25; 0,5; 1; 2} s × cổng tuổi quan sát tắt/bật. Khi nào cổng tuổi đáng giá, và nó tốn bao nhiêu thời gian người lái? | P1, P2 |
| E | `handback` | Takeover ép 2 s ở lúc bận (ngay sau xe cắt làn) hoặc lúc vắng: `resume` so với `replan`, cộng đối chứng không ép. Xuất `frames.csv` | P4, P5 |
| D (bonus) | `window` | Nhãn W giây trước takeover có trùng các khung chạy đề xuất lỗi không? Precision/recall theo W | P5 |
| F (bonus) | `jerk` | Jerk tại chỗ đổi quyền, có và không có `blend_switch` | P4 |
| B+ (bonus) | `guard --fallback` | Guard từ chối thì giảm tốc trong làn thay vì gọi người | P2, P4 |

Bốn thí nghiệm chính mất khoảng 7 phút trong lượt QA trên Windows. Thời gian phụ thuộc vào CPU. Dành thêm vài phút để chạy lại kết quả bằng bộ kiểm trước khi nộp.

### Trình tự

Thay `MSSV_CUA_BAN` bằng MSSV thật và thay câu dự đoán mẫu bằng dự đoán của bạn. Mỗi dự đoán cần ít nhất 40 ký tự, nêu chỉ số, điều kiện và lý do.

```sh
python run_all.py predict A "Khi hạ tau, số takeover mỗi lượt có thể tăng vì cổng từ chối thêm đề xuất bất đồng." --mssv MSSV_CUA_BAN
python run_all.py tau --mssv MSSV_CUA_BAN
python run_all.py predict B "Khi tắt cổng bất định, kiểm tra làn có thể giảm va chạm vì đề xuất đổi làn nguy hiểm bị từ chối." --mssv MSSV_CUA_BAN
python run_all.py guard --mssv MSSV_CUA_BAN
python run_all.py predict C "Ở độ trễ cao, bật cổng tuổi quan sát có thể tăng thời gian người lái điều khiển vì đề xuất cũ bị từ chối." --mssv MSSV_CUA_BAN
python run_all.py stale --mssv MSSV_CUA_BAN
python run_all.py predict E "Sau takeover lúc đường đông, lập kế hoạch lại có thể giảm số lần bị guard từ chối khi trả quyền." --mssv MSSV_CUA_BAN
python run_all.py handback --mssv MSSV_CUA_BAN
```

Với bonus, chọn lệnh `window`, `jerk` hoặc `guard --fallback` và truyền `--mssv` như trên. Xem [cách chạy lại từng bonus](SUBMISSION.md#chạy-lại-sau-khi-sửa-code).

## Lịch buổi học (3 giờ)

```mermaid
flowchart LR
    S["0:00 Cài đặt<br/>check"] --> G["0:05 Guard<br/>TODO 1–5"]
    G --> U["0:50 Vòng kín + trao quyền<br/>TODO 6–7"]
    U --> A["1:35 TN A, B, C<br/>predict → tau, guard, stale"]
    A --> E["2:00 Dữ liệu + TN E<br/>TODO 8–9, handback"]
    E --> R["2:35 Báo cáo<br/>verify.py --rerun"]
```

TODO 10 và bonus làm sau buổi nếu chưa kịp. Mốc chi tiết: [CHECKPOINTS.md](CHECKPOINTS.md).

## Báo cáo

Viết `report/individual/<MSSV>_<HoTen>.md` theo [mẫu AV](../../report/individual/AV-template.md). Lấy số từ `results.json` và `results/*.csv`, ghi rõ metric và điều kiện cho mọi so sánh, và nói rõ phần nào là mô phỏng.

## Lệnh tóm tắt

| Lệnh | Việc |
|---|---|
| `python run_all.py check --mssv ...` | Môi trường + TODO nào chạy được |
| `python run_all.py predict A\|B\|C\|E "..." --mssv ...` | Ghi dự đoán trước thí nghiệm |
| `python run_all.py tau\|guard\|stale\|handback --mssv ...` | TN A, B, C, E |
| `python run_all.py window\|jerk --mssv ...` | Bonus D, F |
| `python run_all.py all --mssv ... [--fallback --bonus]` | Chạy lại phần bắt buộc. `--fallback` thêm B+. `--bonus` chạy cả D và F |
| `python -m pytest -q` | Test TODO |
| `python verify.py --rerun` | Kiểm tra trước khi nộp |

## Bản đồ thư mục

```text
av_lab/solution.py     BẠN SỬA FILE NÀY (TODO 1–10, bonus)
av_lab/world.py        ToyVLM, Executor, Expert, Episode (given)
av_lab/experiments.py  các thí nghiệm, quy tắc choose, chấm bằng simulator (given)
av_lab/scaffold.py     nhớ nhận thức, Frenet, khoảng trống, ACC từ lab Day 25 (given)
avsim/                 mô phỏng AI20K-AV-SIM, chép nguyên (given)
run_all.py, verify.py  chạy thí nghiệm, kiểm bài (given)
tests/                 test TODO (given)
```

## Nguồn

- Mô phỏng trong `avsim/`: [AI20K-AV-SIM](https://github.com/VinUni-AI20k/AI20K-AV-SIM), tác giả anh Mậu Dũng, giấy phép MIT (`avsim/LICENSE`). Chép phần Python ở commit `e1486df`, không sửa.
- `av_lab/scaffold.py`: các hàm phụ của lab AV Day 25 (anh Nguyễn Mậu Dũng), không chứa lời giải bộ điều khiển của Day 25.
- Bài đọc và trích dẫn: [docs/READING.md](../../docs/READING.md). Giấy phép: [NOTICE.md](../../NOTICE.md).
