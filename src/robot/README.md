# Day 26 · Nhánh Robot · VLA có người giám sát: guard, độ bất định và trao quyền

**CS11 VLM/VLA · Bài cá nhân · CPU laptop, không cần GPU.** Hạn mặc định 23:59 12/12/2026 (UTC+7).

Một policy VLA đề xuất **action chunk** (8 bước dịch chuyển, chạy vòng hở). Bạn viết lớp an toàn bao quanh nó:

1. **Guard** kiểm chunk trước khi chạy (hợp đồng, tốc độ, vùng làm việc, dữ liệu cũ, va chạm theo cả đoạn quét).
2. **Cổng độ bất định**: khi K mẫu của policy bất đồng quá ngưỡng τ, dừng policy và cho "người" (expert) cầm lái.
3. **Trao quyền lại (hand-back)**: hết takeover, policy chạy tiếp kế hoạch cũ (`resume`) hay quan sát lại và lập kế hoạch lại (`replan`)?
4. **Ghi dữ liệu**: mỗi bước có nhãn ai cầm lái; các đoạn takeover được cắt ra như dữ liệu LeRobot.

Bạn đo bằng thí nghiệm, trong mô phỏng 2D và trên tay Franka Panda trong MuJoCo, chọn cấu hình trên seed tuning và báo số trên seed eval.

<p align="center">
  <img src="docs/media/arm_closedloop.gif" alt="Tay Franka Panda trong MuJoCo chạy vòng kín TN C: K mẫu chunk, vùng cấm quanh cột, người vận hành cầm lái khi K mẫu bất đồng hoặc guard từ chối" width="560">
</p>
<p align="center">
  <img src="docs/media/arm_overhead_detections.png" alt="Camera RGB-D nhìn từ trên: khung phát hiện khối đỏ và cột xanh, bên phải là ảnh độ sâu" width="640">
</p>

Clip trên là **vòng kín TN C** chạy lại từ bản tham chiếu (seed 3, τ 0,02, guard bật): mỗi chu kỳ policy đề xuất K = 5 mẫu chunk 8 bước. Đường xanh là mẫu được chạy, đường đỏ là mẫu bị bỏ; hình trụ mờ là vùng cấm guard kiểm (cột nhận thức được + bán kính thân tay + biên). Bản MP4 1280×720: [`arm_closedloop.mp4`](docs/media/arm_closedloop.mp4). Ảnh camera trên cao là thứ duy nhất robot thấy. Tất cả là **mô phỏng** MuJoCo, chỉ minh hoạ, không phải kết quả thí nghiệm. Clip cũ [`arm_lift.gif`](docs/media/arm_lift.gif) chỉ là kế hoạch teacher script, không có guard. Xem [docs/media/README.md](docs/media/README.md).

<p align="center">
  <img src="docs/media/sim2d_cases.png" alt="Ba lượt trong mô phỏng 2D: K mẫu bất đồng dẫn tới takeover; guard bắt bước giật quá nhanh; lỗi trôi hướng, người sửa rồi trả quyền" width="760">
</p>

Phần 2D (TODO 1–9, TN A, B, E): K mẫu chunk của toy VLA, vật cản thật và vật cản nhận thức được, đường đi tô theo người cầm quyền. Bản động: [`sim2d_episode.gif`](docs/media/sim2d_episode.gif). Hình vẽ từ bản tham chiếu, chỉ minh hoạ.

## Phần nào là mô phỏng (ghi vào báo cáo)

Lab cố ý dùng bốn thứ thay thế để chạy được trên mọi máy. Mỗi thứ có một phần bonus đưa nó gần thực tế hơn, và vẫn còn giới hạn:

| Thay thế | Trong bài chính | Phần đưa gần thực tế hơn | Vẫn chưa phải |
|---|---|---|---|
| Policy | `toy_vla`: lấy mẫu có nhiễu và lỗi bơm vào | TN D: `EnsembleVLA`, 5 bộ hồi quy học từ dữ liệu expert, bất đồng = bất định epistemic | Mô hình vision-language-action thật |
| Detector (tay máy) | Ngưỡng màu + ảnh độ sâu trên ảnh render sạch | TN B: biên an toàn bù sai số bán kính cột (đo được 4,2 cm so với 3,0 cm thật) | Detector học được, ảnh có nhiễu thật |
| Người takeover | Expert script an toàn | Bonus `--operator`: `SurrogateOperator` có nhiễu, trễ phản xạ, lặp bước (theo IDA, arXiv 2409.15317) | Một người thật |
| Độ trễ | Tham số theo số tick | TN G: trễ suy ra từ chi phí đo bằng `time.perf_counter` trên máy bạn | Trễ đo trên robot; dòng SmolVLA-trên-Orin là **số báo cáo** trong tài liệu, không đo ở đây |

## Bước 0 · Cài đặt (10 phút)

Cần Python 3.10 trở lên. Mọi lệnh chạy từ `src/robot/`.

macOS / Linux:

```sh
cd src/robot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py fetch-models
python run_all.py check
```

Windows PowerShell:

```powershell
cd src\robot
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_all.py fetch-models
python run_all.py check
```

Nếu PowerShell chặn `Activate.ps1`, dùng `.\.venv\Scripts\python.exe` thay cho `python` trong mọi lệnh của nhánh, kể cả khi chạy test và bộ kiểm trước khi nộp. Mở terminal mới thì kích hoạt lại `.venv`.

`fetch-models` tải model Panda từ MuJoCo Menagerie một lần (khoảng 33 MB, commit cố định, kiểm hash) vào `src/robot/.cache/`. Nếu mạng phòng lab chậm, coach có thể chép sẵn thư mục `.cache/menagerie` và đặt biến `ROBOT_LAB_MODELS` trỏ tới đó. Lệnh `check` kiểm tra import các thư viện của TN C. Các bước mô phỏng có thể chạy ngoại tuyến sau khi cài thư viện và tải model.

`check` in phiên bản Python và NumPy, trạng thái TODO và kết quả import thư viện TN C. Trên starter, mọi TODO báo "chưa làm".

## TODO (sửa duy nhất `robot_lab/solution.py`)

Mỗi TODO nằm giữa `# BEGIN TODO n` và `# END TODO n`. Docstring của từng hàm là đặc tả; test trong `tests/test_todos.py` kiểm đúng đặc tả đó.

| TODO | Hàm | Việc cần làm | Điểm test |
|---|---|---|---|
| 1 | `check_contract` | Chunk hợp lệ khi là mảng hữu hạn đúng shape `(8, 2)` | 3 |
| 2 | `limit_reasons` | Lý do `speed` (bước dài hơn `VMAX`) và `workspace` (điểm ra ngoài `[LO, HI]`) | 4 |
| 3 | `seg_circle_distance`, `swept_collision` | Khoảng cách đoạn thẳng–tâm tròn; va chạm theo cả đoạn quét, không chỉ waypoint, có biên | 7 |
| 4 | `guard` | Gộp lý do, sắp xếp; chunk sai hợp đồng trả đúng `["contract"]`; thêm `stale` khi `age_ms > STALE_MS` | 5 |
| 5 | `chunk_uncertainty` | Max theo bước của khoảng cách trung bình từ K mẫu tới waypoint trung bình | 4 |
| 6 | `run_episode` | Vòng kín: quan sát (có trễ) → độ bất định > τ? → guard → takeover hoặc chạy `n_exec` bước; ghi sổ | 12 |
| 7 | `acc_uncertainty` | Bất định từ một mẫu: lệch giữa chunk mới và phần chồng lấp của chunk trước (ACC) | 4 |
| 8 | `hand_back` | `resume` trả `(belief, 0, False)`; `replan` quan sát lại, giữ `HOLD_STEPS` bước, trả `True`; khác thì `ValueError` | 6 |
| 9 | `takeover_segments` | Cắt các đoạn liên tiếp có nhãn takeover/repair, đầu mút phải không tính | 6 |
| 10 | `switch_jerk` | Jerk (sai phân bậc ba) tại các lần đổi quyền, trong cửa sổ `w = 3` | 4 |
| Bonus | `repair_chunk`, `blend_switch` | Sửa chunk cho qua guard thay vì takeover; làm mượt lúc đổi quyền | +1 (repair) |

Chạy test của một TODO: `python -m pytest -q -k todo3`. Test bonus bị skip cho tới khi bạn viết.

## Các thí nghiệm

Mọi thí nghiệm nhận `--mssv`; seed sinh từ MSSV. A, B, C chọn cấu hình trên **5 seed tuning** rồi báo trên **5 seed eval**. C2 và E chạy mọi điều kiện trên cả hai tập. Trước mỗi thí nghiệm chính phải ghi dự đoán (ít nhất 40 ký tự); dự đoán bị khoá khi thí nghiệm đã có kết quả.

| TN | Lệnh | Câu hỏi | IL |
|---|---|---|---|
| A | `tau` | Guard bật, quét τ ∈ {∞; 0,05; 0,02; 0,01}. Hạ τ đổi bao nhiêu va chạm lấy bao nhiêu takeover? | P2 |
| B | `margin` | Tắt độ bất định, quét biên guard ∈ {0; 0,025; 0,05; 0,08}. Guard một mình làm được gì? | P2 |
| C | `arm` | Tay Panda, cột thấy qua camera RGB-D: không guard / guard điểm / guard thân / thân + τ. C2: khối bị dời 4 cm khi tạm dừng, `resume` so với `replan` | P1, P2, P4 |
| E | `handback` | 2D, đích dời trong lần takeover đầu: `resume` so với `replan`, cộng đối chứng đích không dời | P4, P5 |
| D (bonus) | `ensemble` | Ensemble học được: bất đồng K = 5 so với ACC một mẫu, AUROC tách chunk lỗi, chi phí đo | P2 |
| F (bonus) | `jerk` | Jerk tại chỗ đổi quyền so với biên chunk thường | P4 |
| G (bonus) | `latency` | Trễ từ chi phí đo trên CPU của bạn so với một số báo cáo (SmolVLA trên Jetson Orin) | P2 |

TN C/C2 trên MuJoCo mất khoảng 4–5 phút trong lượt QA trên Windows. Thời gian phụ thuộc vào CPU. Các thí nghiệm 2D chạy nhanh hơn.

### Trình tự

Thay `MSSV_CUA_BAN` bằng MSSV thật và thay câu dự đoán mẫu bằng dự đoán của bạn. Mỗi dự đoán cần ít nhất 40 ký tự, nêu chỉ số, điều kiện và lý do.

```sh
python run_all.py predict A "Khi hạ tau, số takeover mỗi lượt có thể tăng vì nhiều chunk vượt ngưỡng bất định." --mssv MSSV_CUA_BAN
python run_all.py tau --mssv MSSV_CUA_BAN
python run_all.py predict B "Khi tăng biên của guard, số va chạm có thể giảm vì các chunk sát vật cản bị từ chối sớm hơn." --mssv MSSV_CUA_BAN
python run_all.py margin --mssv MSSV_CUA_BAN
python run_all.py predict C "Guard xét thân tay có thể giảm va chạm với cột vì khoảng hở cần tính cả bán kính thân tay." --mssv MSSV_CUA_BAN
python run_all.py arm --mssv MSSV_CUA_BAN
python run_all.py predict E "Khi đích dời trong takeover, lập kế hoạch lại có thể tăng số lượt tới đích vì robot nhận lại vị trí đích." --mssv MSSV_CUA_BAN
python run_all.py handback --mssv MSSV_CUA_BAN
```

Với bonus, chọn lệnh `ensemble`, `jerk`, `latency`, `margin --repair` hoặc `handback --operator` và truyền `--mssv` như trên. Xem [cách chạy lại từng bonus](SUBMISSION.md#chạy-lại-sau-khi-sửa-code).

## Lịch buổi học (3 giờ)

```mermaid
flowchart LR
    S["0:00 Cài đặt<br/>fetch-models, check"] --> G["0:10 Guard<br/>TODO 1–4"]
    G --> U["0:50 Bất định + vòng kín<br/>TODO 5–6"]
    U --> A["1:30 TN A, B<br/>predict → tau, margin"]
    A --> C["1:50 TN C trên tay Panda<br/>predict C → arm"]
    C --> E["2:10 Trao quyền + dữ liệu<br/>TODO 8–9, TN E"]
    E --> R["2:35 Báo cáo<br/>verify.py --rerun"]
```

TODO 7 và 10 làm sau buổi nếu chưa kịp (cần cho bonus D và F). Mốc chi tiết: [CHECKPOINTS.md](CHECKPOINTS.md).

## Báo cáo

Viết `report/individual/<MSSV>_<HoTen>.md` theo [mẫu Robot](../../report/individual/ROBOT-template.md). Lấy số từ `results.json` và `results/*.csv`, ghi rõ metric và điều kiện cho mọi so sánh, và nói rõ phần nào là mô phỏng.

## Lệnh tóm tắt

| Lệnh | Việc |
|---|---|
| `python run_all.py check` | Môi trường + TODO nào chạy được |
| `python run_all.py fetch-models` | Tải model Panda một lần |
| `python run_all.py predict A\|B\|C\|E "..." --mssv ...` | Ghi dự đoán trước thí nghiệm |
| `python run_all.py tau\|margin\|arm\|handback --mssv ...` | TN A, B, C (+C2), E |
| `python run_all.py ensemble\|jerk\|latency --mssv ...` | Bonus D, F, G |
| `python run_all.py all --mssv ... [--repair --operator --bonus]` | Chạy lại phần bắt buộc. `--repair` và `--operator` thêm từng biến thể. `--bonus` chạy cả D, F và G |
| `python -m pytest -q` | Test TODO |
| `python verify.py --rerun` | Kiểm tra trước khi nộp |

## Bản đồ thư mục

```text
robot_lab/solution.py     BẠN SỬA FILE NÀY (TODO 1–10, bonus)
robot_lab/world.py        thế giới 2D, toy VLA, expert, oracle (given)
robot_lab/experiments.py  các thí nghiệm, quy tắc choose (given)
robot_lab/extras.py       EnsembleVLA, SurrogateOperator, đo trễ, AUROC (given)
robot_lab/arm_bridge.py   TN C/C2 trên tay Panda (given)
robot_lab/sim/            mô phỏng MuJoCo chép từ track4-sim-resources (given)
run_all.py, verify.py     chạy thí nghiệm, kiểm bài (given)
tests/                    test TODO (given)
docs/media/               ảnh và clip minh hoạ, tools/render_media.py để tạo lại
```

## Nguồn

- Mô phỏng tay máy trong `robot_lab/sim/` chép và rút gọn từ `track4-sim-resources` của Trần Đình Minh Vương (CAIR, lead mảng làm dữ liệu cho Imitation learning from Demonstrations).
- Model Franka Emika Panda: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), Apache-2.0, commit `f054586a`.
- Bài đọc và trích dẫn: [docs/READING.md](../../docs/READING.md). Giấy phép: [NOTICE.md](../../NOTICE.md).
