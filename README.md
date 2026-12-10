<p align="center">
  <img src="docs/assets/hero.svg" alt="VLM/VLA có người giám sát · Track 4 · Day 26" width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-2e548a?style=flat-square">
  <img alt="Buổi" src="https://img.shields.io/badge/bu%E1%BB%95i-3%20gi%E1%BB%9D-1a3355?style=flat-square">
  <img alt="Phần cứng" src="https://img.shields.io/badge/CPU-kh%C3%B4ng%20c%E1%BA%A7n%20GPU-2f8f5b?style=flat-square">
  <img alt="Track" src="https://img.shields.io/badge/AI20K-Track%204%20%C2%B7%20Day%2026-667085?style=flat-square">
</p>

<h3 align="center">VLM/VLA có người giám sát:<br><em>khi policy đoán sai mà vẫn rất tự tin, ai phát hiện và ai cầm lái?</em></h3>

---

**Day 26 (12/12/2026) · CS11 VLM/VLA · Bài nộp cá nhân, hạn 23:59 12/12/2026 (UTC+7).** Chọn **Robot** hoặc **AV** làm nhánh chính.

Bạn không huấn luyện VLA. Bạn xây **runtime an toàn** quanh một policy kiểu VLA:

- đo độ bất định của đề xuất từ K mẫu;
- viết guard kiểm đề xuất bằng cảm biến trước khi chạy;
- cho người cầm lái (takeover) khi guard từ chối hoặc policy không chắc;
- trao quyền lại (hand-back): chạy tiếp kế hoạch cũ hay hỏi lại policy;
- gắn nhãn ai cầm lái cho từng khung, để cắt dữ liệu kiểu LeRobot.

Cả hai nhánh chạy trên CPU laptop. Chọn tham số trên seed tuning, báo số trên seed eval, và giải thích bằng số đo vì sao một thiết lập thắng hay thua.

| Nhánh Robot · policy kiểu VLA, tay Franka | Nhánh AV · lái hai hệ trên AI20K-AV-SIM |
|---|---|
| <img src="src/robot/docs/media/arm_closedloop.gif" alt="Tay Franka Panda trong MuJoCo chạy vòng kín TN C: K mẫu chunk của policy, vùng cấm quanh cột xanh, người vận hành cầm lái khi K mẫu bất đồng hoặc guard từ chối, cuối cùng nhấc được khối đỏ" width="420"> | <img src="src/av/docs/media/av_closedloop.gif" alt="AV-SIM vòng kín: K mẫu đề xuất của hệ 2 và độ bất đồng u so với τ, checklist guard đọc cảm biến, ảnh nhìn từ trên tô đỏ làn bị từ chối; người lái cầm lái rồi trả quyền. Xe ma xanh ngọc là cùng seed không giám sát và va chạm lúc 13,6 s" width="420"> |
| <img src="src/robot/docs/media/arm_closedloop_still.png" alt="Khung hình MuJoCo: lỗi spike làm một bước giật, K mẫu vẫn đồng thuận nên u dưới τ, guard từ chối vì bước quá nhanh và người vận hành cầm lái" width="420"> | <img src="src/av/docs/media/av_closedloop_still.png" alt="Khung hình AV-SIM lúc t = 13,8 s: hệ 2 lái, K mẫu đồng thuận, guard qua hết; xe ma không giám sát đã va chạm, banner đỏ báo va chạm tại 13,6 s" width="420"> |
| Vòng kín TN C trên tay Franka: mỗi chu kỳ policy đề xuất K mẫu chunk; K mẫu bất đồng (u > τ) hoặc guard từ chối (bước quá nhanh, sát cột tính cả thân tay) thì người vận hành cầm lái. Ảnh dưới: lỗi spike, u thấp nhưng guard bắt được. Thanh dưới: xanh = VLA, cam = người | Vòng kín trên AV-SIM: hệ 2 (VLM chậm) đề xuất K mẫu; cổng τ chặn khi K mẫu bất đồng, guard đọc cảm biến và từ chối khi làn đích không có hoặc có xe; người lái cầm lái rồi trả quyền. Xe ma xanh ngọc: cùng seed nhưng không giám sát, va chạm lúc 13,6 s. Thanh dưới: xanh = hệ 2, cam = người |

Clip tay Franka quay từ phần MuJoCo của nhánh Robot (mô phỏng chép từ `track4-sim-resources`), chạy lại một lượt TN C của bản tham chiếu (seed 3, τ 0,02). Ảnh và clip AV quay từ trình xem của AI20K-AV-SIM (tác giả: anh Mậu Dũng, MIT), chạy lại một lượt của bản tham chiếu (seed 7, τ 0,4) cùng lượt không giám sát của cùng seed làm xe ma. Mọi hình là **mô phỏng**, chỉ minh hoạ cảnh, không phải kết quả thí nghiệm.

## Chọn nhánh

| | Nhánh Robot · policy kiểu VLA | Nhánh AV · lái hai hệ |
|---|---|---|
| Thư mục | [`src/robot/`](src/robot/README.md) | [`src/av/`](src/av/README.md) |
| Bối cảnh | Toy VLA sinh chunk 8 bước trong phòng 2D có vật cản; tay Franka Panda trong MuJoCo thấy cột qua camera RGB-D | `ToyVLM` (hệ 2, chậm) đề xuất `KEEP / LEFT / RIGHT / SLOW`, `Executor` (hệ 1, 20 Hz) lái trên cao tốc `drive_course` |
| Bạn viết | Guard theo đoạn quét, độ bất định K mẫu và ACC, vòng kín, hand-back, cắt đoạn takeover, jerk lúc đổi quyền | Guard hợp đồng, quan sát cũ, làn, TTC; cổng τ; vòng kín; hand-back; cắt đoạn takeover; jerk lúc đổi quyền |
| Thí nghiệm chính | A. Quét τ. B. Quét biên guard. C. Tay Panda: guard điểm / thân / thân + τ, C2 khối bị dời. E. `resume` so với `replan` | A. Quét τ, AUROC theo loại lỗi. B. 6 thiết kế guard. C. Độ trễ hệ 2 × cổng tuổi quan sát. E. `resume` so với `replan` |
| Số TODO | 10 · 4 thí nghiệm chính · 5 mục bonus | 10 · 4 thí nghiệm chính · 3 mục bonus |
| Bonus | D ensemble học được, F jerk, G trễ đo trên CPU, sửa chunk, operator có lỗi | Giảm tốc thay takeover, D cửa sổ nhãn, F jerk |
| Cần | Cài `requirements.txt` (NumPy, pytest, MuJoCo, Pillow, SciPy) và tải model Panda một lần (khoảng 33 MB) | Cài `requirements.txt` (NumPy, pytest). Mô phỏng chạy ngoại tuyến sau khi cài |
| Nguồn mã | Mô phỏng 2D viết riêng cho lab; tay máy rút gọn từ `track4-sim-resources` | AI20K-AV-SIM (tác giả: anh Mậu Dũng), MIT licence, xem [NOTICE](NOTICE.md) |
| Rubric | 100: 55 TODO qua test · 10 TN A+B · 10 TN C · 15 TN E · 10 báo cáo, bonus +10 (tối đa 100) | như Robot |
| Tên repo nộp | `K5-<Level>-DAY26-HoVaTen-MSSV-VLMVLA-ROBOT` | `K5-<Level>-DAY26-HoVaTen-MSSV-VLMVLA-AV` |

Gợi ý chọn:

- Thích tay máy, camera và chunk hành động thì chọn **Robot**.
- Thích xe, luật giao thông và bài toán hai hệ nhanh/chậm thì chọn **AV**.

Không nhánh nào dễ hơn hẳn.

> Đây là tài liệu hỗ trợ học tập của Track 4. Các con số và ngưỡng là khuyến nghị cho buổi lab, không phải yêu cầu đánh giá chính thức của chương trình. Mọi kết quả là kết quả **mô phỏng**. Nhánh Robot: policy không phải VLA thật, detector là ngưỡng màu, người vận hành là bộ lập kế hoạch script. Nhánh AV: hệ 2 là VLM đồ chơi tiêm lỗi, người lái là expert script, giao thông chạy theo kịch bản. Độ trễ là số đặt sẵn, đo trên CPU hoặc lấy từ bài báo.

## Bắt đầu

1. Fork [repo đề Day 26](https://github.com/VinUni-AI20k/K5-L3L4-Track4-Day26-VLM-VLA), để fork **Public** và đặt tên theo [mẫu của nhánh chính](SUBMISSION.md#tên-repo). Thay `<Level>` bằng `L3` hoặc `L4` theo lớp của bạn.
2. Clone từ URL HTTPS của fork. Thay `TAI_KHOAN` và `TEN_FORK` bằng tài khoản và tên fork đã đặt.

   ```sh
   git clone https://github.com/TAI_KHOAN/TEN_FORK.git
   cd TEN_FORK
   ```

3. Từ thư mục gốc fork, mở [hướng dẫn Robot](src/robot/README.md#bước-0--cài-đặt-10-phút) hoặc [hướng dẫn AV](src/av/README.md#bước-0--cài-đặt-5-phút) để vào thư mục nhánh và cài môi trường.

## Lịch buổi học (3 giờ)

**Nhánh Robot**

```mermaid
flowchart LR
    S["0:00 Cài đặt<br/>fetch-models, check"] --> G["0:10 Guard<br/>TODO 1–4"]
    G --> U["0:50 Bất định + vòng kín<br/>TODO 5–6"]
    U --> A["1:30 TN A, B<br/>predict → tau, margin"]
    A --> C["1:50 TN C trên tay Panda<br/>predict C → arm"]
    C --> E["2:10 Trao quyền + dữ liệu<br/>TODO 8–9, TN E"]
    E --> R["2:35 Báo cáo<br/>verify.py --rerun"]
```

**Nhánh AV**

```mermaid
flowchart LR
    S["0:00 Cài đặt<br/>check"] --> G["0:05 Guard<br/>TODO 1–5"]
    G --> U["0:50 Vòng kín + trao quyền<br/>TODO 6–7"]
    U --> A["1:35 TN A, B, C<br/>predict → tau, guard, stale"]
    A --> E["2:00 Dữ liệu + TN E<br/>TODO 8–9, handback"]
    E --> R["2:35 Báo cáo<br/>verify.py --rerun"]
```

Xem [checkpoint của nhánh bạn chọn](CHECKPOINTS.md).

## Tài liệu từng nhánh

| | Robot | AV |
|---|---|---|
| Hướng dẫn | [README](src/robot/README.md) | [README](src/av/README.md) |
| Checkpoint 3 giờ | [CHECKPOINTS](src/robot/CHECKPOINTS.md) | [CHECKPOINTS](src/av/CHECKPOINTS.md) |
| Rubric | [RUBRIC](src/robot/RUBRIC.md) | [RUBRIC](src/av/RUBRIC.md) |
| Nộp bài | [SUBMISSION](src/robot/SUBMISSION.md) | [SUBMISSION](src/av/SUBMISSION.md) |
| Quy tắc riêng | [RULES](src/robot/RULES.md) | [RULES](src/av/RULES.md) |
| Mẫu báo cáo | [ROBOT-template](report/individual/ROBOT-template.md) | [AV-template](report/individual/AV-template.md) |
| Đọc thêm (không code) | [READING](docs/READING.md): VLA, chunk hành động, lái xe hai hệ, độ bất định, takeover, dữ liệu LeRobot | |

## Luật chơi

Bản đầy đủ: [quy tắc chung](RULES.md) và quy tắc riêng của nhánh.

> [!IMPORTANT]
> - **Seed cá nhân theo MSSV.** Mọi lệnh chạy thí nghiệm nhận `--mssv`. Seed tuning và seed eval sinh từ MSSV của bạn, nên bài của mỗi người khác nhau.
> - **Ghi dự đoán trước khi chạy.** Mỗi thí nghiệm chính cần `predict` ít nhất 40 ký tự; dự đoán bị khoá khi thí nghiệm đã có kết quả.
> - **Chọn trên seed tuning, báo trên seed eval.** Dùng seed eval để chọn τ, biên hay guard thì bài bị giới hạn ở 60 điểm.
> - **Mọi so sánh phải ghi rõ metric và điều kiện.** Câu "replan tốt hơn" thiếu metric (va chạm, takeover/lần, reject sau hand-back…) và điều kiện (τ, guard, độ trễ, lúc ép…), nên không được tính điểm.
> - **Lấy số đo từ file kết quả do code nộp sinh ra.** Không sửa tay file kết quả, không sửa hay xoá test, không sửa `verify.py` hay các file ghi "given".
> - Không commit token, mật khẩu hay khoá API.

## Nộp bài

Nộp bài của nhánh chính theo [hướng dẫn nộp](SUBMISSION.md). Trước khi nộp, chạy `python verify.py --rerun` trong thư mục nhánh.

## Bản đồ repo

```text
README.md              trang này
CHECKPOINTS.md         các mốc thực hành của hai nhánh
RUBRIC.md              tiêu chí chấm
RULES.md               quy tắc chung
SUBMISSION.md          tên fork, các tệp cần nộp và hạn nộp
NOTICE.md              nguồn mã và giấy phép
src/robot/             nhánh Robot, làm TODO trong robot_lab/solution.py
src/av/                nhánh AV, làm TODO trong av_lab/solution.py
report/individual/     mẫu báo cáo Robot và AV
docs/                  bài đọc thảo luận và ảnh bìa
```

<details>
<summary><b>Lỗi thường gặp</b></summary>

| Triệu chứng | Nguyên nhân | Cách gỡ |
|---|---|---|
| `No such file or directory: requirements.txt` | chạy ở thư mục gốc | `cd src/robot` hoặc `cd src/av` trước |
| PowerShell chặn `Activate.ps1` | chính sách chạy script của Windows | dùng thẳng `.\.venv\Scripts\python.exe` thay cho `python` |
| Test TODO báo `NotImplementedError` | chưa làm TODO đó | bình thường trên bản đề, làm xong TODO thì test chuyển PASS |
| `ModuleNotFoundError: robot_lab` / `av_lab` / `avsim` | chạy script từ sai thư mục | mọi lệnh chạy từ trong `src/robot/` hoặc `src/av/` |
| Nhánh Robot báo thiếu model Panda | chưa chạy `fetch-models` | `python run_all.py fetch-models` một lần khi có mạng |
| Báo thiếu dự đoán | chưa ghi dự đoán cho thí nghiệm sắp chạy | ghi `predict` cho đúng thí nghiệm theo README của nhánh, rồi chạy lại |
| `verify.py` báo `solution_sha` lệch | code đã đổi sau khi sinh kết quả | chạy lại các thí nghiệm (`run_all.py all --mssv ...`) rồi kiểm lại |
| Ít takeover hơn nhưng va chạm nhiều hơn | nếu mọi test đều PASS thì có thể không phải lỗi code, mà là hiện tượng bài muốn bạn đo | ghi vào báo cáo kèm số đo và cơ chế bạn đề xuất |

</details>

## Ghi công

- **Nhánh AV:** gói `src/av/avsim/` lấy nguyên từ **AI20K-AV-SIM (tác giả: anh Nguyễn Mậu Dũng)**, MIT licence, "Copyright (c) 2026 av-sim contributors", commit `e1486df`. `av_lab/scaffold.py` gồm các hàm phụ từ lab AV Day 25 của anh Dũng, không chứa lời giải. Ảnh và clip AV quay từ trình xem của AI20K-AV-SIM.
- **Nhánh Robot:** mô phỏng 2D và toy VLA viết riêng cho lab bằng numpy. Mô phỏng tay máy trong `src/robot/robot_lab/sim/` chép và rút gọn từ `track4-sim-resources`, do **Trần Đình Minh Vương (CAIR, lead mảng làm dữ liệu cho Imitation learning from Demonstrations)** phát triển. Model Franka Panda từ MuJoCo Menagerie (Google DeepMind, Apache-2.0).
- Chi tiết từng tệp: [NOTICE.md](NOTICE.md).

VinUniversity · AI20K · Track 4.

## Góp ý bài lab

- **L3:** mở [Form góp ý K5](https://docs.google.com/forms/d/e/1FAIpQLSd8Mh7YkGEn-hnaePgbli4KqJ8-rkzCrFOIjr3YyCcrDs1UHA/viewform), chọn **Track 4** và **L3 · Day26**.
- **L4:** form chưa có mục L4 · Day26. Gửi góp ý qua kênh lớp, ghi **L4 · Day26 · Track 4 · VLM/VLA**.
