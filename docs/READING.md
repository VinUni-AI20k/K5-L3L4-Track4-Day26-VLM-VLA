# Đọc thêm Day 26

Đánh dấu **[lab]** là bài mà code của lab dùng trực tiếp. Còn lại để đọc nền.

## Policy kiểu VLA và chunk hành động

- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT), arXiv 2304.13705. Nguồn gốc của chunk hành động chạy vòng hở, giống `H = 8` trong `world.py`.
- Chi et al., *Diffusion Policy*, arXiv 2303.04137. Policy sinh nhiều mẫu, tiền đề cho bất đồng K mẫu (TODO 5).
- Kim et al., *OpenVLA*, arXiv 2406.09246, và Black et al., *π0*, arXiv 2410.24164. Hai VLA mở dùng làm mốc khi bàn về giới hạn "policy không phải VLA thật".
- Shukor et al., *SmolVLA*, arXiv 2506.01844. VLA nhỏ chạy được trên phần cứng rẻ.
- **[lab]** arXiv 2611.36267: số độ trễ SmolVLA trên Jetson Orin dùng ở bonus G (số báo cáo, không đo).

## Độ bất định và cổng an toàn

- Lakshminarayanan et al., *Deep Ensembles*, arXiv 1612.01474. Nền cho bonus D (ensemble học được, ACC).
- Hoque et al., *ThriftyDAgger*, arXiv 2109.08273. Dùng độ mới lạ và rủi ro để quyết định khi nào xin người can thiệp.

## Takeover, trao quyền và dữ liệu

- Kelly et al., *HG-DAgger*, arXiv 1810.02890. Người giám sát giành quyền, dữ liệu của đoạn takeover dùng để học lại.
- **[lab]** IDA, arXiv 2409.15317: mô hình lỗi của người vận hành dùng cho `SurrogateOperator`.
- Hugging Face LeRobot (github.com/huggingface/lerobot): định dạng dữ liệu theo khung, nơi nhãn quyền điều khiển của TODO 9 có thể được lưu thành một cột.

## Nhánh AV · lái xe hai hệ

- Tian et al., *DriveVLM: The Convergence of Autonomous Driving and Large Vision-Language Models*, arXiv 2402.12289. Kiến trúc hai hệ: VLM chậm ra meta-action, bộ lập kế hoạch cổ điển chạy nhanh; giống ToyVLM + Executor của lab.
- Kahneman, *Thinking, Fast and Slow* (2011). Nguồn của cách gọi "hệ 1 / hệ 2".
- Hoque et al., *ThriftyDAgger* (ở trên) và Kelly et al., *HG-DAgger*: cổng độ bất định và dữ liệu takeover, dùng lại cho TN A và E.
- **[lab]** AI20K-AV-SIM (anh Mậu Dũng, MIT): mô phỏng `drive_course`, danh sách vật thể có nhiễu và chấm điểm dùng trong `avsim/`.

## Câu hỏi gợi ý khi đọc

1. Độ bất định của chunk đo được lỗi gì, bỏ sót lỗi gì? So với kết quả TN A.
2. Vì sao một VLA thật cần guard theo thân chứ không chỉ theo đầu công cụ? So với TN C.
3. Dữ liệu từ đoạn takeover lệch phân phối thế nào? So với TN E.
4. (AV) Một VLM thật trả lời trễ 1 s thì đề xuất của nó còn dùng được bao lâu? So với TN C.
