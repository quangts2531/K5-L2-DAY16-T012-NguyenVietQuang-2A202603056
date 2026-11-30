# Day 16 · Đề A · Tìm thêm ảnh có người nhỏ bị bỏ sót

> **Mã nhóm (`group_id`):** `2A202603056` (nhóm `T012` · Trưởng nhóm: Nguyễn Việt Quang) · **Trạng thái:** `completed` · **Ngân sách chọn:** `K = 20` ảnh từ kho `169` ảnh chưa gán nhãn giả lập (COCO val2017 non-NoDerivs)

Bài nộp triển khai PoC khai thác dữ liệu lỗi (*targeted failure mining*) không dùng nhãn đích cho lỗi **bỏ sót người kích thước nhỏ (`height < 32 px`)** của detector nhẹ `yolo26n.pt` (mô phỏng mô hình biên/edge). Phương pháp đề xuất — **Bất đồng Teacher–Student (`yolo26m@640`) kết hợp ứng viên cận ngưỡng (`yolo26n@640`, `0,05 ≤ conf < 0,30`)** — được hiệu chỉnh độc lập trên tập `dev` (`n = 31`), khóa danh sách chọn trước khi mở nhãn, và đạt **14/20 (70,0%)** ảnh có lỗi mục tiêu trên kho ứng viên (`n = 169`), vượt đối chứng ngẫu nhiên (`seed = 16`: **1/20 = 5,0%**) **+65,0 điểm phần trăm** (`p = 0,000039`, Fisher's exact test hai phía).

## Cấu trúc bài nộp

- [`submission.json`](submission.json) — Cấu hình giao thức thử nghiệm chuẩn `day16-codex-v1` (track `A`, `status: completed`).
- [`data_manifest.csv`](data_manifest.csv) — Bảng kiểm kê quyền sử dụng, giấy phép, URL nguồn, SHA-256 checksum và phân vai (`pool=169`, `dev=31`, `excluded=100`) cho toàn bộ 300 ảnh đã rà soát.
- [`evidence/selected.csv`](evidence/selected.csv) — Danh sách khóa `K = 20` ảnh cho `baseline` và `K = 20` ảnh cho `proposed` kèm trạng thái `verified` (`true`/`false`) và đường dẫn minh chứng ảnh.
- [`src/calibrate_dev.py`](src/calibrate_dev.py) — Thử nghiệm & hiệu chỉnh phương pháp **chỉ trên tập `dev` (`n = 31`)**, không đọc kho `pool`.
- [`src/run_experiment.py`](src/run_experiment.py) — Chạy thực nghiệm hai pha chống rò rỉ nhãn: Pha 1 mù nhãn + khóa SHA-256 (`results/pool_rankings_locked.json`), Pha 2 mới mở nhãn COCO GT để xác minh.
- [`src/generate_visuals.py`](src/generate_visuals.py) — Vẽ biểu đồ kết quả PoC, lưới kiểm duyệt 20 ảnh cho từng phương pháp và các hình zoom minh họa TP/FP.
- [`src/validate_submission.py`](src/validate_submission.py) — Bộ kiểm tra tự động lược đồ JSON, tiêu đề CSV, tính nhất quán nhãn và quyền chia sẻ.
- [`figures/`](figures/) — 13 hình minh chứng được phép chia sẻ (chỉ sử dụng ảnh giấy phép Creative Commons non-NoDerivs kèm ghi nguồn).
- [`results/`](results/) — Log định lượng có thể kiểm toán (`dev_calibration.json`, `pool_rankings_locked.json`, `experiment_summary.json`).

---

## Khung báo cáo nộp bài

### Vấn đề và nghiên cứu

#### 1. Phạm vi và định nghĩa lỗi mục tiêu
Trong các hệ thống phát hiện đối tượng triển khai trên thiết bị biên (ADAS, giám sát đô thị, robot di động), mô hình nhẹ như `yolo26n.pt` (chạy ở độ phân giải `640×640`, ngưỡng tin cậy triển khai `conf ≥ 0,30`) thường đạt tốc độ cao nhưng suy giảm recall nghiêm trọng với **người ở xa hoặc kích thước nhỏ** do mất thông tin không gian qua các tầng downsampling.

Chúng tôi chốt định nghĩa lỗi mục tiêu trước khi đo như sau:
- **Mô hình cơ sở (base detector):** `yolo26n.pt` (`ultralytics 8.4.214`, `imgsz=640`, `conf ≥ 0,30`, NMS `IoU = 0,70`, lớp `person`).
- **Người nhỏ (small person):** Đối tượng ground-truth COCO lớp `person` (`category_id = 1`, `iscrowd = 0`) có chiều cao khung bao **`h < 32 px`** (nhất quán với ngưỡng kích thước nhỏ `32 px` trong chuẩn MS COCO và ví dụ đề A).
- **Ca bỏ sót (missed small person):** Một GT `person` thỏa `iscrowd = 0` và `h < 32 px` có độ chồng lớn nhất **`max IoU < 0,50`** so với mọi khung `person` do mô hình cơ sở dự đoán ở `conf ≥ 0,30`. Một ảnh thuộc kho ứng viên được xác minh là có lỗi mục tiêu (`verified = true`) khi chứa **ít nhất 1 ca bỏ sót** như trên.

#### 2. Cơ sở nghiên cứu kỹ thuật
Phương pháp được xây dựng dựa trên ba tài liệu kỹ thuật tin cậy:
1. **Lin et al. (ECCV 2014), *"Microsoft COCO: Common Objects in Context"*** — Chuẩn hóa phân loại kích thước đối tượng nhỏ (`small < 32² px`) và chỉ rõ độ khó đặc thù của đối tượng nhỏ bị che khuất một phần trong ảnh đời thực.
2. **Seung, Opper & Sompolinsky (COLT 1992), *"Query by Committee"*** & **Settles (2009), *"Active Learning Literature Survey"*** — Cơ sở lý thuyết cho việc khai thác mẫu khó không cần nhãn thông qua **bất đồng giữa các mô hình** (*disagreement sampling*) và **biên độ tin cậy thấp** (*uncertainty / near-threshold margin*).
3. **Akyon, Altinuc & Temizel (IEEE ICIP 2022), *"Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection (SAHI)"*** — Kỹ thuật cắt ô chồng lấn để tăng độ nhạy với vật thể nhỏ. Chúng tôi thử nghiệm trực tiếp SAHI trên tập `dev` và so sánh thực chứng với bất đồng toàn ảnh.

#### 3. Giả thuyết và lý do chọn phương pháp (hiệu chỉnh thuần trên tập `dev`)
**Giả thuyết:** Khi mô hình biên `yolo26n@640` bỏ sót người nhỏ ở ngưỡng `0,30`, tín hiệu chưa bị xóa sạch hoàn toàn — một mô hình teacher dung lượng lớn hơn (`yolo26m@640`) hoặc chính các dự đoán cận ngưỡng bị loại bỏ của `yolo26n` (`0,05 ≤ conf < 0,30`) vẫn tạo ra ứng viên `person` nhỏ chưa khớp với dự đoán cơ sở (`IoU < 0,50`). Xếp hạng kho chưa gán nhãn theo độ tin cậy của các ứng viên bất đồng này sẽ làm tăng mạnh mật độ ảnh lỗi so với lấy mẫu ngẫu nhiên.

Chúng tôi thử nghiệm 9 biến thể không dùng nhãn trên **riêng tập `dev` (`n = 31`, gồm `5/31 = 16,1%` ảnh có lỗi mục tiêu)**, hoàn toàn không chạm kho `pool` (chi tiết trong [`results/dev_calibration.json`](results/dev_calibration.json)):

| Phương pháp thử trên `dev` (`n = 31`, `5` ảnh lỗi) | Precision@5 | Precision@8 | Average Precision (AP) | Số ảnh có điểm > 0 | Nhận xét kỹ thuật |
| --- | :---: | :---: | :---: | :---: | --- |
| `s_mtile_raw` (SAHI 2×2 `yolo26m`, chưa lọc mép ô) | 3/5 | 4/8 | 0,7311 | 9 | Sinh box giả `< 36 px` do cắt ngang người lớn tại ranh giới ô |
| `s_mtile_clean` (SAHI 2×2 `yolo26m`, lọc box chạm mép ô) | 4/5 | 4/8 | 0,8476 | 4 | Tăng +0,1165 AP nhờ khử lỗi cắt ô, nhưng bỏ lọt 1 người thật nằm gần ranh giới |
| `s_m1280` (`yolo26m@1280` toàn ảnh) | 3/5 | 3/8 | 0,6757 | 3 | Thay đổi tỷ lệ đầu vào làm lệch phân phối tin cậy ở ảnh 640px |
| `s_n1280` (Tự bất đồng `yolo26n@1280` vs `640`) | 4/5 | 5/8 | 0,9667 | 6 | Hiệu quả dù chỉ dùng 1 mô hình, hơi tốn chi phí suy luận 4× pixel |
| `s_low` (Ứng viên cận ngưỡng `yolo26n` `0,05–0,30`, `h < 36 px`) | 4/5 | 5/8 | 0,9667 | 7 | Miễn phí tính toán (tận dụng cùng 1 lượt chạy base), bắt được 4/5 ở Top-5 |
| `s_m640` (Teacher `yolo26m@640` bất đồng, `h < 36 px`) | **5/5** | **5/8** | **1,0000** | 6 | Bắt trọn 5/5 ảnh lỗi ở Top-5, không bị nhiễu cắt ô |
| **`s_fusion_m640_low` (`0,70·s_m640 + 0,30·s_low`) — ĐÃ CHỌN** | **5/5** | **5/8** | **1,0000** | **8** | **Giữ AP = 1,0000 đồng thời mở rộng độ phủ ứng viên khác 0 cho ngân sách lớn (`K = 20`)** |

**Công thức chốt (tất định, `seed = null`):** Với mỗi ảnh chưa gán nhãn, gọi $\mathcal{B}$ là tập box `person` của `yolo26n@640` có `conf ≥ 0,30`. Xét tập ứng viên chưa khớp ($\max_{b \in \mathcal{B}} \text{IoU}(c, b) < 0,50$) có chiều cao $h(c) < 36\text{ px}$ (dự phòng biên sai số định vị $+4\text{ px}$ quanh ngưỡng mục tiêu $32\text{ px}$):
- $s_{\text{teacher}}$: độ tin cậy lớn nhất từ `yolo26m@640` (`conf ≥ 0,10`) trong tập ứng viên chưa khớp.
- $s_{\text{base\_low}}$: độ tin cậy lớn nhất từ `yolo26n@640` (`0,05 ≤ conf < 0,30`) trong tập ứng viên chưa khớp.
- **Điểm xếp hạng:** $\text{score} = 0,70 \cdot s_{\text{teacher}} + 0,30 \cdot s_{\text{base\_low}}$ (khi bằng điểm, ưu tiên $s_{\text{teacher}}$, $s_{\text{base\_low}}$, rồi `sample_id` tăng dần).

---

### Dữ liệu và quyền sử dụng

#### 1. Nguồn dữ liệu và phân chia tập
Chúng tôi sử dụng tập ảnh thực **COCO 2017 Validation** (tái sử dụng bản tải hợp lệ từ buổi học Day 10: `coco250` và `coco250_calib` cùng tệp nhãn chuẩn `instances_val2017.json`), gồm **300 ảnh** đã rà soát quyền sử dụng ở mức từng ảnh trong [`data_manifest.csv`](data_manifest.csv):

| Vai trò (`role`) | Nguồn gốc phân hoạch | Số ảnh | Giấy phép áp dụng | `rights_status` | `share_allowed` | Ghi chú quản trị |
| --- | --- | :---: | --- | :---: | :---: | --- |
| `pool` (kho ứng viên) | `coco250` (ID vị trí 1–250, lọc non-ND) | **169** | CC BY 2.0 (43), CC BY-SA 2.0 (23), CC BY-NC 2.0 (29), CC BY-NC-SA 2.0 (74) | `allowed` | `yes` | Tách nhãn trong Pha 1; chỉ mở nhãn sau khi khóa Top-20 |
| `dev` (phát triển) | `coco250_calib` (ID vị trí 501–550, lọc non-ND) | **31** | CC BY 2.0 (9), CC BY-NC 2.0 (10), CC BY-NC-SA 2.0 (12) | `allowed` | `yes` | Dùng duy nhất để hiệu chỉnh & chọn công thức xếp hạng |
| `excluded` (loại bỏ) | Ảnh NoDerivs từ cả 2 lô (`81 + 19`) | **100** | CC BY-ND 2.0 (19), CC BY-NC-ND 2.0 (81) | `review` | `no` | Loại khỏi thử nghiệm vì điều khoản NoDerivs hạn chế chia sẻ ảnh phái sinh có vẽ khung bao |
| **Tổng rà soát** | **COCO val2017** | **300** | **6 loại giấy phép Flickr Creative Commons** | — | — | **200 ảnh hoạt động (`dev + pool`), 100% có SHA-256 checksum** |

#### 2. Kiểm tra tách cảnh và chống rò rỉ
- `dev` (COCO ID `57238–63047`) và `pool` (COCO ID `139–26690`) hoàn toàn rời nhau theo `source_item_id`.
- Chạy kiểm tra trùng lặp cảm nhận **pHash 64-bit đôi một** trên toàn bộ $200$ ảnh hoạt động ($\binom{200}{2} = 19.900$ cặp): khoảng cách Hamming nhỏ nhất đạt **`14`** (không có cặp nào $\le 12$), xác nhận **0 cặp gần trùng** giữa `dev` và `pool` cũng như trong nội bộ `pool`. Do đó mỗi ảnh hoạt động ứng với một nhóm cảnh độc lập (`scene-coco-<id>`).

#### 3. Quyền sử dụng nhãn, mô hình và giới hạn dữ liệu
- **Nhãn COCO 2017:** Giấy phép **CC BY 4.0** (Microsoft COCO Consortium, `https://cocodataset.org/#termsofuse`).
- **Ảnh Flickr trong COCO:** Chỉ giữ các giấy phép cho phép mục đích học tập phi thương mại (`approved_use=lab`) và tạo hình phái sinh vẽ khung bao kèm ghi nguồn (`CC BY`, `CC BY-SA`, `CC BY-NC`, `CC BY-NC-SA`). Mọi hình trong `figures/` đều ghi rõ `COCO image_id` và URL giấy phép.
- **Trọng số mô hình:** `yolo26n.pt` và `yolo26m.pt` (Ultralytics, giấy phép **AGPL-3.0**, hợp lệ cho nghiên cứu/thực hành học thuật tại chỗ; không tải ảnh lên dịch vụ đám mây bên ngoài).
- **Giới hạn dữ liệu:** (i) Ảnh COCO thuộc miền đời thực tổng quát (giao thông, thể thao, sân bay, đường phố) chứ không riêng camera hành trình ADAS; (ii) COCO không cung cấp ID nhiếp ảnh gia/chuyến thu nên việc tách cảnh dựa trên độc lập `image_id` kết hợp kiểm tra pHash; (iii) Một số người rất nhỏ ở nền có thể chưa được gán nhãn đầy đủ trong COCO GT (phân tích chi tiết ở mục Lỗi).

---

### Cài đặt và chạy lại

#### 1. Phiên bản môi trường đã kiểm chứng
- **Hệ điều hành & phần cứng:** Windows 11, Python `3.10.11`, GPU NVIDIA GeForce RTX 3050 Laptop (CUDA `12.8`) — **chạy lại được hoàn toàn trên CPU** bằng tham số `--device cpu`.
- **Thư viện chính** (xem [`requirements.txt`](requirements.txt)): `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, `ultralytics 8.4.214`, `pillow 12.3.0`, `numpy 2.2.6`, `matplotlib 3.10.9`, `ImageHash 4.3.2`, `scipy 1.15.3`.

#### 2. Lệnh cài đặt và thứ tự chạy tái lập
```powershell
# 1. Tạo và kích hoạt môi trường ảo (hoặc dùng lại .venv từ Day 09)
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 2. (Tùy chọn) Chạy lại bước hiệu chỉnh thuần trên tập dev (n=31)
python src/calibrate_dev.py --device 0

# 3. Chạy thực nghiệm chính trên pool (n=169, K=20): Pha 1 khóa danh sách mù nhãn -> Pha 2 mở nhãn xác minh
python src/run_experiment.py --device 0

# 4. Sinh lại toàn bộ biểu đồ PoC và hình minh chứng TP/FP
python src/generate_visuals.py

# 5. Kiểm tra tự động lược đồ submission.json, data_manifest.csv, evidence/selected.csv
python src/validate_submission.py
```

#### 3. Bước chạy lại trực tiếp khi demo (~10–20 giây)
```powershell
python src/run_experiment.py --device 0
python src/validate_submission.py
```
Kết quả tái lập tất định phải cho ra cùng mã băm khóa danh sách `lock_sha256 = c3d59abbb26e0c8f639b460020c4014f1a6446fec28da6db394d77da9dfe57d8`, đối chứng `1/20` và đề xuất `14/20`, đồng thời `validate_submission.py` in `PASS: All Track A submission checks passed with 0 errors!`.

---

### Đối chứng và kết quả

#### 1. Điều kiện so sánh và chống rò rỉ
- **Đơn vị đánh giá (`evaluation_unit`):** Ảnh (`image`), trên cùng kho ứng viên `pool` gồm **169 ảnh** (169 nhóm cảnh độc lập) và cùng ngân sách **`K = 20` ảnh** (11,8% kích thước kho).
- **Đối chứng chính (`baseline`):** Chọn ngẫu nhiên không hoàn lại với `seed = 16` (`random.Random(16).sample` trên danh sách `sample_id` đã sắp xếp).
- **Bối cảnh kiểm tra độ vững (Monte Carlo):** Chạy thêm 10.000 lượt bốc ngẫu nhiên độc lập để đo kỳ vọng lý thuyết của đối chứng (tránh diễn giải quá mức nếu một seed đơn lẻ rơi thấp).
- **Khóa trước khi mở nhãn:** Pha 1 lưu [`results/pool_rankings_locked.json`](results/pool_rankings_locked.json) (SHA-256: `c3d59abbb26e...`) trước khi hàm `load_person_ground_truth()` đọc nhãn `pool`.

#### 2. Bảng kết quả định lượng

| Phương pháp | Số ảnh chọn (`K`) | Ảnh có lỗi mục tiêu (`verified=true`) | Tỷ lệ trúng (%) | Khoảng tin cậy Wilson 95% | Chênh lệch so với `seed=16` | Hệ số cải thiện | Bằng chứng |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **Đối chứng (`baseline`, `seed=16`)** | 20 | **1 / 20** | **5,0%** | [0,9%, 23,6%] | 0,0 điểm % | 1,00× | [`evidence/selected.csv`](evidence/selected.csv), [`figures/grid_baseline_top20.png`](figures/grid_baseline_top20.png) |
| *Tham chiếu: Kỳ vọng ngẫu nhiên (10.000 seed)* | *20* | *2,48 / 20* | *12,4%* | *— (tỷ lệ thật kho: 21/169 = 12,43%)* | *+7,4 điểm %* | *2,48×* | [`results/experiment_summary.json`](results/experiment_summary.json) |
| **Đề xuất (`proposed`, bất đồng Teacher + Low-Conf)** | **20** | **14 / 20** | **70,0%** | **[48,1%, 85,5%]** | **+65,0 điểm %** | **14,00×** *(5,64× so với kỳ vọng MC)* | [`evidence/selected.csv`](evidence/selected.csv), [`figures/grid_proposed_top20.png`](figures/grid_proposed_top20.png) |

**Các chỉ số kiểm chứng bổ sung:**
- **Kiểm định Fisher's exact test:** `p = 0,000039` (hai phía), `p = 0,000020` (một phía) — khác biệt có ý nghĩa thống kê rất cao ($p < 10^{-4}$).
- **Xác suất Monte Carlo** để lấy mẫu ngẫu nhiên đạt $\ge 14/20$: **`0 / 10.000` ($p < 0,0001$)**.
- **Recall@20 trên toàn kho:** Chỉ cần gán nhãn **20/169 ảnh (11,8%)**, phương pháp đề xuất đã thu hồi được **14/21 (66,7%)** tổng số ảnh lỗi người nhỏ tồn tại trong toàn bộ kho (`Full-pool AP = 0,7166` so với `0,1243` ngẫu nhiên).
- **Tính nhất quán mẫu trùng lặp:** Có 1 ảnh xuất hiện ở cả hai danh sách (`coco-000000017627`, hạng #7 của `baseline` và hạng #11 của `proposed`) và cùng nhận kết quả `verified = true`.
- **Giới hạn diễn giải (theo chuẩn Slide 51):** Kết quả trên chứng minh **hiệu quả chọn lọc dữ liệu lỗi** trong ngân sách gán nhãn cố định; **chưa tuyên bố tăng recall của mô hình sau huấn luyện lại** vì bước huấn luyện lại và đo trên tập `test` độc lập nằm ngoài phạm vi PoC này.

#### 3. Biểu đồ kết quả và minh họa trực quan (ảnh được phép chia sẻ)

![So sánh kết quả PoC giữa đối chứng và phương pháp đề xuất](figures/poc_comparison.png)

**Minh họa các ca Đúng (`verified = true`):**

1. **Hạng #01 — `coco-000000006040` (`score = 0,585`, 9 người nhỏ bị bỏ sót):** Hành khách ngồi sau cửa sổ tàu điện (`h = 9–32 px`). `yolo26n` bỏ sót hoàn toàn `0` phát hiện; `yolo26m` (`0,757`) cùng cận ngưỡng `yolo26n` (`0,186`) bắt chính xác loạt hành khách nhỏ.
   ![Minh họa True Positive hạng 1](figures/case_tp_rank01_coco-000000006040.png)

2. **Hạng #03 — `coco-000000013348` (`score = 0,506`, 6 người nhỏ bị bỏ sót):** Nhân viên mặt đất mặc áo phản quang đứng cạnh động cơ máy bay ở xa (`h = 6–21 px`). Mô hình cơ sở bỏ sót toàn bộ 6 người nhỏ; teacher `yolo26m` phát hiện chính xác với độ tin cậy `0,64–0,66`.
   ![Minh họa True Positive hạng 3](figures/case_tp_rank03_coco-000000013348.png)

3. **Hạng #07 — `coco-000000002006` (`score = 0,441`, 1 người nhỏ bị bỏ sót):** Cảnh xe buýt đô thị: `yolo26n` phát hiện tốt tài xế (`0,73`) và người đi bộ gần (`0,81`), nhưng bỏ sót đúng 1 người đi bộ ở xa sau cột đèn tín hiệu góc trái trên (`h = 24,1 px`). Cả teacher (`0,53`) và cận ngưỡng (`0,23`) đều khớp chính xác.
   ![Minh họa True Positive hạng 7](figures/case_tp_rank07_coco-000000002006.png)

4. **Hạng #11 (mẫu giao với Baseline #07) — `coco-000000017627` (`score = 0,381`, 2 người nhỏ bị bỏ sót):** Hai người đi bộ bị che khuất một phần phía sau xe hơi đỗ (`h = 22 px` và `30 px`), nằm giữa hai người lớn mà `yolo26n` đã phát hiện (`0,71` và `0,48`).
   ![Minh họa True Positive hạng 11](figures/case_tp_rank11_coco-000000017627.png)

*Xem toàn bộ 20 ảnh của từng phương pháp tại lưới kiểm duyệt:* [`figures/grid_proposed_top20.png`](figures/grid_proposed_top20.png) và [`figures/grid_baseline_top20.png`](figures/grid_baseline_top20.png).

---

### Phân tích lỗi và bước tiếp theo

#### 1. Kiểm duyệt bằng mắt toàn bộ 6 ca dương tính giả (False Positives) trong Top-20 đề xuất
Thay vì chỉ đếm tỷ lệ, chúng tôi mở ảnh zoom cho cả 6/20 ảnh có `verified = false` trong danh sách đề xuất và phân loại thành 3 nhóm nguyên nhân gốc:

| Hạng | `sample_id` | Điểm (`tm` / `low`) | Chiều cao ứng viên | Nguyên nhân gốc xác minh bằng mắt | Minh chứng |
| :---: | --- | :---: | :---: | --- | --- |
| #02 | `coco-000000007888` | 0,511 (`0,631` / `0,230`) | `14,2 px` | **Bóng tối bị cắt sát mép dưới ảnh** (ảnh đen trắng đồng hồ đường phố): cả teacher và base cận ngưỡng cùng ảo giác thành đầu người nhỏ sát viền khung. | [`case_fp_rank02`](figures/case_fp_rank02_coco-000000007888.png) |
| #13 | `coco-000000017031` | 0,340 (`0,387` / `0,230`) | `33,8 px` | **Nhận nhầm mảng mờ cận cảnh sát viền dưới** (cảnh hươu cao cổ): cả `yolo26n` lẫn `yolo26m` cùng nhầm khối mờ nâu/đen ở tiền cảnh thành đầu người (`33,8 px`, nằm trong biên dự phòng `32–36 px`). | [`case_fp_rank13`](figures/case_fp_rank13_coco-000000017031.png) |
| #17 | `coco-000000015272` | 0,263 (`0,375` / `0,000`) | `14–28,8 px` | **Vật thể/nhiễu bị cắt sát mép dưới** dưới tán hoa anh đào (`y2 = 640`), không có người trong GT. | [`case_fp_rank17`](figures/case_fp_rank17_coco-000000015272.png) |
| #18 | `coco-000000015660` | 0,258 (`0,252` / `0,271`) | `7,8 px` | **Siêu nhỏ dưới ngưỡng gán nhãn thực tế (`< 10 px`):** hai chấm người lướt ván cực xa trên đường chân trời (`7–8 px`), nhỏ hơn mức người gán nhãn COCO đánh dấu. | [`case_fp_rank18`](figures/case_fp_rank18_coco-000000015660.png) |
| #20 | `coco-000000002473` | 0,226 (`0,286` / `0,086`) | `9,1 px` | **Nhiễu kết cấu siêu nhỏ (`< 10 px`):** mảng màu đỏ-đen dài `9,1 px` trong rặng thông cạnh vận động viên trượt tuyết đã được base bắt đúng. | [`case_fp_rank20`](figures/case_fp_rank20_coco-000000002473.png) |
| **#14** | **`coco-000000006723`** | **0,326 (`0,411` / `0,128`)** | **`22,6 px`** | **Thiếu sót nhãn gốc COCO (GT omission):** Ảnh phóng to cho thấy **một người đi bộ thật (`22,6 px`)** đang bước cạnh cột đèn bên kia đường nhưng không có trong `instances_val2017.json`. Chúng tôi vẫn giữ nguyên `verified = false` theo đúng quy tắc tự động đã khóa để đảm bảo tính khách quan. | [`case_fp_rank14`](figures/case_fp_rank14_coco-000000006723.png) |

![Minh họa False Positive hạng 2 — nhiễu bóng tối sát mép ảnh](figures/case_fp_rank02_coco-000000007888.png)
![Minh họa False Positive hạng 14 — người đi bộ thật bị sót nhãn trong COCO GT](figures/case_fp_rank14_coco-000000006723.png)

#### 2. Phân tích 7 ca bỏ sót (False Negatives — ảnh lỗi xếp ngoài Top-20)
Hậu kiểm trên 7/21 ảnh lỗi còn lại trong `pool` cho thấy:
- `coco-000000005586` (`score = 0,2209`, 9 người nhỏ `6–20 px`) đứng sát ngay hạng #21 (chỉ kém hạng #20 đúng `0,0054`).
- **Điểm mù chung cùng họ kiến trúc (*shared blind spot*):** Có **3 ảnh** (`coco-000000001761`, `coco-000000015335`, `coco-000000025181`) nhận `score = 0,000` vì **cả `yolo26n` lẫn `yolo26m`** đều không sinh nổi ứng viên nào (`conf < 0,05` / `< 0,10`). Nguyên nhân là hai mô hình thuộc cùng dòng kiến trúc YOLO26 và cùng phân phối dữ liệu huấn luyện nên có tương quan lỗi ở các ca cực nhỏ (`7–13 px`) hoặc bị che khuất nặng.

#### 3. Hướng xử lý và bước kiểm chứng tiếp theo
1. **Bộ lọc hình học sau suy luận (nhắm vào 5/6 ca FP):** Loại ứng viên quá nhỏ (`h < 10 px`) và giảm trọng số các box chạm viền dưới (`y2 ≥ H - 2 px`). Cần kiểm chứng quy tắc lọc này trên một tập `val`/`test` mới độc lập, không đánh giá ngược lại trên chính `pool` đã mở nhãn.
2. **Giảm điểm mù chung bằng bất đồng khác họ (*cross-family committee*):** Bổ sung một detector khác họ kiến trúc (như RT-DETR hoặc Faster R-CNN FPN) kết hợp truy hồi embedding từ các ca lỗi đã biết để bắt những ảnh mà cả họ YOLO26 cùng bỏ sót.
3. **Vòng kiểm duyệt người–máy & kiểm chứng huấn luyện lại:** Đưa Top-`K` qua bước gán nhãn người thật (xử lý được các ca sót nhãn gốc như `coco-000000006723`), sau đó fine-tune `yolo26n` và đo sự thay đổi `AP_small` / `Recall_small` trên tập `test` hoàn toàn tách biệt.

---

### Demo và đóng góp

#### 1. Đóng góp thành viên (Mã nhóm `2A202603056` / `T012` — nhánh `2A202603073`)
| Thành viên | MSHV / GitHub | Phụ trách chính |
| --- | --- | --- |
| Nguyễn Việt Quang *(Trưởng nhóm)* | `2A202603056` / `quangts2531` | Điều phối nhóm `T012`, quản lý kho GitHub `K5-L2-DAY16-T012-NguyenVietQuang-2A202603056`, phân nhánh và tổng hợp bài nộp. |
| Nguyễn Trường Giang | `2A202603073` / `GlennQuagmiree` | Thiết kế giao thức chống rò rỉ cho Đề A, kiểm kê bản quyền & pHash 300 ảnh, lập trình pipeline (`calibrate_dev.py`, `run_experiment.py`, `generate_visuals.py`, `validate_submission.py`), phân tích lỗi 6 ca FP & 7 ca FN và hoàn thiện báo cáo. |

#### 2. Kịch bản demo nhanh (3 phút)
1. **Chứng minh quản trị & không rò rỉ:** Mở `data_manifest.csv` (chỉ ra 100 ảnh NoDerivs bị đưa vào `excluded`) và `results/pool_rankings_locked.json` (hash khóa danh sách trước khi mở nhãn).
2. **Chạy lại trực tiếp:** Thực thi `python src/run_experiment.py --device 0` và `python src/validate_submission.py` để xác nhận tái lập khớp 100% (`1/20` vs `14/20`, `PASS`).
3. **Giải thích trực tiếp 1 ca đúng & 2 ca sai đặc trưng:**
   - Ca đúng tiêu biểu: `coco-000000002006` (`figures/case_tp_rank07_coco-000000002006.png`) — `yolo26n` bắt 2 người gần nhưng bỏ sót người đi bộ `24 px` sau cột đèn.
   - Ca sai ảo giác mép ảnh: `coco-000000007888` (`figures/case_fp_rank02_coco-000000007888.png`) — bóng tối `14 px` bị cắt sát cạnh dưới gây ảo giác đồng thời cho cả hai mô hình.
   - Ca sai do sót nhãn gốc: `coco-000000006723` (`figures/case_fp_rank14_coco-000000006723.png`) — người đi bộ thật `22,6 px` không có trong COCO GT nhưng vẫn giữ `verified = false` theo đúng kỷ luật khóa quy tắc trước khi đo.
