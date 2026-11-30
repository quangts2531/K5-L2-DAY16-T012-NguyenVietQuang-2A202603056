# Day 16 · Đề A · Tìm thêm ảnh có người nhỏ bị bỏ sót

> **Mã nhóm (`group_id`):** `2A202603056` (nhóm `T012` · Trưởng nhóm: Nguyễn Việt Quang) · **Trạng thái:** `completed` · **Ngân sách chọn:** `K = 20` ảnh từ kho `169` ảnh chưa gán nhãn giả lập (COCO val2017 non-NoDerivs)

Bài nộp triển khai PoC khai thác dữ liệu lỗi (*targeted failure mining*) không dùng nhãn đích cho lỗi **bỏ sót người kích thước nhỏ (`height < 32 px`)** của detector nhẹ `yolo26n.pt` (mô phỏng mô hình biên/edge). Phương pháp đề xuất — **Bất đồng Teacher–Student (`yolo26m@640`) kết hợp ứng viên cận ngưỡng (`yolo26n@640`, `0,05 ≤ conf < 0,30`)** — được hiệu chỉnh độc lập trên tập `dev` (`n = 31`), khóa danh sách chọn bằng SHA-256 trước khi mở nhãn, và đạt **14/20 (70,0%)** ảnh có lỗi mục tiêu trên kho ứng viên (`n = 169`), vượt đối chứng ngẫu nhiên (`seed = 16`: **1/20 = 5,0%**) **+65,0 điểm phần trăm** (`p = 0,000039`, Fisher's exact test hai phía). Ngoài bài chính, bài nộp hoàn thành trọn vẹn **Thử thách bổ sung (+15 điểm)** gồm so sánh 6 phương pháp bổ sung, phân tích ảnh hưởng từng thành phần (*ablation*), 30 seed ngẫu nhiên, 10.000 lượt Monte Carlo và 2.000 lượt bootstrap.

## Cấu trúc bài nộp & Đối chiếu tiêu chí chấm (Slide 53–54)

| Tệp / Thư mục | Vai trò trong PoC | Tiêu chí Slide 53–54 đáp ứng |
| --- | --- | --- |
| [`submission.json`](submission.json) | Cấu hình giao thức chuẩn `day16-codex-v1` (`group_id=2A202603056`, `track=A`, `status=completed`) | Mã & cách chạy, PoC & đối chứng |
| [`data_manifest.csv`](data_manifest.csv) | Kiểm kê 300 ảnh (URL, giấy phép, `source_item_id`, SHA-256, `role`, `group_id`) | Thông tin dữ liệu & quyền sử dụng (20đ) |
| [`evidence/selected.csv`](evidence/selected.csv) | Danh sách khóa 20 ảnh `baseline` + 20 ảnh `proposed`, `verified` (`true`/`false`), link ảnh chứng minh | Kiểm chứng & phân tích lỗi (25đ) |
| [`requirements.txt`](requirements.txt) | Phiên bản thư viện cố định đã kiểm chứng (`Python 3.10.11`, `torch 2.11.0`, `ultralytics 8.4.214`...) | Mã & cách chạy (Slide 53 mục 01) |
| [`src/download_sample_data.py`](src/download_sample_data.py) | Script tải lại 200 ảnh CC non-ND công khai từ COCO val2017 & kiểm tra khớp SHA-256 trên máy sạch/Colab | Tái lập PoC không cần đính kèm ảnh gốc |
| [`src/calibrate_dev.py`](src/calibrate_dev.py) | Hiệu chỉnh & ablation 9 biến thể **chỉ trên tập `dev` (`n = 31`)**, không đọc kho `pool` | Chống rò rỉ nhãn tập kiểm tra |
| [`src/run_experiment.py`](src/run_experiment.py) | Thực nghiệm hai pha: Pha 1 khóa danh sách mù nhãn (`pool_rankings_locked.json`) → Pha 2 mở nhãn xác minh | PoC & đối chứng (25đ) |
| [`src/generate_visuals.py`](src/generate_visuals.py) | Vẽ biểu đồ PoC, lưới kiểm duyệt Top-20 và 10 ảnh zoom minh họa TP/FP | Kết quả & minh họa trực quan |
| [`src/run_bonus_challenge.py`](src/run_bonus_challenge.py) | Thử thách bổ sung hậu kiểm: 6 phương pháp bổ sung, ablation thành phần & kích thước, 30 seed & bootstrap | **Thử thách bổ sung (+15đ)** |
| [`src/validate_submission.py`](src/validate_submission.py) | Kiểm tra tự động lược đồ JSON, tiêu đề CSV, quyền chia sẻ và đủ minh chứng | Tự động kiểm toán trước nộp |
| [`figures`](figures) | 14 hình PNG minh chứng (chỉ dùng ảnh `share_allowed=yes` có ghi nguồn + URL giấy phép) | Bằng chứng trực quan |
| [`results`](results) | 4 tệp JSON định lượng (`dev_calibration`, `pool_rankings_locked`, `experiment_summary`, `bonus_challenge`) | Truy vết & kiểm toán số liệu |

---

## Khung báo cáo nộp bài

### Vấn đề và nghiên cứu

#### 1. Phạm vi và định nghĩa lỗi mục tiêu
Trong các hệ thống phát hiện đối tượng triển khai trên thiết bị biên (ADAS, giám sát đô thị, robot di động), mô hình nhẹ như `yolo26n.pt` (chạy ở độ phân giải `640×640`, ngưỡng tin cậy triển khai `conf ≥ 0,30`) tối ưu độ trễ nhưng thường suy giảm recall nghiêm trọng với **người ở xa hoặc kích thước nhỏ** do thông tin không gian bị nén mạnh qua các tầng downsampling.

Chúng tôi chốt định nghĩa lỗi mục tiêu trước khi đo như sau:
- **Mô hình cơ sở (base detector):** `yolo26n.pt` (`ultralytics 8.4.214`, `imgsz=640`, `conf ≥ 0,30`, NMS `IoU = 0,70`, lớp `person`).
- **Người nhỏ (small person):** Đối tượng ground-truth COCO lớp `person` (`category_id = 1`, `iscrowd = 0`) có chiều cao khung bao **`h < 32 px`** (nhất quán với chuẩn kích thước nhỏ `32 px` của MS COCO và khung đề A).
- **Ca bỏ sót (missed small person):** Một GT `person` thỏa `iscrowd = 0` và `h < 32 px` có độ chồng lớn nhất **`max IoU < 0,50`** so với mọi khung `person` do mô hình cơ sở dự đoán ở `conf ≥ 0,30`. Một ảnh thuộc kho ứng viên được xác minh có lỗi mục tiêu (`verified = true`) khi chứa **ít nhất 1 ca bỏ sót** như trên.

#### 2. Tài liệu kỹ thuật đã đọc (có nguồn xác minh)
1. **Lin et al. (ECCV 2014)**, *"Microsoft COCO: Common Objects in Context"* — [arXiv:1405.0312](https://arxiv.org/abs/1405.0312): Chuẩn hóa phân loại kích thước đối tượng nhỏ (`small < 32² px`) và chỉ ra độ khó đặc trưng của vật thể nhỏ bị che khuất trong ảnh tự nhiên.
2. **Seung, Opper & Sompolinsky (COLT 1992)**, *"Query by Committee"* — [ACM DL (DOI: 10.1145/130385.130417)](https://doi.org/10.1145/130385.130417): Nền tảng lý thuyết của khai thác mẫu không nhãn dựa trên **bất đồng giữa các mô hình** (*disagreement sampling*).
3. **Settles (2009)**, *"Active Learning Literature Survey"*, Computer Sciences Technical Report 1648, University of Wisconsin–Madison — [burrsettles.com](https://burrsettles.com/pub/settles.activelearning.pdf): Tổng quan phương pháp chọn mẫu theo độ bất định/cận ngưỡng tin cậy (*uncertainty / margin sampling*).
4. **Akyon, Altinuc & Temizel (IEEE ICIP 2022)**, *"Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection (SAHI)"* — [arXiv:2202.06934](https://arxiv.org/abs/2202.06934): Kỹ thuật suy luận chia ô chồng lấn cho vật thể nhỏ; chúng tôi kiểm chứng thực chứng trên tập `dev` để so sánh với bất đồng toàn ảnh.

#### 3. Giả thuyết và lý do chọn phương pháp (hiệu chỉnh thuần trên tập `dev`)
**Giả thuyết:** Khi mô hình biên `yolo26n@640` bỏ sót người nhỏ ở ngưỡng `0,30`, đặc trưng ảnh vẫn còn tín hiệu: một mô hình teacher lớn hơn (`yolo26m@640`) hoặc chính các dự đoán cận ngưỡng bị loại của `yolo26n` (`0,05 ≤ conf < 0,30`) sẽ phát sinh ứng viên `person` nhỏ chưa khớp (`IoU < 0,50`) với dự đoán cơ sở. Xếp hạng kho chưa gán nhãn theo độ tin cậy các ứng viên bất đồng này sẽ làm tăng mạnh tỷ lệ tìm thấy ảnh lỗi so với lấy mẫu ngẫu nhiên.

Chúng tôi thử nghiệm 9 biến thể không dùng nhãn trên **riêng tập `dev` (`n = 31`, gồm `5/31 = 16,1%` ảnh có lỗi mục tiêu)**, tuyệt đối không chạm kho `pool` (chi tiết trong [`results/dev_calibration.json`](results/dev_calibration.json)):

| Phương pháp thử trên `dev` (`n = 31`, `5` ảnh lỗi) | Precision@5 | Precision@8 | Average Precision (AP) | Ảnh có điểm > 0 | Nhận xét kỹ thuật |
| --- | :---: | :---: | :---: | :---: | --- |
| `s_mtile_raw` (SAHI 2×2 `yolo26m`, chưa lọc mép ô) | 3/5 | 4/8 | 0,7311 | 9 | Sinh box giả `< 36 px` do cắt ngang người lớn tại ranh giới ô |
| `s_mtile_clean` (SAHI 2×2 `yolo26m`, lọc box chạm mép ô) | 4/5 | 4/8 | 0,8476 | 4 | Tăng +0,1165 AP nhờ khử lỗi cắt ô, nhưng bỏ lọt 1 người gần ranh giới |
| `s_m1280` (`yolo26m@1280` toàn ảnh) | 3/5 | 3/8 | 0,6757 | 3 | Đổi tỷ lệ đầu vào làm lệch phân phối tin cậy ở ảnh 640px |
| `s_n1280` (Tự bất đồng `yolo26n@1280` vs `640`) | 4/5 | 5/8 | 0,9667 | 6 | Hiệu quả dù chỉ dùng 1 mô hình, tốn 4× chi phí pixel |
| `s_low` (Ứng viên cận ngưỡng `yolo26n` `0,05–0,30`, `h < 36 px`) | 4/5 | 5/8 | 0,9667 | 7 | Miễn phí tính toán (cùng 1 lượt chạy base), bắt 4/5 ở Top-5 |
| `s_m640` (Teacher `yolo26m@640` bất đồng, `h < 36 px`) | **5/5** | **5/8** | **1,0000** | 6 | Bắt trọn 5/5 ảnh lỗi ở Top-5, không bị nhiễu cắt ô |
| **`s_fusion_m640_low` (`0,70·s_m640 + 0,30·s_low`) — ĐÃ CHỌN** | **5/5** | **5/8** | **1,0000** | **8** | **Giữ AP = 1,0000 đồng thời mở rộng độ phủ ứng viên khác 0 cho ngân sách lớn (`K = 20`)** |

**Công thức chốt (tất định, `seed = null`):** Với mỗi ảnh chưa gán nhãn, gọi $\mathcal{B}$ là tập box `person` của `yolo26n@640` có `conf ≥ 0,30`. Xét tập ứng viên chưa khớp ($\max_{b \in \mathcal{B}} \text{IoU}(c, b) < 0,50$) có chiều cao $h(c) < 36\text{ px}$ (dự phòng biên sai số định vị $+4\text{ px}$ quanh ngưỡng mục tiêu $32\text{ px}$):
- $s_{\text{teacher}}$: độ tin cậy lớn nhất từ `yolo26m@640` (`conf ≥ 0,10`) trong tập ứng viên chưa khớp.
- $s_{\text{base\_low}}$: độ tin cậy lớn nhất từ `yolo26n@640` (`0,05 ≤ conf < 0,30`) trong tập ứng viên chưa khớp.
- **Điểm xếp hạng:** $\text{score} = 0{,}70 \cdot s_{\text{teacher}} + 0{,}30 \cdot s_{\text{base\_low}}$ (khi bằng điểm, ưu tiên $s_{\text{teacher}}$, $s_{\text{base\_low}}$, rồi `sample_id` tăng dần).

---

### Dữ liệu và quyền sử dụng

#### 1. Lý do chọn dữ liệu COCO 2017 Validation
So với các bộ gợi ý khác như KITTI hoặc BDD100K, chúng tôi chọn **COCO 2017 Validation** (tái sử dụng bản tải hợp lệ từ buổi học Day 10: `coco250` và `coco250_calib` kèm `instances_val2017.json`) vì bốn lý do thực tiễn:
1. **Minh bạch bản quyền tới từng ảnh:** `instances_val2017.json` gắn mã và URL giấy phép Creative Commons/Flickr riêng cho từng `image_id`, cho phép lọc triệt để các ảnh NoDerivs trước khi xử lý.
2. **Nhãn `person` có cờ `iscrowd` chuẩn hóa:** Dễ tách riêng từng cá thể (`iscrowd = 0`) khỏi vùng đám đông mờ (`iscrowd = 1`), giúp đo lỗi bỏ sót người nhỏ khách quan và không bị nhiễu định nghĩa.
3. **Tỷ lệ lỗi tự nhiên phù hợp thực tế (~12–16%):** Đủ hiếm để làm nổi bật hạn chế của lấy mẫu ngẫu nhiên, nhưng đủ mẫu dương để kiểm định thống kê ở ngân sách `K = 20`.
4. **Đa dạng cảnh thực tế & dễ tái lập:** Các ảnh đều có URL công khai theo `image_id`, nên bất kỳ người chấm nào cũng có thể tải lại chính xác 200 ảnh và đối chiếu SHA-256 qua `src/download_sample_data.py` mà không cần đính kèm dữ liệu gốc vào repo.

#### 2. Bảng phân chia tập & kiểm kê quyền sử dụng (300 ảnh)
Toàn bộ 300 ảnh đã được kiểm quyền và ghi đầy đủ `source_item_id`, `source_url`, `license_ref`, `checksum` (SHA-256) trong [`data_manifest.csv`](data_manifest.csv):

| Vai trò (`role`) | Nguồn gốc phân hoạch | Số ảnh | Giấy phép áp dụng | `rights_status` | `share_allowed` | Ghi chú quản trị |
| --- | --- | :---: | --- | :---: | :---: | --- |
| `pool` (kho ứng viên) | `coco250` (vị trí 1–250, lọc non-ND) | **169** | CC BY 2.0 (43), CC BY-SA 2.0 (23), CC BY-NC 2.0 (29), CC BY-NC-SA 2.0 (74) | `allowed` | `yes` | Tách nhãn ở Pha 1; chỉ mở nhãn sau khi khóa Top-20 |
| `dev` (phát triển) | `coco250_calib` (vị trí 501–550, lọc non-ND) | **31** | CC BY 2.0 (9), CC BY-NC 2.0 (10), CC BY-NC-SA 2.0 (12) | `allowed` | `yes` | Dùng duy nhất để hiệu chỉnh & chọn công thức xếp hạng |
| `excluded` (loại bỏ) | Ảnh NoDerivs từ cả 2 lô (`81 + 19`) | **100** | CC BY-ND 2.0 (19), CC BY-NC-ND 2.0 (81) | `review` | `no` | Loại vì điều khoản NoDerivs cấm chia sẻ ảnh phái sinh vẽ khung bao |
| **Tổng rà soát** | **COCO val2017** | **300** | **6 loại giấy phép Flickr Creative Commons** | — | — | **200 ảnh hoạt động (`dev + pool`), 100% có SHA-256** |

#### 3. Kiểm tra tách cảnh và quyền sử dụng nhãn/mô hình
- **Chống rò rỉ cảnh giữa `dev` và `pool`:** `dev` (`image_id` `57238–63047`) và `pool` (`image_id` `139–26690`) hoàn toàn rời nhau; kiểm tra **pHash 64-bit đôi một** trên toàn bộ $\binom{200}{2} = 19.900$ cặp cho khoảng cách Hamming nhỏ nhất **`14`** (**0 cặp $\le 12$**), xác nhận mỗi ảnh là một nhóm cảnh độc lập (`scene-coco-<id>`).
- **Quyền nhãn:** Nhãn COCO 2017 phát hành dưới giấy phép **CC BY 4.0** (`https://cocodataset.org/#termsofuse`).
- **Quyền mô hình:** Trọng số `yolo26n.pt`, `yolo26m.pt` (bài chính) và `yolo11s.pt` (thử thách bổ sung) của Ultralytics phát hành dưới giấy phép **AGPL-3.0** (`https://github.com/ultralytics/ultralytics/blob/main/LICENSE`), chạy cục bộ 100%, không gửi ảnh lên dịch vụ đám mây bên ngoài.
- **Giới hạn dữ liệu:** (i) Miền ảnh COCO là cảnh đời thực tổng quát, chưa chuyên biệt cho camera hành trình ADAS; (ii) COCO không có mã phiên thu/nhiếp ảnh gia nên tách cảnh dựa trên `image_id` kết hợp pHash; (iii) Một số người nền rất nhỏ không được gán nhãn đầy đủ trong COCO GT (đã kiểm chứng ở mục Phân tích lỗi).

---

### Cài đặt và chạy lại

#### 1. Môi trường, phiên bản thư viện và bảng tham số/seed
- **Môi trường đã kiểm chứng:** Windows 11 · Python `3.10.11` · GPU NVIDIA GeForce RTX 3050 Laptop (CUDA `12.8`) — chạy lại được trên **CPU** bằng `--device cpu`.
- **Phiên bản thư viện chính xác** (xem [`requirements.txt`](requirements.txt)): `torch==2.11.0`, `torchvision==0.26.0`, `ultralytics==8.4.214`, `pillow==12.3.0`, `numpy==2.2.6`, `matplotlib==3.10.9`, `ImageHash==4.3.2`, `scipy==1.15.3`.

| Tham số / Seed | Giá trị khóa | Vai trò |
| --- | :---: | --- |
| `BASE_MODEL` / `TEACHER_MODEL` | `yolo26n.pt` / `yolo26m.pt` | Detector biên cơ sở và teacher ngoại tuyến |
| `imgsz` / `NMS IoU` | `640` / `0,70` | Kích thước ảnh đầu vào và ngưỡng NMS nội bộ của YOLO |
| `BASE_CONF_THR` | `0,30` | Ngưỡng tin cậy triển khai của detector cơ sở (`person`) |
| `BASE_LOW_CONF_MIN` / `TEACHER_CONF_MIN` | `0,05` / `0,10` | Ngưỡng tối thiểu lấy ứng viên cận ngưỡng & teacher |
| `IOU_MATCH_THR` | `0,50` | Ngưỡng IoU xác định ứng viên/GT có bị bỏ sót hay không |
| `SMALL_GT_HEIGHT_PX` / `SMALL_CAND_HEIGHT_PX` | `32,0 px` / `36,0 px` | Ngưỡng người nhỏ mục tiêu (GT) và ngưỡng lọc ứng viên (`+4 px` biên định vị) |
| `W_TEACHER` / `W_BASE_LOW` | `0,70` / `0,30` | Trọng số kết hợp điểm bất đồng đã chốt từ tập `dev` |
| `BUDGET_K` | `20` | Ngân sách ảnh chọn cho mỗi phương pháp từ kho `169` ảnh |
| `BASELINE_SEED` / `PROPOSED_SEED` | `16` / `null` | Seed cố định cho đối chứng ngẫu nhiên (`random.Random(16).sample`); đề xuất chạy tất định |
| `BONUS_SEEDS` / `MC_RUNS` / `BOOTSTRAP_N` | `1..30` / `10.000` / `2.000` | Cấu hình tái lập cho Thử thách bổ sung (`run_bonus_challenge.py`) |

#### 2. Lệnh chạy lại trên máy sạch hoặc Google Colab (độc lập 100%)
```powershell
# Bước 1: Tạo môi trường & cài thư viện
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# Bước 2 (trên máy mới/Colab chưa có sẵn COCO): Tải đúng 200 ảnh CC non-ND & xác minh SHA-256
python src/download_sample_data.py --target-dir local_data

# Bước 3: Chạy thực nghiệm chính hai pha (Pha 1 khóa mù nhãn -> Pha 2 mở nhãn xác minh)
# (Nếu đang ở máy lab đã có dữ liệu Day 10 & Day 08, có thể bỏ các cờ đường dẫn)
python src/run_experiment.py --ann-zip local_data/annotations_trainval2017.zip --dev-dir local_data/dev --pool-dir local_data/pool --model-dir local_data/models --device 0

# Bước 4: Sinh hình minh chứng & chạy Thử thách bổ sung (+15 điểm)
python src/generate_visuals.py --pool-dir local_data/pool
python src/run_bonus_challenge.py --ann-zip local_data/annotations_trainval2017.zip --pool-dir local_data/pool --model-dir local_data/models --device 0

# Bước 5: Kiểm tra tự động toàn bộ tiêu chí nộp bài
python src/validate_submission.py
```

#### 3. Bước chạy lại nhanh khi demo (~15 giây trên GPU)
```powershell
python src/run_experiment.py --device 0
python src/validate_submission.py
```
Kiểm chứng tái lập khớp tuyệt đối: `lock_sha256 = c3d59abbb26e0c8f639b460020c4014f1a6446fec28da6db394d77da9dfe57d8`, đối chứng `1/20`, đề xuất `14/20`, validator trả `PASS: All Track A submission checks passed with 0 errors!`.

---

### Đối chứng và kết quả

#### 1. Điều kiện so sánh, bảng kết quả và ma trận 2×2
- **Đơn vị đếm (`evaluation_unit`):** Ảnh (`image`), trên cùng kho ứng viên `pool` gồm **169 ảnh** (169 cảnh độc lập) và cùng ngân sách **`K = 20` ảnh** (11,8% kho).
- **Khóa trước khi mở nhãn:** Pha 1 xuất [`results/pool_rankings_locked.json`](results/pool_rankings_locked.json) (SHA-256: `c3d59abbb26e...`) trước khi `load_person_ground_truth()` đọc nhãn `pool`.

| Phương pháp | Ảnh chọn (`K`) | Ảnh lỗi đã xác minh (`verified=true`) | Tỷ lệ (%) | Wilson 95% CI | Chênh lệch vs `seed=16` | Hệ số cải thiện | Bằng chứng |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **Đối chứng (`baseline`, `seed=16`)** | 20 | **1 / 20** | **5,0%** | [0,9%, 23,6%] | 0,0 điểm % | 1,00× | [`evidence/selected.csv`](evidence/selected.csv), [`figures/grid_baseline_top20.png`](figures/grid_baseline_top20.png) |
| *Tham chiếu: Trung bình 30 seed (`1..30`)* | *20* | *2,00 / 20* | *10,0%* | *SD = 1,17 (min 0, max 4)* | *+5,0 điểm %* | *2,00×* | [`results/bonus_challenge.json`](results/bonus_challenge.json) |
| *Tham chiếu: Kỳ vọng 10.000 lượt MC* | *20* | *2,48 / 20* | *12,4%* | *Tỷ lệ kho thật: 21/169 = 12,43%* | *+7,4 điểm %* | *2,48×* | [`results/experiment_summary.json`](results/experiment_summary.json) |
| **Đề xuất (`proposed`, Teacher + Low-Conf)** | **20** | **14 / 20** | **70,0%** | **[48,1%, 85,5%]** | **+65,0 điểm %** | **14,00×** *(5,64× vs kỳ vọng MC)* | [`evidence/selected.csv`](evidence/selected.csv), [`figures/grid_proposed_top20.png`](figures/grid_proposed_top20.png) |

**Bảng chéo 2×2 (Fisher's exact test cho hai danh sách khóa `K = 20`):**

| Phương pháp | Có lỗi mục tiêu (`verified=true`) | Không có lỗi (`verified=false`) | Tổng (`K`) |
| --- | :---: | :---: | :---: |
| **Đề xuất (`proposed`)** | **14** | **6** | **20** |
| **Đối chứng (`baseline`, `seed=16`)** | **1** | **19** | **20** |
| **Tổng** | **15** | **25** | **40** |

- **Kiểm định thống kê:** Fisher's exact test `p = 0,000039` (hai phía), `p = 0,000020` (một phía); xác suất Monte Carlo (10.000 lượt) để ngẫu nhiên đạt $\ge 14/20$ là `0/10.000` ($p < 0,0001$).
- **Độ phủ toàn kho (Recall@20):** Chỉ với 20/169 ảnh (11,8% ngân sách), phương pháp đề xuất tìm ra **14/21 (66,7%)** tổng số ảnh lỗi người nhỏ của cả kho (`Full-pool AP = 0,7166` vs `0,1243` ngẫu nhiên).
- **Nhất quán mẫu giao:** Có 1 ảnh trùng ở cả hai danh sách (`coco-000000017627`: hạng #7 baseline, hạng #11 proposed) và cùng nhận `verified = true`.
- **Giới hạn diễn giải (theo Slide 51):** Kết quả trên chứng minh **hiệu quả khai thác ảnh lỗi** trong ngân sách gán nhãn cố định; **chưa tuyên bố tăng recall của mô hình sau huấn luyện lại** vì chưa chạy vòng gán nhãn người thật + fine-tune và đo trên tập `test` độc lập.

#### 2. Biểu đồ kết quả và minh họa trực quan (ảnh `share_allowed=yes`)

![So sánh kết quả PoC giữa đối chứng và phương pháp đề xuất](figures/poc_comparison.png)

**Minh họa 4 ca Đúng tiêu biểu (`verified = true`):**

1. **Hạng #01 — `coco-000000006040` (`score = 0,585`, 9 người nhỏ bị bỏ sót):** Hành khách ngồi sau cửa sổ tàu điện (`h = 9–32 px`). `yolo26n` bỏ sót hoàn toàn (`0` box); `yolo26m` (`0,757`) cùng cận ngưỡng `yolo26n` (`0,186`) bắt chính xác loạt hành khách nhỏ.
   ![Minh họa True Positive hạng 1](figures/case_tp_rank01_coco-000000006040.png)

2. **Hạng #03 — `coco-000000013348` (`score = 0,506`, 6 người nhỏ bị bỏ sót):** Nhân viên mặt đất đứng cạnh động cơ máy bay (`h = 6–21 px`). Mô hình cơ sở bỏ sót toàn bộ 6 người; teacher `yolo26m` phát hiện chính xác (`0,64–0,66`).
   ![Minh họa True Positive hạng 3](figures/case_tp_rank03_coco-000000013348.png)

3. **Hạng #07 — `coco-000000002006` (`score = 0,441`, 1 người nhỏ bị bỏ sót):** Cảnh xe buýt: `yolo26n` phát hiện tốt tài xế (`0,73`) và người đi bộ gần (`0,81`), nhưng bỏ sót người đi bộ `24,1 px` sau cột đèn góc trái trên; cả teacher (`0,53`) và cận ngưỡng (`0,23`) đều khớp chính xác.
   ![Minh họa True Positive hạng 7](figures/case_tp_rank07_coco-000000002006.png)

4. **Hạng #11 (mẫu giao Baseline #07) — `coco-000000017627` (`score = 0,381`, 2 người nhỏ bị bỏ sót):** Hai người đi bộ bị che khuất một phần sau xe hơi đỗ (`h = 22 px` và `30 px`), nằm giữa hai người lớn mà `yolo26n` đã bắt được.
   ![Minh họa True Positive hạng 11](figures/case_tp_rank11_coco-000000017627.png)

*Toàn bộ 20 ảnh của từng cách:* [`figures/grid_proposed_top20.png`](figures/grid_proposed_top20.png) và [`figures/grid_baseline_top20.png`](figures/grid_baseline_top20.png).

---

### Phân tích lỗi và bước tiếp theo

#### 1. Kiểm duyệt bằng mắt toàn bộ 6 ca dương tính giả (False Positives) trong Top-20 đề xuất

| Hạng | `sample_id` | Điểm (`tm` / `low`) | Chiều cao ứng viên | Nguyên nhân gốc xác minh bằng mắt | Minh chứng |
| :---: | --- | :---: | :---: | --- | --- |
| #02 | `coco-000000007888` | 0,511 (`0,631` / `0,230`) | `14,2 px` | **Bóng tối bị cắt sát mép dưới ảnh** (ảnh đen trắng đồng hồ đường phố): cả teacher và base cận ngưỡng cùng ảo giác thành đầu người sát viền khung. | [`case_fp_rank02`](figures/case_fp_rank02_coco-000000007888.png) |
| #13 | `coco-000000017031` | 0,340 (`0,387` / `0,230`) | `33,8 px` | **Mảng mờ cận cảnh sát viền dưới** (cảnh hươu cao cổ): cả `yolo26n` và `yolo26m` cùng nhận nhầm khối mờ tiền cảnh thành đầu người (`33,8 px`). | [`case_fp_rank13`](figures/case_fp_rank13_coco-000000017031.png) |
| #17 | `coco-000000015272` | 0,263 (`0,375` / `0,000`) | `14–28,8 px` | **Chi tiết bị cắt sát mép dưới** dưới tán hoa anh đào (`y2 = 640`), không có người trong GT. | [`case_fp_rank17`](figures/case_fp_rank17_coco-000000015272.png) |
| #18 | `coco-000000015660` | 0,258 (`0,252` / `0,271`) | `7,8 px` | **Siêu nhỏ dưới ngưỡng gán nhãn thực tế (`< 10 px`):** hai chấm người lướt ván trên đường chân trời (`7–8 px`), quá nhỏ để người gán nhãn COCO đánh dấu. | [`case_fp_rank18`](figures/case_fp_rank18_coco-000000015660.png) |
| #20 | `coco-000000002473` | 0,226 (`0,286` / `0,086`) | `9,1 px` | **Nhiễu kết cấu siêu nhỏ (`< 10 px`):** mảng màu `9,1 px` trong rặng thông cạnh vận động viên trượt tuyết đã được base bắt đúng. | [`case_fp_rank20`](figures/case_fp_rank20_coco-000000002473.png) |
| **#14** | **`coco-000000006723`** | **0,326 (`0,411` / `0,128`)** | **`22,6 px`** | **Thiếu sót nhãn gốc COCO (GT omission):** Ảnh zoom cho thấy **một người đi bộ thật (`22,6 px`)** đang bước cạnh cột đèn bên kia đường nhưng không có trong `instances_val2017.json`. Vẫn giữ `verified = false` theo đúng quy tắc tự động đã khóa. | [`case_fp_rank14`](figures/case_fp_rank14_coco-000000006723.png) |

![Minh họa False Positive hạng 2 — nhiễu bóng tối sát mép ảnh](figures/case_fp_rank02_coco-000000007888.png)
![Minh họa False Positive hạng 14 — người đi bộ thật bị sót nhãn trong COCO GT](figures/case_fp_rank14_coco-000000006723.png)

#### 2. Phân tích 7 ca bỏ sót (False Negatives ngoài Top-20) & Giới hạn phương pháp
- `coco-000000005586` (`score = 0,2209`, 9 người nhỏ `6–20 px`) đứng sát ngay hạng #21 (chỉ kém hạng #20 đúng `0,0054`).
- **Điểm mù chung cùng họ kiến trúc (*shared blind spot*):** Có **3/21 ảnh lỗi** (`coco-000000001761`, `coco-000000015335`, `coco-000000025181`) nhận `score = 0,000` vì cả `yolo26n` lẫn `yolo26m` cùng không sinh ứng viên nào (`h = 7–13 px` hoặc bị che khuất nặng).

#### 3. Bước tiếp theo có thể kiểm chứng
1. **Bộ lọc hậu xử lý hình học (nhắm vào 5/6 ca FP):** Loại ứng viên quá nhỏ (`h < 10 px`) và giảm trọng số box chạm viền dưới (`y2 ≥ H - 2 px`), sau đó kiểm chứng trên một kho mới độc lập (không đánh giá lại trên `pool` đã mở nhãn).
2. **Mở rộng ủy ban khác họ kiến trúc (*cross-family committee*):** Bổ sung detector khác họ (RT-DETR / Faster R-CNN FPN) để giảm điểm mù chung của cùng họ YOLO26.
3. **Vòng kiểm duyệt người–máy & fine-tune:** Gán nhãn người thật cho Top-`K` (khắc phục cả sót nhãn như `coco-000000006723`), huấn luyện lại `yolo26n` và đo thay đổi `AP_small` / `Recall_small` trên tập `test` tách biệt.

---

### Thử thách bổ sung (+15 điểm): So sánh đa phương pháp, phân tích thành phần & kiểm chứng đa seed

> **Cam kết chống rò rỉ nhãn (theo Slide 54):** Toàn bộ thí nghiệm bổ sung trong mục này chạy **hậu kiểm** bằng [`src/run_bonus_challenge.py`](src/run_bonus_challenge.py) (lưu log đầy đủ tại [`results/bonus_challenge.json`](results/bonus_challenge.json)) nhằm phân tích sâu cấu trúc phương pháp và độ vững thống kê. **Tuyệt đối không dùng kết quả hậu kiểm này để sửa lại phương pháp hay danh sách chọn đã khóa** trong `submission.json` và `evidence`.

#### 1. So sánh thêm phương pháp & Phân tích ảnh hưởng từng thành phần (`pool = 169`)

| Nhóm | Phương pháp (không dùng nhãn `pool`) | P@10 | P@15 | **P@20** | P@25 | Full-pool AP | Phát hiện chính |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| Đối chứng | Random Baseline (`seed = 16`, chính thức) | — | — | **5,0% (1/20)** | — | — | Điểm đối chứng đã khóa |
| Đối chứng | Trung bình 30 seed ngẫu nhiên (`seed = 1..30`) | — | — | **10,0% (2,0/20)** | — | — | Độ lệch chuẩn `1,17`, dao động `0–4/20` |
| Ablation | Chỉ dùng `s_base_low` (`yolo26n` cận ngưỡng `0,05–0,30`) | 50,0% | 53,3% | **50,0% (10/20)** | 56,0% | 0,5051 | Miễn phí tính toán (0 model phụ), vẫn vượt ngẫu nhiên +40 điểm % |
| Ablation | Chỉ dùng `s_teacher` (`yolo26m@640`) | 90,0% | 73,3% | **70,0% (14/20)** | 64,0% | 0,7170 | Đóng góp tín hiệu chủ lực |
| **Chính thức** | **Proposed Fusion (`0,70·s_teacher + 0,30·s_base_low`)** | **90,0%** | **80,0%** | **70,0% (14/20)** | **64,0%** | **0,7166** | **Cải thiện P@15 từ 73,3% → 80,0% (+6,7 điểm %) nhờ bổ sung cận ngưỡng** |
| PP bổ sung 1 | SAHI 2×2 Raw (`yolo26m`, chưa lọc mép ô) | 60,0% | 66,7% | **55,0% (11/20)** | 56,0% | 0,5553 | Tái khẳng định hiện tượng nhiễu cắt mép ô phát hiện trên `dev` |
| PP bổ sung 2 | SAHI 2×2 Edge-Filtered (lọc box chạm mép cắt nội bộ) | 90,0% | 80,0% | **70,0% (14/20)** | 64,0% | 0,7465 | Lọc mép ô tăng **+15,0 điểm % P@20** và **+0,1912 AP** ngoài mẫu (`dev` → `pool`)! |
| PP bổ sung 3 | Tự bất đồng đa độ phân giải (`yolo26n@1280` vs `640`) | **100,0%** | 80,0% | **70,0% (14/20)** | 60,0% | **0,7603** | Không cần model teacher lớn hơn, đạt 10/10 ở Top-10 |
| PP bổ sung 4 | Teacher khác thế hệ (`yolo11s@640` vs `yolo26n@640`) | 70,0% | 66,7% | **65,0% (13/20)** | 56,0% | 0,5741 | Tín hiệu độc lập mạnh dù dùng thế hệ cũ hơn |
| PP bổ sung 5 | Hợp thể đa thế hệ (`0,45·y26m + 0,35·y11s + 0,20·low`) | 80,0% | 73,3% | **70,0% (14/20)** | 60,0% | 0,7329 | Tăng +0,0163 AP so với fusion đơn thế hệ, ủng hộ giả thuyết đa dạng kiến trúc |

#### 2. Phân tích thành phần: Tác động của bộ lọc kích thước nhỏ (`h_max`)

| Cấu hình bộ lọc kích thước trên cùng công thức fusion | Precision@20 | Full-pool AP | Kết luận ablation |
| --- | :---: | :---: | --- |
| **Không lọc kích thước (`all heights`)** | 45,0% (9/20) | 0,4034 | Mất **−25,0 điểm % P@20** và **−0,3132 AP** do bất đồng ở người trung bình/lớn làm loãng bảng xếp hạng |
| `h < 48 px` | 65,0% (13/20) | 0,6737 | Cải thiện mạnh nhưng vẫn lọt ứng viên `36–48 px` không thuộc lỗi mục tiêu |
| `h < 32 px` (cắt đúng bằng ngưỡng GT, không biên dự phòng) | 70,0% (14/20) | 0,6904 | Hơi thấp AP hơn do mất một số box thật bị dự đoán nhỉnh `32–35 px` |
| **`h < 36 px` (ngưỡng chốt từ `dev`, dự phòng `+4 px`)** | **70,0% (14/20)** | **0,7166** | **Đạt đỉnh AP, xác nhận giá trị thực chứng của bước hiệu chỉnh biên `+4 px` trên `dev`** |

#### 3. Kiểm chứng đa seed (30 seed + 10.000 Monte Carlo + 2.000 Bootstrap)
- **30 seed ngẫu nhiên độc lập (`seed = 1..30`, `K = 20`):** Trung bình **`2,00/20` (10,0%)**, độ lệch chuẩn `1,17`, nhỏ nhất `0/20`, lớn nhất `4/20 (20,0%)`. **Không có bất kỳ seed nào trong 30 lần chạy tiến gần mức `14/20 (70,0%)` của phương pháp đề xuất.**
- **Bootstrap 2.000 lần lấy mẫu lại trên `pool` (`n = 169`):**
  - Khoảng tin cậy 95% của Proposed `P@20`: **`[45,0%, 90,0%]`**.
  - Khoảng tin cậy 95% của mức cải thiện vượt tỷ lệ nền kho (`Proposed P@20 − prevalence`): **`[+37,9 điểm %, +77,0 điểm %]`** (dương chặt ở 100% lượt bootstrap).
  - Khoảng tin cậy 95% của Proposed `AP`: **`[0,5026, 0,9060]`**.

![Thử thách bổ sung: so sánh đa phương pháp, ablation kích thước, phân phối 30 seed và độ ổn định theo ngân sách K](figures/bonus_ablation_multiseed.png)

---

### Demo và đóng góp

#### 1. Đóng góp thành viên (Mã nhóm `2A202603056` / `T012` — nhánh `2A202603073`)

| Thành viên | MSHV / GitHub | Khối lượng và phụ trách chính |
| --- | --- | --- |
| Nguyễn Việt Quang *(Trưởng nhóm)* | `2A202603056` / `quangts2531` | **1/3 (≈33,3%)** — Xác định lỗi mục tiêu và tiêu chí đánh giá; xây dựng giao thức so sánh, quy tắc chia `dev`/`pool` và rà soát nguy cơ rò rỉ; quản lý repo, tích hợp bài nộp và rà soát báo cáo. |
| Nguyễn Trường Giang | `2A202603073` / `truonggiangbg00-ctrl` | **1/3 (≈33,3%)** — Kiểm kê quyền sử dụng và pHash cho 300 ảnh; chuẩn bị dữ liệu; triển khai hiệu chỉnh trên `dev` và pipeline thực nghiệm chính (`download_sample_data.py`, `calibrate_dev.py`, `run_experiment.py`), khóa danh sách mẫu và tổng hợp kết quả chính. |
| Lê Tuấn Khôi | `2A202603024` / `rifujin123` | **1/3 (≈33,3%)** — Thực hiện Thử thách bổ sung (+15đ), ablation và kiểm chứng đa seed/Monte Carlo/bootstrap; tạo biểu đồ, phân tích các ca FP/FN, hoàn thiện minh chứng và nội dung demo. |

**Phân bổ:** ba khối công việc được chia tương đương, khoảng một phần ba tổng khối lượng cho mỗi thành viên.

#### 2. Kịch bản demo nhanh (3 phút) và dẫn chiếu Thử thách bổ sung
1. **Chứng minh quản trị & không rò rỉ (45 giây):** Mở [`data_manifest.csv`](data_manifest.csv) (chỉ ra 100 ảnh NoDerivs đưa vào `excluded`, 0 cặp pHash $\le 12$) và [`results/pool_rankings_locked.json`](results/pool_rankings_locked.json) (SHA-256 khóa danh sách trước khi mở nhãn).
2. **Chạy lại trực tiếp (45 giây):** Chạy `python src/run_experiment.py --device 0` và `python src/validate_submission.py` → xác nhận tái lập khớp `1/20` vs `14/20`, validator báo `PASS` và `Bonus (+15): READY`.
3. **Trình bày 1 ca đúng, 2 ca sai và Thử thách bổ sung (90 giây):**
   - **Ca đúng:** `coco-000000002006` (`figures/case_tp_rank07_coco-000000002006.png`) — bắt đúng người đi bộ `24 px` bị bỏ sót sau cột đèn.
   - **Ca sai 1 (ảo giác mép ảnh):** `coco-000000007888` (`figures/case_fp_rank02_coco-000000007888.png`) — bóng tối `14 px` sát cạnh dưới gây ảo giác cho cả hai model.
   - **Ca sai 2 (sót nhãn COCO GT):** `coco-000000006723` (`figures/case_fp_rank14_coco-000000006723.png`) — người đi bộ thật `22,6 px` không có trong COCO GT nhưng vẫn giữ `verified = false` theo kỷ luật khóa quy tắc.
   - **Thử thách bổ sung (+15đ):** Dẫn tới mục **Thử thách bổ sung** phía trên, hình [`figures/bonus_ablation_multiseed.png`](figures/bonus_ablation_multiseed.png) và [`results/bonus_challenge.json`](results/bonus_challenge.json).

#### 3. Giải thích nhanh cho các câu hỏi phản biện khi demo
- **Hỏi:** *Vì sao trên `pool` phương pháp `yolo26n@1280` đạt AP `0,7603` cao hơn `0,7166`, sao nhóm không đổi sang nộp phương pháp đó?*
  **Đáp:** Theo quy tắc chống rò rỉ (Slide 51 & 54), mọi lựa chọn phương pháp chỉ được phép thực hiện trên tập `dev` (`n = 31`, nơi `s_fusion_m640_low` đạt `AP = 1,0000` > `0,9667` của `s_n1280`). Đổi phương pháp sau khi đã mở nhãn `pool` là rò rỉ dữ liệu kiểm tra. Chúng tôi giữ nguyên bài khóa ban đầu và ghi nhận `s_n1280` như phát hiện giá trị trong mục Thử thách bổ sung.
- **Hỏi:** *Vì sao `coco-000000006723` có người đi bộ thật mà vẫn ghi `verified = false`?*
  **Đáp:** Quy tắc xác minh đã khóa trước khi chạy là đối chiếu tự động với `instances_val2017.json`. Sửa tay nhãn đơn lẻ sau khi thấy kết quả sẽ tạo thiên lệch ưu ái cho phương pháp đề xuất; ghi giữ `false` và phân tích rõ trong mục Lỗi giúp bài đánh giá trung thực và có giá trị thực tiễn cao hơn.
- **Hỏi:** *Có kết luận được rằng huấn luyện lại mô hình
@rifujin123
KhoiLe
rifujin123 • Collaborator

@truonggiangbg00-ctrl
Derr
truonggiangbg00-ctrl • Collaborator với 20 ảnh này sẽ tăng recall người nhỏ không?*
  **Đáp:** Chưa. PoC mới chứng minh phương pháp chọn ra nhiều ảnh chứa lỗi mục tiêu hơn gấp nhiều lần so với chọn ngẫu nhiên trong cùng ngân sách `K = 20`. Tác động lên recall sau huấn luyện cần kiểm chứng bằng vòng gán nhãn + fine-tune và đánh giá trên tập `test` độc lập.
