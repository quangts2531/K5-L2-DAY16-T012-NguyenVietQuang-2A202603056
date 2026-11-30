# Day 16 · Đề E · Chuyển nhãn từ nguồn ngoài

Chuyển nhãn sang quy tắc của bộ dữ liệu đích và kiểm tra cả hình học khung bao lẫn ý nghĩa nhãn. Đây là bài làm theo nhóm.

## Nộp bài theo 4 bước

1. Sao chép cả thư mục mẫu của đề E. Giữ nguyên tên tệp và tiêu đề cột CSV.
2. Mở `submission.json`. Điền mã nhóm vào `group_id` và cấu hình thử nghiệm vào mục `protocol`. Giữ nguyên `schema` và `track`. Đổi `status` thành `completed` nếu đã hoàn thành, hoặc `partial` nếu nộp phần đã làm. Với bài chạy lỗi, ghi bước lỗi, log và hướng sửa trong báo cáo.
3. Điền `data_manifest.csv` và các bảng trong `evidence/` rồi lưu CSV dạng UTF-8. Hoàn thành phần **Khung báo cáo nộp bài** bên dưới.
4. Chuẩn bị một link repo hoặc notebook mà người chấm có quyền xem. Đặt README, JSON và CSV cùng bài nộp. Nếu dùng notebook, đính kèm hoặc liên kết tới các tệp minh chứng từ notebook. Xem thông báo của Lab Coach về kênh nộp, thời hạn và ai cần gửi link.

## Cách làm và ghi kết quả

- Chọn ít nhất **2 lớp đích**. Trong `evidence/mapping.csv`, ghi lớp nguồn, lớp đích, quy tắc và phiên bản. `action` là `converted` (đã chuyển), `blocked` (bị chặn) hoặc `review` (cần xem xét).
- Trong `evidence/annotations.csv`, mỗi `annotation_id` có một dòng `method=baseline` (chỉ đổi tên lớp) và một dòng `method=proposed` (cách của nhóm). Với ca biên, thêm dòng `method=expected` cùng ID và điền `case_tag`. Giữ nguyên `sample_id`, lớp nguồn, chiều rộng và chiều cao giữa các dòng của cùng một nhãn. Cột `status` dùng ba giá trị như `action`.
- Nhập `x1,y1,x2,y2` theo pixel (trái, trên, phải, dưới) cho mọi box có tọa độ. Nếu `status=converted` và `ignore=false`, điền đủ cả bốn tọa độ. Với vùng bỏ qua, đặt `ignore=true` và giữ tọa độ khi có. Khi không có box áp dụng, để trống cả bốn ô và ghi lý do. Giữ trạng thái cần xem xét cho nhãn chưa rõ.
- Ghi dung sai pixel nếu dùng. Báo các trạng thái chuyển nhãn, lỗi box, tỷ lệ ca biên khớp kết quả kỳ vọng và ví dụ sai. Kèm ảnh chồng box được phép chia sẻ.

## Các cột dễ nhầm

| Trường | Cách điền |
| --- | --- |
| `group_id` | Trong `submission.json` là mã **nhóm học viên**. Trong `data_manifest.csv` là mã **cảnh, chuyến, phiên thu hoặc người tham gia** dùng để gom mẫu liên quan. Dùng `unknown` khi chưa xác định. |
| `sample_id`, `source_item_id` | `sample_id` là mã nhóm đặt để nối manifest với các bảng minh chứng. `source_item_id` là mã mẫu tại nguồn. |
| `role` | `train` = huấn luyện, `dev` = phát triển, `pool` = kho ứng viên hoặc nguồn đang phân tích, `test` = kiểm tra độc lập, `excluded` = loại khỏi thử nghiệm. Tách các nhóm mẫu liên quan khi chúng thuộc những tập cần độc lập. |
| Quyền sử dụng | Ghi nguồn, URL, giấy phép hoặc điều khoản dùng, mục đích dùng, ngày và người kiểm quyền. `rights_status` dùng `allowed`, `review` hoặc `blocked`. `share_allowed` dùng `yes`, `no` hoặc `review`. Đưa mẫu chưa rõ quyền dùng vào `excluded`. Chỉ chia sẻ tư liệu gốc khi có quyền chia sẻ. |
| `seed` | `seed` là số nguyên để có thể lặp lại lựa chọn ngẫu nhiên. Dùng `null` cho cách chạy tất định. Các cờ trong CSV dùng `true` hoặc `false`. |

## Ví dụ điền mẫu

Các ID, số liệu và nguồn dưới đây là dữ liệu giả lập. Khi nộp, thay bằng dữ liệu của nhóm.

`submission.json`

```json
{
  "schema": "day16-codex-v1",
  "group_id": "NHOM-DEMO",
  "track": "E",
  "status": "completed",
  "protocol": {
    "pool": "kho-demo-v1",
    "evaluation_unit": "annotation",
    "baseline": {
      "name": "Chỉ đổi tên lớp",
      "seed": null
    },
    "proposed": {
      "name": "Ánh xạ và xử lý vùng bỏ qua",
      "seed": null
    },
    "split_rule": "Cả hai cách dùng cùng các nhãn đầu vào.",
    "verification_rule": "Chốt kết quả kỳ vọng của các ca biên trước, sau đó đối chiếu và vẽ box.",
    "tolerance_px": 0,
    "target_guideline": "Quy tắc nhãn đích bản v1, nêu trong báo cáo.",
    "box_coordinates": "xyxy_pixel"
  }
}
```

`data_manifest.csv` minh họa một dòng. Thêm một dòng cho mỗi mẫu dùng trong các bảng minh chứng.

```csv
sample_id,source_name,source_url,source_version,source_item_id,access_date,license_ref,rights_status,approved_use,rights_checked_on,rights_checked_by,share_allowed,transformations,checksum,role,group_id
img-01,DuLieuDemo,https://example.org/day16-demo,v1,goc-01,2026-11-29,Giay-phep-demo,allowed,lab,2026-11-29,Nguoi-kiem-demo,no,none,,pool,scene-01
```

`evidence/mapping.csv`

```csv
source_class,target_class,action,rule,version
pedestrian,person,converted,Giữ khung người,v1
vehicle,car,converted,Giữ khung xe,v1
DontCare,,review,Giữ vùng bỏ qua,v1
```

`evidence/annotations.csv`

```csv
annotation_id,sample_id,method,source_class,status,target_class,ignore,width,height,x1,y1,x2,y2,reason,case_tag
ann-01,img-01,baseline,pedestrian,converted,person,false,100,50,80,10,100,30,Đổi tên lớp,sat-mep
ann-01,img-01,proposed,pedestrian,converted,person,false,100,50,80,10,100,30,Box chạm biên ảnh,sat-mep
ann-01,img-01,expected,pedestrian,converted,person,false,100,50,80,10,100,30,Box hợp lệ tại biên,sat-mep
ann-02,img-01,baseline,DontCare,converted,DontCare,false,100,50,0,0,10,10,Giữ tên lớp gốc,vung-bo-qua
ann-02,img-01,proposed,DontCare,review,,true,100,50,0,0,10,10,Giữ vùng bỏ qua,vung-bo-qua
ann-02,img-01,expected,DontCare,review,,true,100,50,0,0,10,10,Giữ vùng bỏ qua,vung-bo-qua
```

Ở ví dụ này, cách chỉ đổi tên lớp qua **1/2 ca**, còn cách đề xuất qua **2/2 ca**. Cách đề xuất có một nhãn đã chuyển và một nhãn cần xem xét.

## Khung báo cáo nộp bài

Điền nội dung thật dưới từng mục sau.

### Vấn đề và nghiên cứu

[Nêu phạm vi, giả thuyết, ít nhất một tài liệu kỹ thuật đáng tin cậy đã đọc và lý do chọn phương pháp.]

### Dữ liệu và quyền sử dụng

[Nêu lý do chọn dữ liệu, cách chia tập, số mẫu hoặc số cảnh và những giới hạn. Ghi quyền của dữ liệu, nhãn và mô hình nếu dùng. Nếu tự thu dữ liệu, mô tả cách xin đồng ý, bảo vệ người tham gia và giới hạn quyền xem. Ghi rõ nguồn nếu dùng dữ liệu diễn cảnh hoặc mô phỏng.]

### Cài đặt và chạy lại

[Ghi phiên bản thư viện, lệnh hoặc thứ tự ô notebook, cấu hình và một bước có thể chạy lại khi demo.]

### Đối chứng và kết quả

[Nêu đối chứng, điều kiện so sánh, bảng kết quả, đơn vị đếm và đường dẫn tới bằng chứng. Ghi tử số và mẫu số với các tỷ lệ.]

### Phân tích lỗi và bước tiếp theo

[Mô tả ít nhất một ca sai hoặc một giới hạn của phương pháp. Nêu cách xử lý hoặc cách kiểm chứng tiếp.]

### Demo và đóng góp

[Ghi mỗi thành viên làm gì, bước đã demo và lời giải thích một ca sai. Nếu có thử thách bổ sung, dẫn tới phần minh chứng.]
