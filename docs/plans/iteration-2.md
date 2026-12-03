# Vòng 2 — Giữ đúng 6 nhóm, ưu tiên người, gợi ý tiếng Việt

## Kết quả vòng 1

Chạy v2 vòng 1 trên 5 ảnh chọn ngẫu nhiên với seed 1: airport-3, barber-1, busstop-2, cafe-1, classroom-3. Kiểm tra bằng cách xem từng ảnh có vẽ box (`eval-runs/field-iter1/overlays/`) và so với lần chạy trước trên cùng ảnh.

| | Trước | Vòng 1 |
|---|---|---|
| Ảnh có mô tả gán sang ID khác | 2/5 (cafe-1, barber-1), lệch gần hết các object | 0/5 |
| Thời gian mỗi ảnh | 75–85 s | 44–79 s |
| Token prompt | 4.200–5.600 | 2.700–4.400 |
| Chữ Hán, tiền tố "Ảnh 1:" | có | không còn |
| Trạng thái object | 108 confirmed, 1 uncertain | 60 confirmed, không có trạng thái khác |

Nhìn trên ảnh, mô tả nay khớp đúng box. Ví dụ ở airport-3, model tả đúng áo khoác, quần, ba lô của người đàn ông và túi hành lý trên băng chuyền. Caption đúng cảnh ở cả 5 ảnh.

## Lỗi còn lại

### M1. Mọi box đều `confirmed`, kể cả box sai

| Ảnh | Box | Thực tế | Kết quả |
|---|---|---|---|
| airport-3 | `contract` (nhóm giấy tờ) | poster quảng cáo dán trên xe đẩy | confirmed với tên "hình ảnh"; vật này không thuộc 6 nhóm |
| airport-3 | `security camera` | khung lớn bao bảng hiệu | confirmed với tên "màn hình" |
| cafe-1 | `security camera` | ô cửa ra vào | confirmed với tên "an ninh" |
| cafe-1 | `fan` | vật mép tường | confirmed với tên "máy phát" |
| barber-1 | `tablet` | phần màn hình laptop đã có box riêng | confirmed |

Nguyên nhân là model 2B ghi đúng tên vật nhưng không tự đổi trạng thái. Pipeline cũng không kiểm vật đó còn thuộc nhóm nào trong 6 nhóm: vật đã sửa tên vẫn giữ `category` cũ của detector. Như vậy yêu cầu "đúng 6 nhóm" chưa được bảo đảm.

### M2. Người bị loại vì giới hạn 12 vùng

- busstop-2: 5 người không được đưa vào Qwen, trong khi 1 áo khoác và 2 túi vẫn được giữ.
- classroom-3: 5 em nhỏ bị loại trong khi 4 cái bàn được giữ.

Nguyên nhân là xếp hạng score × √diện tích ưu tiên vật lớn như bàn và xe, và không giới hạn số box cùng một nhãn (busstop-2 có 8 xe).

### M3. Box trùng không được gộp

cafe-1 có hai box mũ bảo hiểm [1461,697,1534,737] và [1462,695,1534,770]. IoU giữa chúng khoảng 0,55, dưới ngưỡng gộp 0,6, dù một box nằm gần trọn trong box kia.

### M4. Tên còn tiếng Anh

barber-1 có laptop, microwave, television, mirror, chair, desk, pants, shoulder bag; cafe-1 có "chaise". Model chép gợi ý tiếng Anh của detector.

### M5. Không còn tương tác

Cả 5 ảnh đều có repair `missing_relations`: model bỏ hẳn khóa `relations`. Lần chạy trước có tương tác thật, ví dụ "người đeo túi".

## Phương án

1. **Model chọn nhóm cho mỗi vùng; pipeline bảo đảm đúng 6 nhóm** (sửa M1).
   - Mỗi mục trong `objects` có thêm `group`, chọn một trong: `nguoi`, `phuong_tien`, `thiet_bi_dien_tu`, `do_vat_ca_nhan`, `cong_cu_vu_khi`, `giay_to`, `khac`.
   - `khac` nghĩa là vật không thuộc 6 nhóm. Pipeline đặt `rejected` với lý do `out_of_groups`.
   - Nhóm khác với nhóm của detector: `category` đổi theo nhóm model chọn và trạng thái thành `corrected`.
   - Mọi thay đổi được ghi vào `repairs`.
2. **Gợi ý detector bằng tiếng Việt** (sửa M4 và giúp M1). Thêm bảng tên tiếng Việt cho toàn bộ 249 nhãn trong catalog. Prompt ghi `detector gợi ý: "mũ bảo hiểm" (helmet)`.
3. **Ưu tiên người và đa dạng khi chọn vùng** (sửa M2).
   - Trọng số theo loại: người ×2; quần áo và giày dép (shirt, pants, coat, jacket, sock, shoe…) ×0,5, vì phần mô tả người đã bao những thứ này.
   - Mỗi nhãn chuẩn hoá giữ tối đa 3 box.
4. **Gộp box lồng nhau** (sửa M3). Hai box cùng họ nhãn được coi là trùng khi IoU ≥ 0,5, hoặc khi ít nhất 80% diện tích box nhỏ nằm trong box lớn.
5. **Nhắc ghi tương tác** (sửa M5). Prompt nêu ví dụ cụ thể: người đeo túi, người cầm vật, người ngồi trên ghế hoặc xe. Ví dụ JSON có sẵn khóa `relations`.

## Kiểm tra

- Unit test cho 5 mục trên.
- Chạy v2 trên 5 ảnh chọn ngẫu nhiên với seed 2 trong 10 ảnh. Seed khác vòng 1 để không tối ưu theo cùng một bộ ảnh.
- Xem ảnh có vẽ box và đếm:
  - số `confirmed` sai;
  - số vật ngoài 6 nhóm còn được giữ;
  - số người bị loại;
  - số tên tiếng Anh;
  - số tương tác đúng và sai.
