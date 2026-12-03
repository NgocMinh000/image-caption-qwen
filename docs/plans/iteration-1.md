# Vòng 1 — Sửa lệch ID, giảm số vùng, chặn chữ Hán

## Dữ liệu

10 ảnh hiện trường lấy từ Wikimedia Commons (`eval-data/field-20`): airport-3, barber-1, busstop-2, cafe-1, classroom-3, construction-2, cyclist-1, cyclist-3, farmer-1, farmer-3. Mỗi ảnh chạy cả v2 và v1 bằng CLI trên RTX 4060 8 GB.

Với từng ảnh, tôi mở ảnh gốc và ảnh có vẽ box (`eval-runs/field-20/overlays/`), rồi đối chiếu caption và từng object với những gì thực sự có trong ảnh.

## Kết quả

| | v2 | v1 |
|---|---|---|
| Ảnh chạy xong | 10/10 | 9/10 (cyclist-1: `incomplete_generation`, câu trả lời bị lặp) |
| Thời gian trung bình | 76 s | 121 s |
| VRAM đỉnh cả card | 6,9 GB | 6,6 GB |
| Trạng thái | confirmed 182, rejected 18, corrected 4, uncertain 2, không đưa vào 219 | confirmed 64, không có trạng thái nào khác |

## Lỗi quan sát được

### L1. Mô tả bị gán sang ID khác (nghiêm trọng, gặp ở 6/10 ảnh của v2)

- **cyclist-1:** người đi xe đạp có `name_vi` là "bicycle". Box ô tô được mô tả là "xe đạp màu đen…". Box mũ được mô tả là "giày Converse". Box kính được mô tả là "giỏ xe đạp".
- **construction-2:** mọi vật trừ người đều mang nhãn tiếng Anh của vật bên cạnh (máy lạnh → "shoe", giày → "scarf") và đều bị `rejected` với lý do "Không có.". Thực tế máy lạnh, khăn, kính đều có trong ảnh.
- **barber-1:** lò vi sóng nhận mô tả của TV ("TV đang phát bóng đá"). Tablet nhận mô tả "microwave". Ghế cắt tóc được mô tả là "cuốn sổ".
- **cafe-1, cyclist-3, farmer-1:** cùng kiểu lệch.

**Nguyên nhân (đã kiểm trong output thô của cyclist-1).** Model tự đánh ID liên tiếp obj-0001, obj-0002, … obj-0030. Các vùng được đưa vào lại có ID ngắt quãng, vì bước chọn vùng đã bỏ bớt (…0009, 0012, 0014, 0015…). Từ vùng thứ 10, mô tả của crop thứ k bị gắn vào obj-000k, tức vào sai vật. Một model 2B đọc hơn 20 ảnh sẽ bám theo thứ tự ảnh chứ không bám theo nhãn ID trong chữ.

### L2. Xác nhận cả box sai (gặp ở mọi ảnh)

- **barber-1:** 9 tranh mẫu kiểu tóc trên tường được xác nhận là `person` ("Hình ảnh mẫu"). Người trong gương cũng được xác nhận.
- **farmer-1:** cái cuốc bị DINO gọi là "baseball bat" và "stun gun". Kết quả là `confirmed` với tên "cày", đáng lẽ phải là `corrected`.
- **airport-3:** đốm đèn trên trần được xác nhận là "Camera bảo vệ". Máy check-in được xác nhận là "tablet đang được người đàn ông cầm".

Nguyên nhân là L1 cộng với việc prompt không nói ảnh in hoặc phản chiếu không phải người thật. Gợi ý từ detector còn dẫn dắt model; v1 cũng chỉ trả `confirmed`.

### L3. Quá nhiều vùng nhỏ, vùng quan trọng bị cắt

- Mỗi ảnh v2 có 30–100 box sau fusion. Giới hạn 24 vùng bỏ đi 219 box trên 10 ảnh (airport-3: 28 màn hình bị bỏ; barber-1: 77 box).
- Các vùng giữ lại gồm nhiều thứ rất nhỏ: đốm sáng 9×7 px gọi là camera, khuyên tai 8×9 px, vòng tay 15×8 px. Model không thể nhìn rõ những vùng này.
- Prompt 4.000–5.600 token cộng hơn 24 ảnh vượt sức theo dõi của model 2B và làm lỗi L1 nặng hơn.

### L4. Chữ Hán lẫn trong tiếng Việt

"格子" xuất hiện ở farmer-1, farmer-3 và v1 farmer-3; "一脚蹬" xuất hiện ở lần thử trước. Qwen là model đa ngữ thiên về tiếng Trung, và prompt không chặn ở mức token.

### L5. Caption bắt đầu bằng "Ảnh 1:" và có chi tiết bịa

- 4/10 caption mở đầu bằng "Ảnh 1:" vì prompt gọi ảnh toàn cảnh là "Ảnh 1". v1 có lần chép nguyên "Ảnh 1 là toàn cảnh sạch…".
- airport-3 có chi tiết bịa "máy bảo vệ cảnh sát".

### L6. Tương tác vô nghĩa (ít gặp hơn)

Ví dụ: "xe ô tô ngồi người" (busstop-2), "máy tính đứng cạnh người" (barber-1). Đây là hệ quả của L1.

### Điểm làm tốt

- Caption tổng thể của v2 đúng cảnh ở 9/10 ảnh (lớp học, nông dân đội nón lá, tiệm cắt tóc, sân bay).
- Mô tả người khá chi tiết và đúng: áo len tím, khăn che mặt, kính.
- Detection của v2 tìm được nhiều vật thật hơn v1: xe, giày, túi, sách vở.

## Phương án

1. **ID cục bộ theo thứ tự ảnh** (sửa L1). Mỗi vùng được đưa vào prompt với ID ngắn liên tiếp `R1`…`Rn`, trùng với thứ tự crop ("Vùng R1", ảnh thứ 2). Khi nhận kết quả, đổi lại thành ID thật cho objects, `duplicate_of` và relations. Archive lưu bảng ánh xạ.
2. **Ít vùng hơn, bỏ vùng quá nhỏ** (sửa L3). v2 giữ tối đa 12 vùng. Box có cạnh ngắn dưới 20 px hoặc diện tích dưới 0,05% ảnh không đưa vào Qwen; chúng vẫn được giữ trong kết quả với lý do `too_small`. Thứ tự ưu tiên là score × √(diện tích tương đối), nên vật lớn và chắc chắn được giữ trước đốm nhỏ.
3. **Chặn token chữ Hán, Nhật, Hàn khi sinh** (sửa L4). Lọc một lần các token trong từ vựng có ký tự CJK và cho chúng logit −∞.
4. **Prompt kiểm chứng chặt hơn** (sửa L2 và L5).
   - `name_vi` bắt buộc là tên tiếng Việt, không chép nhãn tiếng Anh.
   - Nếu crop là vật khác gợi ý thì dùng `corrected`; dùng `confirmed` chỉ khi đúng loại vật.
   - Người trong tranh, ảnh, poster, gương hoặc màn hình không phải người thật: dùng `rejected` (hoặc `corrected` nếu crop là vật khác).
   - Gọi ảnh toàn cảnh là "toàn cảnh" thay vì "Ảnh 1".
   - Caption chỉ nêu thứ nhìn rõ.
5. **Làm sạch caption.** Bỏ tiền tố kiểu "Ảnh 1:" ở đầu caption và ghi vào `repairs`.

## Kiểm tra

- Unit test cho từng mục trên. Toàn bộ test cũ phải vẫn qua.
- Chạy v2 trên 5 ảnh chọn ngẫu nhiên (seed 1) trong 10 ảnh đã có kết quả trước, để so trước và sau.
- Phân tích lại bằng cách xem ảnh có vẽ box như trên, đếm:
  - số object bị gán mô tả sai ID;
  - số `confirmed` sai;
  - số caption có chi tiết sai hoặc chữ lạ;
  - thời gian chạy.
