# Vòng 3 — Model tự gọi tên vật, pipeline quyết định trạng thái

## Kết quả vòng 2

Chạy trên 5 ảnh chọn ngẫu nhiên với seed 2: airport-3, barber-1, busstop-2, cyclist-3, farmer-1. Kiểm tra bằng cách xem ảnh có vẽ box trong `eval-runs/field-iter2/overlays/`.

| | Vòng 1 (seed 1) | Vòng 2 (seed 2) |
|---|---|---|
| `name_vi` tiếng Anh | 9 (barber-1, cafe-1) | 0 |
| Trạng thái khác `confirmed` | 0/60 | 10/60: 5 corrected, 3 rejected, 2 uncertain |
| Thời gian mỗi ảnh | 44–79 s | 46–82 s |
| Ảnh có tương tác | 0/5 | 0/5 |

### Cải thiện

- Tên vật đều bằng tiếng Việt: gương, kệ, tivi, ô tô, xe đẩy em bé, khăn quàng.
- Model bắt đầu loại vật không có thật. Ở farmer-1, đồng hồ đeo tay và vòng cổ bị `rejected`/`uncertain`; xem ảnh thì đúng là người nông dân không đeo hai thứ này.

### Lỗi mới hoặc còn lại

**N1. Model gán nhóm sai, khiến quy tắc đổi nhóm làm hại.** Trong 5 ảnh có 4 lần đổi nhóm và cả 4 đều sai:
- camera an ninh chuyển sang `tool_or_weapon_like` (airport-3, 2 lần);
- lò vi sóng chuyển sang `personal_asset` (barber-1);
- gương chuyển sang `tool_or_weapon_like` (barber-1).

Model 2B gọi tên vật khá đúng nhưng không xếp được tên đó vào đúng 1 trong 6 nhóm.

**N2. Gợi ý của detector bị chép làm tên vật (anchoring).**
- farmer-1: cái cuốc trên vai có hai box. Box "baseball bat" bị `rejected`, box "stun gun" được `confirmed` với tên "dùi cui điện", dù phần mô tả viết "dụng cụ làm đất bằng gậy gỗ, có lưỡi cày". Kết quả đúng phải là "cuốc" (`corrected`).
- cyclist-3: quần short có tên "chân váy" (theo gợi ý "skirt"). Thùng rác xanh trên vỉa hè có tên "túi mua sắm". Box ở đầu người được đặt tên "khuyên tai".
- airport-3: poster trên xe đẩy có tên "hợp đồng" và được `confirmed`.

Khi được đưa tên gợi ý bằng tiếng Việt, model chép luôn tên đó thay vì tự nhìn vật.

**N3. Người vẫn bị loại.** busstop-2 còn 7 người không được đưa vào Qwen, vì giới hạn 3 box cho mỗi họ nhãn áp dụng cả cho người.

**N4. Box trùng do nhãn ghép của DINO.** cyclist-3 có hai box xe đạp gần trùng nhau, nhãn "bicycle" và "bicycle bicycle". Hàm `concept()` coi "bicycle bicycle" là một họ nhãn riêng, nên hai box không được gộp.

**N5. Không có tương tác.** Cả 5/5 ảnh có repair `missing_relations`. Trong JSON mẫu, `relations` đứng sau một danh sách `objects` dài, và model dừng trước khi viết tới khóa đó.

**N6. Người trong gương vẫn `confirmed`.** barber-1 có object được mô tả "Người phản chiếu trong gương" mà vẫn `confirmed`.

## Phương án

1. **Model tự gọi tên mà không có gợi ý; pipeline quyết định trạng thái** (sửa N1, N2).
   - Prompt bỏ gợi ý của detector. Mỗi vùng chỉ có vị trí và ảnh crop. Model ghi `name_vi`, `description_vi`, và một trong các trạng thái: `confirmed` (thấy rõ một vật), `uncertain`, `rejected` (không có vật nào ở giữa vùng), `duplicate`.
   - Pipeline đổi `name_vi` thành nhãn catalog bằng bảng tên tiếng Việt cộng từ đồng nghĩa, chọn cụm dài nhất khớp trọn từ. Ví dụ "áo khoác xanh" ra `jacket`, "cái cuốc" ra `hoe`, "xe hơi" ra `car`.
   - Nếu model trả `confirmed`:
     - tên cùng họ nhãn với detector: giữ `confirmed`;
     - tên là nhãn khác trong 6 nhóm: `corrected`, `category` lấy theo nhóm của nhãn đó, thêm `verified_label`;
     - tên ngoài catalog nhưng là vật ngoài 6 nhóm đã biết (poster, bảng hiệu, thùng rác, cây, con vật…): `rejected` với lý do ngoài 6 nhóm;
     - tên ngoài catalog và không rõ thuộc nhóm nào: `uncertain`, ghi repair `unmapped_name`.
   - Bỏ trường `group` và quy tắc đổi nhóm của vòng 2.
2. **Người không bị giới hạn số box theo nhãn** (sửa N3). Giới hạn `max_per_label` không áp cho họ `person`.
3. **Chuẩn hoá nhãn ghép của DINO** (sửa N4). `concept()` đưa "bicycle bicycle" hay "knife kitchen knife" về nhãn catalog dài nhất mà cụm đó chứa.
4. **Đặt `relations` trước `objects` trong JSON mẫu** (sửa N5). Model viết caption rồi tương tác (tham chiếu R1…Rn) trước khi mô tả từng vùng.
5. **Chặn người trong ảnh in hoặc phản chiếu** (sửa N6). Object có tên là người mà mô tả nhắc tới gương, phản chiếu, poster, tranh, ảnh in hoặc màn hình sẽ thành `rejected` và được ghi repair.

## Kiểm tra

- Unit test cho từng mục trên.
- Chạy trên 5 ảnh chọn ngẫu nhiên với seed 3 trong 10 ảnh.
- Xem ảnh có vẽ box và đếm:
  - số `confirmed` sai;
  - số tên sai (chép gợi ý);
  - số người bị loại;
  - số box trùng;
  - số tương tác đúng và sai.
