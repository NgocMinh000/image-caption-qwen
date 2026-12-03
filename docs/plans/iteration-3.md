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

## Kết quả vòng 3 (`eval-runs/field-iter3`)

Thử trên 5 ảnh với seed 3: busstop-2, cafe-1, classroom-3, cyclist-3, farmer-1. Kết quả tệ đi rõ rệt:

- **3/5 ảnh lỗi.** cafe-1 và cyclist-3 dùng hết 3.072 token (`final_budget`). classroom-3 bị `objects phải là danh sách`.
- **Nguyên nhân 1 — `relations` đặt trước `objects`.** Ví dụ trong JSON mẫu dùng `R1 → R2`, và model chép thành chuỗi R1→R2→R3… kéo tới R48 hay R53, không dừng.
- **Nguyên nhân 2 — bỏ gợi ý của detector.**
  - busstop-2: 9 object cùng một mô tả "Người đi bộ ngang qua đường…"; 2 ô tô và 2 túi bị gọi là "người".
  - farmer-1: model gọi theo bộ phận cơ thể ("tay", "thân trên", "cổ") và bỏ trường `status`, nên cả 10 object thành `uncertain`.
  - Model 2B cần gợi ý để bám đúng từng vùng.

## Bản gộp cuối (`eval-runs/field-iter3-final`)

Không mở vòng thứ tư. Tôi gộp những gì đã chứng minh có ích:

- **Giữ prompt của vòng 2:** có gợi ý tiếng Việt cộng nhãn gốc, `relations` đặt sau `objects`, ví dụ JSON không ghi ID cụ thể. Prompt có thêm câu "nếu khác gợi ý thì ghi tên đúng" và giới hạn tối đa 6 tương tác.
- **Bỏ trường `group` do model chọn** (vòng 2).
- **Giữ các bước kiểm tra cố định của vòng 3:**
  - `naming.decide` đổi trạng thái theo tên model ghi. Tên là nhãn khác trong catalog thì `corrected` và đổi `category`. Tên là vật ngoài 6 nhóm thì `rejected`. Tên không xác định được thì giữ trạng thái model trả và ghi repair.
  - Người trong gương hoặc ảnh in bị `rejected`.
  - Người không bị giới hạn số box theo nhãn.
  - Nhãn ghép của DINO được gộp về họ nhãn đúng.

Chạy lại đúng 5 ảnh seed 3, xem ảnh có vẽ box:

| | Vòng 3 | Bản gộp cuối |
|---|---|---|
| Ảnh chạy xong | 2/5 | 5/5 |
| Thời gian mỗi ảnh | 45–128 s | 41–50 s |
| Người được kiểm chứng (busstop-2, classroom-3) | – | 6 + 9 (vòng 1: 5 + 6) |
| Box trùng do nhãn ghép (cyclist-3) | – | 0 (vòng 2: 1) |
| Ảnh lệch mô tả cục bộ | busstop-2 (nặng) | cafe-1: 4 object ở cụm vật chồng nhau |
| Ảnh có tương tác | 2 (chuỗi vô nghĩa) | 0 |

Ví dụ từ ảnh:

- classroom-3: 9 em học sinh, 2 bàn, 1 quyển sách đều đúng box và đúng tên.
- busstop-2: 7 người, ba lô, 2 túi và 2 ô tô đều đúng; mô tả túi có chữ "TAYLORS" đúng với ảnh.

## Lỗi còn lại sau 3 vòng

1. **Chép gợi ý làm tên dù mô tả nói khác.**
   - farmer-1: cái cuốc có tên "dùi cui điện" nhưng mô tả viết "cái cuốc điện…"; caption cũng thành "cuốc điện".
   - cyclist-3: tên "chân váy" nhưng mô tả viết "Quần short màu kem".

   Hướng sửa tiếp: cho `naming.resolve` đọc cả cụm danh từ đầu của `description_vi`. Khi mô tả chỉ ra một nhãn khác họ, đặt `corrected`.
2. **Lệch cục bộ khi model bỏ một mục.** cafe-1 có `invalid_object_to_uncertain:R2,R9` kèm một ID lạ, và các mục sau trượt đi một vị trí. Hướng sửa tiếp: kiểm tra số mục so với số vùng. Khi thiếu hoặc thừa mục, chạy lại riêng các vùng bị lệch với ít vùng hơn mỗi lượt.
3. **Không ghi tương tác.** Đặt sau `objects` thì model bỏ qua; đặt trước thì sinh chuỗi vô nghĩa. Hướng sửa tiếp: sinh tương tác bằng một lượt riêng ngắn, chỉ với người và các vật quanh người.
4. **Detector vẫn bỏ sót hoặc báo nhầm vật nhỏ** (đốm sáng thành camera, thùng rác thành túi). Một phần đã được lọc nhờ kích thước tối thiểu và trạng thái `rejected`.
