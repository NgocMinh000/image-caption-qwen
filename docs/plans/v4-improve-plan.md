# Kế hoạch cải thiện v4 sau lần chấm field-20 đầu tiên

Ngày lập: 09/12/2026. Plan này tiếp nối `v4-plan.md` và giữ nguyên scope trong `scope-v4.md`.
Kết quả gốc để so sánh là run `field-v4e`, chấm theo đáp án `eval-data/field-20/answer-key.json`.
Đáp án này do AI duyệt ảnh, người chưa kiểm tra lại.

## Hiện trạng (field-v4e)

| Nhóm | Precision | Recall | Đúng | Thừa | Sai loại |
|---|---|---|---|---|---|
| Vật thể | 0.67 | 0.89 | 161 | 65 | 12 |
| Vùng chữ | 0.39 | 0.57 | 44 | 45 | 24 |
| Dấu vết | 0 / 4 | không đo được | 0 | 4 | 0 |

- Có 7 cụm từ sai trong caption. Tất cả đều nói về một vật bị báo thừa: vali, máy tính bảng ×2, điện thoại ×2, xe đẩy, khói.
  Nghĩa là caption đã bám đúng JSON; muốn caption đúng thì phải giảm vật thừa.
- Thuộc tính có độ chính xác từ 0.85 đến 1.0. Con số này cao hơn thực tế, vì đáp án được sửa từ chính run này
  và những thuộc tính không chắc đã bị xoá khỏi đáp án.
- Thời gian trung bình 59.3 s cho mỗi ảnh. Cả 20 ảnh đều là ảnh chụp gần (`close_up`).

### Box thừa và sai đến từ đâu

**Vật thể** (65 thừa, 12 sai loại; tất cả đều từ detector):

| Nguyên nhân | Số box | Ví dụ |
|---|---|---|
| Nhóm cửa (`window`/`door`/`gate`/`shutter`) | 34 | `window` đúng 6/34. 14 box gốc mang nhãn dấu vết hoặc vũ khí ("broken glass" 7, "broken door" 5, "metal pipe" 3) rồi bị đổi sang `window`/`door` qua nhãn thay thế. Box còn lại là cửa sổ mặt tiền ở xa, hoặc kính tủ trưng bày. |
| Túi và đồ mang theo | khoảng 15 | `backpack` đúng 4/10, `crossbody_bag` đúng 4/7, `handbag` đúng 3/6, `suitcase`/`sack` nhầm qua lại, `carton_box` đúng 1/4. |
| `cart` | 9 | 13 box chỉ đúng 4. Quầy hàng, xe máy và xe khác bị gọi là `cart`. |
| `person` | 18 | Người trong gương, trên poster hoặc TV; người ở xa không có box riêng trong đáp án. |
| Thiết bị (`phone`, `tablet`, `camera`) | 5 | Vật khác trong tay hoặc trên bàn bị nhận là thiết bị. Đây chính là các vật bị nhắc sai trong caption. |
| `stick_like` | 5 | Ống kim loại, cột điện. |

- `class_p` gần như không phân biệt được box đúng với box thừa. Trung vị của box đúng là 1.0, của box thừa là 0.97.
  Ngưỡng 0.95 bỏ được 30 box thừa nhưng mất luôn 13 box đúng, nên chỉ nâng ngưỡng `class_min_p` thì không giải quyết được.

**Vùng chữ** (45 thừa, 24 sai loại):

- Box do Qwen tự tìm (grounding) có precision khoảng 0.30: đúng 19 trên 63 (gồm cả 8 box detector cũng tìm ra).
  Lỗi chính: "printed text" 9, "text on clothing" 8, "product label" 7, "sign" 7, "screen with text" 6, "house number" 5.
  Những vùng này phần lớn không có chữ.
- Box của detector có precision khoảng 0.50: đúng 25 trên 50.
- Nhầm loại nhiều nhất: `sign` bị gọi là `document_text`, `place_info` hay `screen_text`;
  `screen_text` bị gọi là `sign`; `product_label` và `clothing_text` bị gọi là `document_text`.
- Có 16 biển hiệu (`sign`) bị sót. Pipeline có giới hạn `max_text_regions` là 8,
  và 88 ứng viên bị bỏ với lý do `region_limit`.

**Dấu vết:** 4 box thừa. Một là hơi nước nấu ăn bị gọi là khói, ba là vết bẩn, vết cháy, xe hư trên bề mặt bình thường.
field-20 không có ảnh nào chứa dấu vết thật, nên chưa đo được recall.

## Nguyên tắc

1. **Không chỉnh để vừa riêng 20 ảnh này.** Mỗi thay đổi đều phải kiểm lại trên một bộ ảnh khác (bộ kiểm tra, xem H0)
   trước khi nhận là cải thiện.
2. **Mỗi bước đo lại:** chạy field-20, rồi chạy `score_field.py score`.
   Kết quả ghi vào mục "Số đo" cuối file này, giống cách làm trong `v4-plan.md`.
3. **Thứ tự ưu tiên:** precision trước recall. Một vật thừa thì đi thẳng vào caption;
   một vật bị sót chỉ làm caption thiếu chi tiết.
4. **Không đổi scope.** Chỗ nào cần đổi scope thì ghi thành câu hỏi cho chủ dự án, như các câu hỏi ở H2.3 và H1.1.

## Mục tiêu

| Chỉ số | Hiện tại (v4e) | Mục tiêu |
|---|---|---|
| Precision vật thể | 0.67 | ≥ 0.85 |
| Recall vật thể | 0.89 | ≥ 0.85 |
| Precision vùng chữ | 0.39 | ≥ 0.70 |
| Recall vùng chữ | 0.57 | ≥ 0.65 |
| Cụm từ sai trong caption | 7 | ≤ 2 |
| Dấu vết thừa trên ảnh không có dấu vết | 4 | ≤ 1 |
| Thời gian mỗi ảnh | 59.3 s | ≤ 60 s |

Thời gian không được tăng: thêm câu hỏi kiểm tra thì phải bù bằng việc bỏ bớt box từ sớm.

---

## H0. Đáp án và công cụ đo (làm trước)

1. **Người kiểm tra đáp án.**
   - Chủ dự án xem `eval-runs/answer-key-overlays/`, ít nhất 5 ảnh, ưu tiên các ảnh đông vật: motorbike-2, police-3, station-3, busstop-2, streetfood-1.
   - Sửa trong `answer-key.json`, sau đó đổi `reviewed_by` thành tên người.
   - Nếu tỉ lệ sửa trên 10% số box, duyệt lại toàn bộ 20 ảnh.
2. **Bộ ảnh kiểm tra (`field-20b`).**
   - Thêm 20 ảnh mới, cùng phân bố loại cảnh, và ít nhất 6 ảnh có dấu vết thật: lửa, khói, kính vỡ, xe hư, vết máu hoặc vết bẩn.
   - Có thể thêm 4 ảnh camera an ninh (`cctv`), vì field-20 chỉ có ảnh chụp gần.
   - Chỉ chấm bộ này khi chốt một bước, không dùng để chỉnh tham số.
3. **Đáp án cho thuộc tính không thiên lệch.**
   - Với field-20b, gán thuộc tính trực tiếp từ ảnh, không sửa từ kết quả model.
   - Giá trị không nhìn rõ thì ghi `unknown`; scorer chấm `unknown` như một đáp án bình thường.
4. **Bổ sung cho `score_field.py`.**
   - Chia kết quả theo nguồn box (`detector`, `qwen_grounding`, `both`) và theo nhãn gốc của detector.
   - Thêm bảng nhầm loại (đáp án → dự đoán).
   - Liệt kê box bị sót, kèm lý do ứng viên bị bỏ nếu có, ví dụ `region_limit` hay `too_small`.
   - Lưu điểm detector vào kết quả (hiện không có trong output) để có thể quét ngưỡng.
   - Thêm lệnh `sweep` chấm lại một run với các ngưỡng khác nhau mà không cần chạy lại model.
5. **Test:** chấm một run giả lập trong test cho ra đúng các bảng chia theo nguồn, bảng nhầm loại và danh sách box sót.

**Xong khi:** đáp án field-20 đã được người kiểm tra; field-20b có đáp án;
`score_field.py` in được bảng nguồn, bảng nhầm loại và danh sách box sót.

## H1. Giảm vật thể thừa

Sắp theo số box thừa giảm được, nhiều trước.

### H1.1 Nhóm cửa (34 box, chỉ 6 đúng)

1. Box có nhãn gốc là dấu vết hoặc vũ khí ("broken glass", "broken door", "metal pipe"...) không được đổi sang lớp nhóm cửa
   qua nhãn thay thế.
   - Cách làm giống luật hiện có cho vũ khí: trong `candidate_classes`, lớp nhóm cửa chỉ được đưa ra khi chính nhãn của box thuộc nhóm cửa.
   - Nếu câu hỏi chọn lựa cho dấu vết trả lời `ordinary_object` hoặc `plain_surface`, loại box đó luôn, không đổi lớp.
   - Ước tính bỏ được khoảng 14 box thừa.
2. Thêm câu hỏi có/không cho nhóm cửa, cách làm giống `confirm()` cho vũ khí. Câu hỏi:
   "Đây có phải một cửa ra vào, cổng, cửa sổ hay cửa cuốn ở gần, nhìn rõ không?"
   kèm ví dụ không phải: mặt tiền xa, tủ kính, khung tranh, màn hình.
   - Thêm `entrance_min_p` vào `NUMERIC_OVERRIDES`.
3. Loại cửa sổ quá xa hoặc quá nhỏ: nếu box `window` có `area_ratio` dưới một ngưỡng và nằm ở mép trên ảnh thì không hỏi model.
   Ngưỡng chọn bằng `sweep` của H0.
4. **Câu hỏi cho chủ dự án:** trong scope, nhóm cửa chỉ có thuộc tính đóng/mở.
   Có cần nhận diện cửa sổ không, hay chỉ cần cửa ra vào, cổng và cửa cuốn?
   Nếu bỏ cửa sổ thì mất 6 box đúng nhưng bớt được 28 box thừa.

### H1.2 Túi, đồ mang theo, xe đẩy (khoảng 24 box)

1. Thêm câu hỏi chọn lựa cho đồ mang theo, theo cách `confirm_trace_choice` đang làm cho dấu vết. Các lựa chọn:
   `<lớp>`, `furniture_or_stall` (bàn, quầy, tủ), `vehicle_part`, `clothing` (áo, hình in trên áo), `other_object`.
2. Sửa ví dụ trong `EXAMPLES` cho từng lớp:
   - `cart` là xe đẩy có bánh, không phải quầy hàng cố định hay xe máy chở hàng;
   - `carton_box` là thùng giấy, không phải thùng xốp hay thùng nhựa;
   - `sack` là bao tải.
3. Chỉ hỏi kiểu túi đeo trên người (`backpack`, `crossbody_bag`, `handbag`) khi box nằm trên một người hoặc có một người ở gần.
   Nếu không, chỉ cho chọn `suitcase`, `sack`, `plastic_bag`, `carton_box` hoặc `other`.
   Dùng `placement_hint` mà phần hình học đã tính sẵn.

### H1.3 Người không có thật (18 box)

1. Thêm vào câu hỏi `NOT_REAL` ví dụ về người trong gương, người trên poster, TV hay quảng cáo, và tượng hoặc ma-nơ-canh.
2. Chỉ với box `person` nhỏ (`area_ratio` dưới 0.01): hỏi model đây là "người thật ở gần" hay "người ở xa trong đám đông".
   Người ở xa thì gộp thành một mục đám đông, không tạo box riêng.
   **Câu hỏi cho chủ dự án:** đầu ra có cần mục "đám đông, khoảng N người" không?

### H1.4 Thiết bị và dạng gậy

1. `phone`, `tablet`, `camera`, `laptop` phải qua câu hỏi chọn lựa:
   `<lớp>`, `paper_or_card`, `other_object`, `part_of_furniture`.
   Đây là nguồn trực tiếp của 3 trong 7 cụm từ sai trong caption.
2. Thêm ví dụ "ống kim loại, cột điện, cán chổi dựng tường" vào `NOT_IT` của `stick_like`.
   Câu hỏi có/không cho vũ khí đã có sẵn, nhưng cần đo lại `weapon_min_p` sau khi đổi ví dụ.

### H1.5 Ngưỡng detector theo lớp

- Sau khi điểm detector đã được lưu (H0.4), dùng `sweep` để chọn ngưỡng riêng cho từng nhóm
  `person` / `vehicle` / `personal_item` / `device` / `entrance`, giữ recall ≥ 0.85.
- Ghi các ngưỡng đã chọn vào `DETECTION` trong `profiles.py`.

**Xong khi:** precision vật thể ≥ 0.85 và recall ≥ 0.85 trên field-20; trên field-20b giảm không quá 0.05.

## H2. Vùng chữ

### H2.1 Câu hỏi "có chữ không" cho mỗi box

- Với mỗi box vùng chữ, dù đến từ detector hay Qwen, hỏi một câu có/không trên ảnh cắt:
  "Trong khung có chữ hoặc số nhìn thấy được không?" Ngưỡng là `text_min_p`.
- Box trả lời "không" bị loại với lý do `no_text`.
- Ảnh cắt nên lấy rộng thêm khoảng 20%, để model thấy chữ nằm trên vật gì.
- Ước tính bỏ được 30–35 trên 45 box thừa. Thời gian tăng khoảng 1 lượt ngắn mỗi box,
  được bù lại vì các box bị loại không phải qua bước thuộc tính.

### H2.2 Xác định loại vùng chữ theo vật mang chữ

Thay vì hỏi thẳng lớp, hỏi "chữ nằm trên vật gì" rồi suy ra lớp bằng code:

| Vật mang chữ | Lớp |
|---|---|
| Bảng gắn trên tường, cột hoặc mặt tiền | `sign` (số nhà, địa chỉ thì `place_info`) |
| Giấy, sổ, tờ rơi | `document_text` |
| Màn hình | `screen_text` |
| Quần áo, mũ, túi | `clothing_text` |
| Hàng hoá, bao bì | `product_label` |
| Biển số xe | `license_plate` |

- Có 24 box nhầm loại; phần lớn sẽ được sửa nhờ hỏi một câu mà câu trả lời nhìn thấy rõ trong ảnh.
- Nhãn mà grounding gán cho box chỉ dùng làm gợi ý xếp thứ tự các lựa chọn, không dùng làm lớp.

### H2.3 Giảm box sót (16 biển hiệu)

1. Nâng `max_text_regions` từ 8 lên 12. Sắp box theo diện tích nhân với điểm, và ưu tiên box detector trước box grounding.
   Câu hỏi H2.1 sẽ lọc box thừa nên nâng giới hạn ít rủi ro.
2. Gộp các biển hiệu sát nhau thành một box trước khi đếm giới hạn.
3. **Câu hỏi cho chủ dự án:** có cần đủ 7 loại vùng chữ không?
   Nếu gộp `place_info` vào `sign`, và `product_label` vào `document_text`, thì khoảng một nửa số box nhầm loại sẽ hết.

**Xong khi:** precision vùng chữ ≥ 0.70 và recall ≥ 0.65.

## H3. Dấu vết

1. Thêm `steam_or_vapor` (hơi nước, hơi nấu ăn) vào `LOOKALIKES` của `smoke`.
   Thêm `shadow_or_dirt` (bóng, vết bẩn thường) vào lựa chọn của `stain` và `burn_mark`.
2. Bỏ `damaged_vehicle` nếu cảnh không có xe: khi không có box xe nào chồng lên box dấu vết thì không hỏi model.
3. Đo trên field-20b, bộ có dấu vết thật.
   Yêu cầu: field-20 không quá 1 dấu vết thừa; field-20b có recall dấu vết ≥ 0.6.
   Không đạt thì hạ `trace_min_p` hoặc đổi câu hỏi, rồi đo lại cả hai bộ.

## H4. Caption

1. Caption chỉ nêu những vật có `status: confirmed` và có độ tin cậy lớp (`class_p`) trên một ngưỡng riêng (`caption_min_p`).
   Vật không chắc vẫn có trong JSON nhưng không đưa vào câu.
2. Thêm vào `caption_check` lỗi `unlisted_object`: caption nhắc đến một loại vật không có trong JSON
   (dùng danh sách tên tiếng Việt `CLASS_VI`). Câu bị lỗi này thì viết lại.
3. Đo: số cụm từ sai trong caption ≤ 2. Đọc thêm 5 caption để kiểm tra câu vẫn tự nhiên.

## H5. Thuộc tính (sau H1–H4)

1. Đo lại bằng đáp án không thiên lệch của field-20b.
2. Với từng trường, nếu độ chính xác dưới 0.85 và độ tin cậy trường đó thấp: chọn ngưỡng để trả về `unknown`
   thay vì đoán, chấp nhận `coverage` giảm.
   Hai trường cần xem trước là màu quần (`lower_color`, hiện 0.85) và `state` của nhóm cửa.

## H6. Thời gian

- Ghi thời gian của từng lượt hỏi (class, thuộc tính, có/không, chọn lựa) vào `timing`.
- Nếu tổng thời gian vượt 60 s/ảnh:
  - gộp câu "có chữ không" (H2.1) với câu hỏi loại vật mang chữ (H2.2) thành một lượt;
  - bỏ qua bước thuộc tính cho box có `area_ratio` dưới 0.002.

---

## Thứ tự và phụ thuộc

```
H0 ─┬─ H1.1 → H1.2 → H1.3 → H1.4 → H1.5 ─┐
    ├─ H2.1 → H2.2 → H2.3 ────────────────┼─ H4 → H5 → H6
    └─ H3 (cần field-20b) ────────────────┘
```

- H1 và H2 làm song song được; mỗi bước con là một commit và một lượt chạy field-20.
- H4 làm sau H1, vì phần lớn lỗi caption sẽ hết khi vật thừa được bỏ.
- Có thể làm trước những bước rẻ mà không cần câu trả lời của chủ dự án: H1.1 mục 1, H2.1 và H3 mục 1.

## Rủi ro

- **Chỉnh vừa field-20:** đáp án do AI duyệt và chỉ có 20 ảnh. Giảm bằng H0 mục 1–2: người kiểm tra đáp án, và có bộ kiểm tra riêng.
- **Thời gian tăng** vì có thêm câu hỏi có/không. Giảm bằng cách loại box rẻ trước (luật hình học, lớp nhóm cửa) và bằng H6.
- **Model 4B thiên về trả lời "có"**, như đã thấy ở `field-v4c`. Ưu tiên câu hỏi chọn lựa nhiều phương án;
  chỉ dùng câu hỏi có/không ở chỗ đã đo được là phân biệt tốt.
- **Mất recall** khi lọc mạnh. Mỗi bước phải in cả recall, không chỉ precision.

## Số đo

(Ghi kết quả từng bước ở đây.)

### Các bước không phụ thuộc scope (09/12/2026)

**Đã làm:**

- **H0.4 – công cụ đo.**
  - `score_field.py score` in thêm 4 bảng cho mỗi danh sách:
    - `by_source`: precision theo nguồn box;
    - `wrong_by_label`: box sai theo lớp và nhãn gốc của detector;
    - `confusion`: nhầm loại, dạng lớp đúng → lớp dự đoán;
    - `missed_why`: box bị sót, kèm số phận của box gần nhất trong pipeline
      (`uncertain:…`, `rejected:…`, `not_checked:…` hoặc `not_detected`).
  - Kết quả v4 giờ có `score` (điểm detector) và `score_source` (`dino`, `owlv2`, `fused`, `qwen_grounding`).
    Run cũ đọc hai giá trị này từ thư mục lưu trữ `runs/<run id>/detection`.
  - Lệnh mới `score_field.py sweep` chấm lại một run với các ngưỡng `--min-score`, `--owlv2-min-score`
    và `--min-class-p`, không cần chạy lại model.
- **H1.1 mục 1.** Lớp nhóm cửa chỉ được đưa ra qua nhãn thay thế khi chính box đó thuộc nhóm cửa (`OWN_GROUP_ONLY`).
- **H2.1.** Trước khi hỏi lớp, mỗi vùng chữ phải qua câu hỏi "có chữ hoặc số không" với 3 lựa chọn:
  - `no_text`: loại box, lý do `no_text`;
  - `unclear`: box ở trạng thái `uncertain`;
  - `text` với độ tin cậy dưới `text_min_p` (mặc định 0.5): box ở trạng thái `uncertain`.

  Cấu hình: `text_check` là `choice` hoặc `off`, đổi được bằng `--set`.
- **H3 mục 1.** Mỗi lớp dấu vết có thêm lựa chọn "giống mà không phải" của riêng nó:
  - `smoke`: hơi nước (`steam`);
  - `fire`: ánh đèn (`light`);
  - `stain` và `burn_mark`: bóng hoặc vết bẩn thường (`shadow_or_dirt`).

**Quét ngưỡng trên field-v4e (chưa đổi cấu hình):**

- **Điểm detector.** Chia box theo nguồn detector:
  - box cả DINO và OWLv2 cùng báo (`fused`) gần như luôn đúng;
  - box thừa phần lớn là box chỉ OWLv2 báo, điểm 0.16–0.24, nhất là nhóm cửa: 27 box sai, 6 box đúng.
- **Một ngưỡng chung cho box chỉ OWLv2 báo:**

  | Ngưỡng | Precision vật thể | Recall vật thể |
  |---|---|---|
  | 0 | 0.67 | 0.89 |
  | 0.20 | 0.77 | 0.83 |
  | 0.22 | 0.81 | 0.81 |
  | 0.26 | 0.85 | 0.78 |
  | 0.30 | 0.88 | 0.76 |

  Precision tăng thì recall giảm tương ứng, không có điểm nào lợi cả hai. Chọn ngưỡng sau khi có field-20b (H1.5).
- **`class_p` ≥ 0.9:** precision 0.67 → 0.72, recall 0.89 → 0.84. Tách box đúng/sai kém hơn điểm detector.

### field-v4f: chặn đổi nhãn sang nhóm cửa, hỏi "có chữ không", thêm lựa chọn riêng cho dấu vết (09/12/2026)

| | v4e | v4f |
|---|---|---|
| Vật thể P / R | 0.674 / 0.889 | 0.711 / 0.856 |
| Vùng chữ P / R | 0.389 / 0.571 | 0.460 / 0.519 |
| Dấu vết thừa | 4 | 1 (1 `damaged_vehicle` trên một ô tô bình thường) + 4 `uncertain` |
| Cụm từ sai trong caption | 7 | 6 |
| Thời gian mỗi ảnh | 59.3 s | 61.5 s |

- **Chặn đổi nhãn sang nhóm cửa.**
  - Bỏ được 13 box vật thể thừa: 65 → 52.
  - Nhưng mất 4 box cửa ra vào và cửa sổ đúng ở cafe-1. Detector gán các box đó nhãn "broken glass", "broken door"
    và "metal pipe", và trước đây chúng thành box đúng nhờ chính đường đổi nhãn này.
  - Box thừa nhóm cửa còn lại là cửa sổ do chính detector báo với nhãn `window`.
- **Câu hỏi "có chữ không".**
  - Loại 44 box. Vùng chữ thừa giảm từ 45 xuống 25.
  - Có 4 vùng chữ thật bị loại nhầm: 2 biển hiệu, 2 chữ trên áo.
  - Box chữ do Qwen tự tìm vẫn chỉ đúng 9/35 (0.26).
  - Lỗi lớn nhất của vùng chữ giờ là nhầm loại (22 box, xem H2.2).
- **Lỗi đã sửa sau run này:** box mang nhãn chữ trả lời `no_text` bị loại luôn, kể cả khi nó là một vật thật.
  Ví dụ: túi ni-lông bị detector gán nhãn "text on clothing" ở station-3.
  Giờ box đó được hỏi tiếp, chỉ với các lớp không phải chữ trong danh sách nhãn thay thế.

### field-v4g: box chữ trả lời `no_text` vẫn được hỏi tiếp các lớp vật thể (09/12/2026)

| Chỉ số | v4f | v4g |
|---|---|---|
| Vật thể (precision / recall) | 0.711 / 0.856 | 0.706 / 0.862 |
| Vùng chữ (precision / recall) | 0.460 / 0.520 | 0.460 / 0.520 |

- Túi ni-lông ở station-3 được tìm lại, đúng mục đích của bản sửa.
- Một box khác cũng đi theo đường này nhưng thành box thừa.
- Các chỉ số còn lại không đổi.

## Quyết định scope (09/12/2026)

Chủ dự án đã trả lời ba câu hỏi:

1. **H1.1.4:** không cần nhận diện cửa sổ. Bỏ lớp `window`; nhóm cửa còn `door`, `gate`, `shutter`.
2. **H1.3.2:** có. Người ở xa gộp thành một mục "đám đông, khoảng N người".
3. **H2.3.3:** đồng ý gộp lớp vùng chữ: `place_info` vào `sign`, `product_label` vào `document_text`.

## Nguyên nhân lỗi của field-v4g: do detector, do Qwen hay do luật pipeline

Cách làm:

- Với mỗi box lỗi, so nhãn gốc của detector, lớp Qwen chọn và đáp án.
- Với mỗi box bị sót, tìm box detector gần nhất (trước bước chọn box) rồi xem số phận của nó trong pipeline.
- Ảnh cắt của mọi box lỗi đã được xem lại bằng mắt.

### Vật thể: 65 box lỗi, 25 box bị sót

| Nguyên nhân | Số box | Ai chịu |
|---|---|---|
| Detector đề xuất box trên vật không thuộc danh mục, Qwen giữ nguyên nhãn và xác nhận | 30 | Detector đề xuất, Qwen không lọc |
| Như trên, nhưng Qwen đổi sang một lớp khác rồi xác nhận (ghế cắt tóc thành `suitcase`, đồng hồ điện thành `tablet`, gạt tàn thành `card`) | 16 | Qwen |
| Box đúng vật nhưng sai lớp | 12 | Qwen 6. Detector gán nhãn sai và danh sách lựa chọn thiếu lớp đúng 6 (dao mang nhãn "stick" nên không có `blade_like`) |
| Box detector chỉ phủ một phần vật | 6 | Detector |
| Box trùng | 1 | Luật |

- Trong 46 box ở hai dòng đầu, khoảng 9 box có thể là **vật thật mà đáp án bỏ sót**: túi đeo trên người, điện thoại cầm tay, túi ni-lông. Cần người kiểm tra (H0.1).
- **Detector:**
  - Không có vật thể nào bị sót vì detector không thấy. Cả 25 box sót đều có box detector với IoU ≥ 0.5.
  - Nhưng 134 trên 342 box được hỏi Qwen (39%) là box không có thật. Điểm trung vị của box sai là 0.21, của box đúng là 0.48.
- **Qwen:**
  - Với 134 box không có thật, Qwen loại 58, để `uncertain` 23 và **xác nhận 53 (40%)**, thường với `class_p` từ 0.85 đến 1.0.
  - Với box thật, Qwen xác nhận 95%.
  - Có 30 trên 46 box sai giữ nguyên nhãn của detector, tức Qwen thiên về lựa chọn được đưa ra.
  - Người trong gương, trên TV hay poster bị nhận là người thật dù có lựa chọn `not_real_person`.
  - Cửa xe được nhận là `door`.
- **Box sót:**
  - 8 bị tính là sai lớp;
  - 7 do luật (`label_limit` 6, box trùng 1);
  - 4 do Qwen trả `background` cho cửa ở cafe-1 (hệ quả của H1.1.1, vì nhãn gốc là "broken glass" / "broken door");
  - 2 do Qwen để `uncertain`;
  - 4 có box detector nhưng không được ghép.

### Vùng chữ: 47 box lỗi, 37 box bị sót

| Nguyên nhân | Số box | Ai chịu |
|---|---|---|
| Qwen grounding: vùng đúng nhưng loại sai | 17 | Qwen |
| Qwen grounding: vùng không có chữ (áo, đồng phục), cộng 3 box trùng trên cùng một logo | 9 | Qwen |
| Box detector mang nhãn không phải chữ (stain, metal pipe, window, gate, shoulder bag) bị đổi sang lớp chữ qua nhãn thay thế | 9 | Luật, giống lỗi nhóm cửa đã chặn ở H1.1.1 |
| Box detector phủ quá rộng (cả TV, cả mặt tiền) | 4 | Detector |
| Box detector có chữ nhưng Qwen chọn sai loại | 5 | Qwen |
| Watermark ảnh ("facebook.com/…") | 2 | Đáp án: chữ thật nhưng không phải chữ trong cảnh |

- **Câu hỏi "có chữ không":** cho qua 12 vùng không có chữ, phần lớn là quần áo. Loại nhầm 4 vùng có chữ:
  - 2 tấm biển mờ ở streetfood-3, đáp án có thể sai;
  - 2 bảng tên nhỏ trên áo.
- **Box sót:**
  - 13 bị tính là sai lớp;
  - 11 do luật: `label_limit` 6, `region_limit` 2, box trùng 2, ngoài danh mục 1;
  - 8 cả detector lẫn Qwen grounding đều không thấy: chữ trên túi, thùng rác, mái hiên, chữ Thái, bảng giờ tàu;
  - 4 do Qwen trả `no_text`;
  - 1 box detector lệch.
- **Qwen grounding:**
  - Mất 16.1 s mỗi ảnh, nhiều hơn detector (6.8 s) và bước kiểm tra từng box (14.9 s).
  - Đổi lại có 9 box đúng mà detector không có, và 26 box sai.

### Phần khác

- **Caption:** 6 cụm từ sai đều đến từ box detector không có thật rồi được Qwen xác nhận.
  Hai trong số đó Qwen tự bịa, với `class_p` 0.94: "điện thoại" trên một khuôn mặt, "máy tính bảng" trên đồng hồ điện.
- **Scene (`place`):** 4 lỗi đều do Qwen chọn một địa điểm có trong danh mục thay vì `other`.
- **Thuộc tính:** toàn bộ lỗi thuộc thuộc tính đều do Qwen.

### Hướng sửa theo nguyên nhân

| Ai chịu | Việc làm |
|---|---|
| Luật (rẻ, chắc chắn) | `max_per_label` không áp cho vùng chữ và đồ mang theo. Thêm `text_region` vào `OWN_GROUP_ONLY`. Gộp box grounding trùng nhau dù khác nhãn. Nhãn "stick" và "knife" luôn kèm `blade_like`. Bỏ `window` và gộp lớp chữ (theo scope). |
| Detector | Ngưỡng riêng cho box chỉ OWLv2 báo (H1.5). Bỏ box nằm gọn trong một box lớn hơn cùng lớp. |
| Qwen | Đảo thứ tự lựa chọn hoặc đưa `other` lên đầu để giảm thiên lệch theo nhãn detector. Câu hỏi chọn lựa H1.2 và H1.4. Định nghĩa `door` là cửa của công trình, không phải cửa xe. H2.2 hỏi vật mang chữ. Thu hẹp grounding về biển hiệu, hoặc bỏ, để lấy lại khoảng 16 s mỗi ảnh. |
| Đáp án | Người kiểm tra khoảng 9 box vật thể nghi đáp án sót, 2 biển mờ và watermark (H0.1). |

### Bước 1 theo nguyên nhân: sửa luật và áp scope mới (field-v4h → v4j, 09/12/2026)

**Đáp án đã đổi**, nên mọi run trong bảng dưới đều được chấm lại bằng cùng một đáp án:

- Bỏ `window`; gộp `place_info` vào `sign` và `product_label` vào `document_text`.
  `score_field.py` đổi các lớp này giống hệt cho run cũ (`RETIRED`).
- Thêm 16 vật và biển hiệu thật mà đáp án còn thiếu: 4 cuốn sách, 5 túi ni-lông, 1 tờ giấy, 6 biển hiệu.
  Các vật này tìm thấy trong field-v4h và đã được xem lại bằng mắt.
  Đáp án trước đó dựng từ những run bị giới hạn 3 box mỗi nhãn, nên thiếu vật thứ 4 trở đi.

**Thay đổi trong code:**

- `max_per_label` chỉ áp cho nhóm xe, cửa và dạng vũ khí (`label_limit_groups`).
  Không áp cho đồ mang theo, giấy tờ và vùng chữ.
- `max_text_regions` tăng từ 8 lên 12.
- Lớp vùng chữ chỉ được đưa ra qua nhãn thay thế cho box có nhãn gốc thuộc các nhóm vùng chữ, thiết bị, giấy tờ, đồ mang theo hoặc xe (`ALTERNATIVE_FROM`).
- `stick_like` và `blade_like` luôn được hỏi cùng nhau (`WEAPON_SIBLINGS`).
- Chọn box vùng chữ:
  - box trùng nhau (IoU ≥ 0.5) bị gộp dù khác nhãn;
  - box detector được giữ trước box Qwen grounding;
  - không loại box nằm gọn trong box khác.
- "window" vẫn là nhãn hỏi detector, nhưng box mang nhãn này bị bỏ trước khi chọn box (`SINK_LABELS`).
  Ở v4h, khi bỏ hẳn nhãn này, detector gọi cửa sổ là "rolling shutter", và Qwen xác nhận chúng thành `door`.

**Kết quả** (cùng đáp án mới):

| Run | Vật thể P / R | Vùng chữ P / R | Chữ sai loại | Cụm từ sai trong caption | Thời gian |
|---|---|---|---|---|---|
| v4g | 0.733 / 0.837 | 0.506 / 0.524 | 17 | 6 | 61.5 s |
| v4h: luật và scope | 0.692 / 0.902 | 0.558 / 0.691 | 8 | 4 | 62.1 s |
| v4i: thêm nhãn sink "window" | 0.700 / 0.902 | 0.563 / 0.691 | 8 | 4 | 61.2 s |
| v4j: ưu tiên box detector cho chữ, giữ giới hạn cho cửa và vũ khí | **0.703 / 0.902** | **0.580 / 0.691** | **3** | **3** | 62.1 s |

**Nhận xét:**

- Recall tăng rõ ở cả hai danh sách; nhầm loại vùng chữ gần như hết.
- Precision vật thể giảm 0.03. Theo nhóm, số box (đúng, sai) từ v4g đến v4j:
  - giấy tờ (5, 6) → (12, 9);
  - đồ mang theo (34, 18) → (39, 22);
  - cửa (0, 4) → (0, 7): cửa xe, lưới tản nhiệt và hàng rào bị gọi là `door` / `gate`;
  - dạng vũ khí (2, 5) → (3, 6).
- Cửa vẫn chưa có box nào đúng. Đây là việc của H1.1.2 (câu hỏi có/không cho nhóm cửa).
- Box Qwen grounding được chọn giảm từ 35 xuống 11, với precision 0.55.
  Còn 5 biển hiệu sót vì `region_limit` khi giới hạn là 12.

## Phân tích từng bước của field-v4j (10/12/2026)

Dữ liệu lấy từ log của từng run: `detection/response.json`, `caption/*/calls.jsonl` (mỗi lượt hỏi Qwen kèm p và thời gian) và `caption_check`.
"Box thật" là box có IoU ≥ 0.5 với một mục trong đáp án.

| Bước | Số đo | Nhận xét |
|---|---|---|
| Detector | 900 box (45 mỗi ảnh); 778 thuộc danh mục; chỉ 37% là box thật | Precision theo nguồn: `fused` 81%, DINO 65%, **chỉ OWLv2 22%** (129/589) |
| Detector, recall | Vật thể **184/184**: nhãn đúng 150, đúng qua nhãn thay thế 31. Vùng chữ 64/84; 19 vùng không có box nào | Vật thể không bị sót ở bước này |
| Qwen grounding | 126 box, trong đó 98 là box mới; chỉ 36% box mới là chữ thật. Đóng góp riêng 6 vùng chữ đúng | Tốn **15.9 s mỗi ảnh (31%)** |
| Chọn box | Mất 6 vật thể và 10 vùng chữ (`region_limit` 5, trùng 5) | Lọc được nhiều box sai: trùng 91, `region_limit` 126, quá nhỏ 45 |
| Qwen kiểm tra lớp | Với box không thật của nhóm người, đồ mang theo, xe, thiết bị, giấy tờ, cửa: xác nhận 69, `uncertain` 7, **chỉ loại 19 (20%)** | 108/149 box sai được xác nhận đúng bằng lớp đứng đầu danh sách, tức nhãn của detector |
| Câu hỏi chọn lựa của dấu vết | Loại 35/42 box sai (**83%**) | Câu hỏi có lựa chọn "giống mà không phải" cụ thể thì hiệu quả |
| Câu hỏi có/không cho vũ khí | Trả lời "yes" cho 22/23 box sai | Không lọc được gì; chỉ ngưỡng `weapon_min_p` tạo ra `uncertain` |
| Câu hỏi "có chữ không" | Box không có chữ được cho qua 52/89; box có chữ được cho qua 63/67 | Lọc yếu |
| `class_p` | Từ 0.99 trở lên: 73% đúng; 0.9–0.99: 44%; dưới 0.9: 35% | Box rất nhỏ (dưới 0.2% ảnh) chỉ 49% đúng |
| Thuộc tính | 93% đúng; p ≥ 0.9: 96%; p < 0.7: 80% | Yếu nhất: `legibility` 0.79, `placement` 0.85, `lower_color` 0.85 |
| Caption | **6/20 bị cắt giữa câu** ở giới hạn 200 token; tới 10 câu dù prompt yêu cầu 1–3 câu | Ảnh càng đông vật thì caption càng thành danh sách, sự kiện chính bị mất |
| `caption_check` | 9 lỗi trên 8 ảnh, **cả 9 đều báo nhầm**: "cửa hàng", "biển số nhà", "sân, cổng", "túi ni lông" đều có trong facts | 8 lần viết lại vô ích, mỗi lần 6.4 s; ở barber-1, lần viết lại bỏ mất câu chính (cắt tóc) |
| Quan hệ trong caption | Ai cầm túi nào, ai ngồi trên xe nào: model tự bịa. `parent_id` có sẵn nhưng không được đưa vào facts | Scorer chưa đo loại lỗi này |
| Scene `place` | Danh mục không có ruộng, lớp học, văn phòng; model chọn sai với p tới 0.97 | `yard_gate` dẫn tới chữ "cổng" bị bịa trong caption |
| Thời gian | 51.3 s xử lý: grounding 15.9, kiểm tra 16.0, caption 11.2, detector 6.7, cổng ảnh 1.5 | 49% lượt hỏi kiểm tra là trên box không thật |

## Bước 2: câu hỏi kiểm tra vật có lựa chọn "giống mà không phải" và caption gom nhóm (10/12/2026)

Cả hai cải tiến chạy trên field-20 với detection của field-v4j (`run_field.py --detection-from`), nên mọi khác biệt chỉ đến từ Qwen. Pipeline tất định: run chỉ đổi caption cho kết quả vật thể giống hệt v4j. Ngưỡng và lựa chọn được chỉnh trên chính field-20, nên số liệu có phần lạc quan; cần kiểm lại trên field-20b.

**Mục 1: kiểm tra vật** (`object_check: choice`, `weapon_check: choice`, `weak_source`)
- Mỗi nhóm có các lựa chọn "giống mà không phải": nếu Qwen chọn một trong số đó thì box bị loại. Lớp của detector không bao giờ đứng đầu danh sách.
  - túi: "một phần của người";
  - xe: "quầy hàng, đồ đạc";
  - cửa: "cửa xe ô tô", "hàng rào, tường";
  - thiết bị, giấy tờ: "vật khác", "vật phẳng".
- Vũ khí được kiểm tra bằng câu hỏi chọn lựa (dụng cụ, đồ dùng, thanh hay ống gắn liền) thay cho câu hỏi có/không.
- Box chỉ OWLv2 tìm ra, điểm dưới 0.22, mà Qwen xác nhận với p dưới 0.95, thì để uncertain.
- Vùng chữ, và box có lớp chữ trong danh sách lựa chọn, giữ câu hỏi cũ.

**Mục 2: caption** (`caption_style: grouped`, 320 token)
- Đồ một người đang cầm hoặc đeo nằm trên dòng của người đó; vật còn lại đếm gộp theo tên và màu.
- Tên lớp chỉ lấy phần đầu ("xe đẩy", "biển hiệu", địa điểm "sân" thay cho "sân, cổng").
- Yêu cầu viết 2–3 câu, câu đầu nêu việc chính đang diễn ra. Caption bị cắt vì hết token thì kết thúc ở câu đầy đủ cuối cùng.
- Bước kiểm tra không báo lỗi những từ đã có trong danh sách vật, cũng như "cửa hàng", "số nhà".

| | v4j | chỉ mục 1 | chỉ mục 2 | cả hai (v4k-final) |
|---|---|---|---|---|
| Vật thể P / R (F1) | .703 / .902 (.790) | .786 / .859 (.821) | .703 / .902 | **.801 / .853 (.826)** |
| Box sai được xác nhận | 57 | 31 | 57 | 28 |
| Vùng chữ P / R | .580 / .691 | .576 / .631 | .580 / .691 | .580 / .691 |
| Lỗi caption theo đáp án | 3 | 1 | 3 | 0 |
| Caption bị cắt | 6 | 3 | 1 | 1 |
| Số chữ / câu mỗi caption | 117 / 4.8 | 109 / 4.7 | 77 / 3.6 | ~80 / 3.8 |
| Lần viết lại caption | 8 | 6 | 1 | 3 |
| Token sinh: kiểm tra / caption | 16.1k / 3.6k | 14.9k / 3.3k | 16.1k / 2.0k | ~15k / ~2.1k |

Cột "chỉ mục 1" là field-v4k-obj2, chưa có bản sửa cho vùng chữ. Thời gian chạy không so được, vì lúc chạy CPU bị một job khác chiếm (load 50 trên 12 nhân, mỗi lượt Qwen chậm tới 5 lần); vì vậy so bằng số token sinh.

**Hiệu quả từng lựa chọn của mục 1** (box sai bị loại / vật đúng bị mất):

| Lựa chọn | Kết quả |
|---|---|
| một phần của người | 16 / 2 |
| hàng rào, tường | 6 / 0 |
| nền (mô tả mới) | 10 / 1 |
| quầy hàng, đồ đạc | 4 / 2 |
| cửa xe, vật khác, thanh gắn liền | mỗi lựa chọn 1 / 0 |

Ba lựa chọn đã bỏ sau field-v4k-obj:
- "một phần của xe" (9 / 7): loại nhầm xe đỗ bị che một phần;
- "hàng hóa" (1 / 4): túi ni lông ở chợ chính là hàng hóa;
- cuốc, xẻng trong lựa chọn "dụng cụ" (0 / 2): phạm vi tính nông cụ là vật dạng gậy.

Luật OWLv2 điểm thấp loại 14 box sai nhưng mất 6 vật đúng; mô phỏng trên v4j dự báo 14 / 1. Sau khi bỏ áp cho vùng chữ, luật này còn 2 / 1.

**Còn lại sau bước 2:**
- 17 người sai: người trong gương, trên TV, người trong đám đông mà đáp án không đánh từng người (H1.3).
- 19 xe sai: chưa có lựa chọn "giống mà không phải" nào dùng được cho nhóm xe.
- Caption vẫn bịa quan hệ dù danh sách vật ghi đúng: "đứng trên xe đẩy" (market-1, market-2), "ngồi trên xe bán tải" (streetfood-3), "quỳ trên phương tiện" (construction-2). Cần thêm luật kiểm tra "trên + xe" cho người không ở tư thế trên xe.
- Một số caption vẫn dài hơn 70 chữ (motorbike-2, streetfood-1).
- Đánh giá sự kiện chính là đọc tay: caption mới nêu được khoảng 11–12 trong 14 ảnh có hoạt động rõ, bản cũ khoảng 3–4. Điểm số chưa đo phần này.

Cả hai mục được bật mặc định trong profile v4. Muốn quay về cách cũ: `--set object_check=legacy --set weapon_check=yes_no --set weak_source=off --set caption_style=legacy --set caption_max_tokens=200`.
