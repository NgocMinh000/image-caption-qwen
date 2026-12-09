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
