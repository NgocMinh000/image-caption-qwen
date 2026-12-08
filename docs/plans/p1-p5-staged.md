# P1–P5: profile v3 "kiểm chứng trước, mô tả sau"

Triển khai mục 3 của `research-output-quality.md`. Mới viết mã và kiểm thử bằng model thay thế cùng tiny model; **chưa chạy với Qwen thật**. Profile v3 là mặc định; v1 và v2 đã bị xoá (08/12/2026). v3 sẽ được thay bằng v4, xem `v4-plan.md`.

## 1. Phần nào nằm ở đâu

| Bước | Nội dung | Mã |
|---|---|---|
| P0 | Tách `objects`, `candidates`, `groups`; đáp án và bộ chấm | `app/results.py`, `evaluation/field.py`, `scripts/score_field.py` |
| P1 | B1 kiểm chứng từng vùng bằng chấm xác suất; B2 lọc trùng theo hình học | `staged.candidates`, `decide`, `Asker.choose`, `mark_duplicates`; top-k nhãn OWLv2 ở `detection.label_alternatives` |
| P2 | B3 mô tả từng vùng, người theo mẫu cố định; người tính riêng khỏi giới hạn vùng | `staged.describe`, `person_sentence`; `select_regions(max_people=...)` |
| P3 | B5 caption từ sự thật đã kiểm chứng; B6 soát caption | `staged.write_caption`, `check_caption`; `naming.strip_read_text` |
| P4 | B4 tương tác theo cặp người × vật | `staged.propose_pairs`, `predicates`, `relate` |
| P5 | Ép cấu trúc khi sinh | `app/constrained.py` (`SlotTemplate`) |

Thao tác với model nằm ở `RegionTokenBackend` (`app/region_token_backend.py`), gồm hai hàm:
- `letter_probabilities`: một forward, đọc xác suất token đầu tiên của câu trả lời trên các chữ cái A, B, C…
- `write`: sinh greedy ngắn, có thể ép phần đầu câu (`answer_prefix`) hoặc ép mẫu (`template`).

Mỗi lượt gọi được ghi vào `caption/<attempt>/calls.jsonl`, gồm prompt, thứ tự đáp án, xác suất và văn bản sinh ra.

## 2. Khác với bản kế hoạch ở đâu, và vì sao

- **Chấm chữ cái đáp án thay vì likelihood của cả cụm tên.**
  - Kế hoạch đề xuất cộng log-likelihood của từng tên ứng viên, có chuẩn hóa độ dài.
  - Trong mã, các tên được liệt kê thành A–H, rồi chỉ đọc xác suất của chữ cái ở token đầu tiên.
  - Lợi ích:
    - mỗi câu hỏi chỉ tốn một forward;
    - không bị lệch theo số token của tên tiếng Việt, vốn là rủi ro đã ghi cho P1;
    - không cần copy KV cache, việc dễ lỗi với cache lai của Qwen3.5.
  - Thiên vị vị trí được xử lý bằng cách chấm 4 lần: một thứ tự trộn có seed, bản xoay nửa vòng, và đảo ngược của cả hai, rồi lấy trung bình (`permutations`, mặc định 4; trước là 2). Họ thắng phải thắng ở ≥ 75% số thứ tự (`agree`), nếu không vùng là `uncertain`.
  - `letter_mass` cho biết model dồn bao nhiêu xác suất vào các chữ cái. Nếu số này thấp, model muốn trả lời kiểu khác và kết quả cần xem lại.
- **Xác suất được cộng theo họ nhãn trước khi so ngưỡng.** Nhờ vậy, khi danh sách có cả "ô tô" và "taxi", phiếu không bị chia đôi rồi rơi xuống `uncertain`. Nhãn trả về là nhãn có xác suất cao nhất trong họ thắng.
- **Không đưa "người" làm đáp án cho box vật.** Crop của ba lô thường thấy cả người đeo, nên nếu có đáp án "người", người đó sẽ bị đếm hai lần. Box người thì có thêm đáp án "hình người trong tranh, ảnh, gương, màn hình", thay cho regex `NOT_REAL_PERSON` của v2.
- **Kiểm tra có/không kiểu VQAScore chỉ dùng ở B6.** B1 đã có xác suất trên cả danh sách, nên bỏ lần hỏi thứ hai để tiết kiệm forward.
- **XGrammar:** runtime đang ghim không có gói này, và v3 không còn sinh JSON nào. Đầu ra có cấu trúc duy nhất là mẫu mô tả người. `SlotTemplate` tự ép mẫu này:
  - tên các dòng được ghi sẵn, đúng thứ tự;
  - mỗi giá trị tối đa `person_value_tokens` token và kết thúc bằng xuống dòng;
  - sau dòng cuối thì kết thúc lượt;
  - model không bỏ, đảo hay thêm dòng được.

  Phần JSON của v2 vẫn đọc nới lỏng như cũ.
- **Mô tả vật bắt đầu bằng tên đã kiểm chứng** (`answer_prefix`). Câu luôn nói về đúng vật đó, nên không cần bước dò cụm danh từ đầu để bắt lệch vùng trong pipeline. Bộ chấm P0 vẫn dò để đo.
- **Caption:**
  - Hành động của người được gộp vào dòng mô tả người, vd. "…; đang đeo ba lô, cầm cái cuốc". Vì vậy prompt caption không có ID nào để model chép.
  - Người quá nhỏ chỉ được đếm, không được tả.
  - Quần áo nằm trong box người không có dòng riêng.

## 3. Ngưỡng và cách chỉnh

| Khóa (`PROFILES["v3"]`) | Mặc định | Ý nghĩa | Override |
|---|---|---|---|
| `caption.accept` | 0.5 | Xác suất họ nhãn tối thiểu để `confirmed`/`corrected` | `accept` |
| `caption.permutations` | 4 | Số thứ tự đáp án mỗi câu hỏi | `permutations` |
| `caption.agree` | 0.75 | Tỉ lệ thứ tự phải chọn cùng họ thắng | `agree` |
| `caption.open_naming` | bật | Model tự gọi tên vùng trước trắc nghiệm | `open_naming` |
| `caption.depiction_reject` | 0.8 | "Người không có thật" chỉ loại người từ ngưỡng này | |
| `caption.strong_accept` | 0.8 | Thắng được tên tự gọi thuộc họ khác | |
| `caption.describe_prefix_min` | 0.7 | Dưới ngưỡng (hoặc thứ tự lệch) tên chỉ là gợi ý khi tả | |
| `detection.object_merge_iou` | 0.8 | Gộp box cùng vật có nhãn khác họ | |
| `caption.alternatives_min_score` | 0.05 | Điểm OWLv2 tối thiểu để thành đáp án | |
| `caption.relation_accept` / `relation_min` | 0.6 / 0.35 | Tương tác `confirmed` (cần thêm đồng thuận thứ tự) / `uncertain` | `relation_accept` |
| `caption.caption_keep` | 0.5 | P(có) tối thiểu để caption giữ một vật chưa kiểm chứng | |
| `caption.describe_min_side` | 40 px | Box nhỏ hơn thì không tả chi tiết | |
| `selection.max_regions` / `max_people` | 16 / 20 | Số vật và số người tối đa | `max_regions`, `max_people` |

Các ngưỡng này mới là giá trị khởi điểm. Cách chỉnh:
1. Duyệt đáp án P0.
2. Chạy v3 một lần.
3. Đọc `verification.options` và `letter_mass` của từng vật để chọn `accept`, sao cho precision theo nhóm tăng mà recall người không giảm.

## 4. Chi phí mỗi ảnh (ước tính, chưa đo)

Với R vùng, A vùng được chấp nhận, P cặp tương tác và C câu hỏi soát caption:

- forward chấm điểm: 2R + 2P + 2C;
- lượt sinh: A, cộng 1 lượt caption, cộng tối đa 1 lượt viết lại.

Mỗi forward gồm khoảng 256 token toàn cảnh, tối đa 256 token crop và phần chữ. Mô tả vật tối đa 48 token, mẫu người khoảng 130 token, caption 160 token. Như vậy v3 gọi model nhiều lần hơn hẳn v2 (1 lượt sinh), nhưng mỗi lượt ngắn. Tốc độ để xử lý sau, theo thứ tự đã thống nhất.

## 5. Chạy và so sánh

```bash
# Chạy 10 ảnh hiện trường với v3, mỗi ảnh một tiến trình (vừa 8 GB VRAM)
.venv-region-tokens/bin/python scripts/run_field.py --images eval-data/field-20/images \
  --profile v3 --output eval-runs/field-v3
# Sau khi đáp án đã duyệt: chấm v3 và mốc field-iter3-final trên cùng ảnh
.venv-region-tokens/bin/python scripts/score_field.py score \
  --key eval-data/field-20/answer-key.json --results eval-runs/field-v3 \
  --out eval-runs/field-v3/score.json
.venv-region-tokens/bin/python scripts/score_field.py score \
  --key eval-data/field-20/answer-key.json --results eval-runs/field-iter3-final \
  --out eval-runs/field-iter3-final/score.json
```

Có thể xem kết quả trong giao diện web: chọn cả v3 và v2 để so sánh cạnh nhau. Bấm vào một vật để xem xác suất từng đáp án. Mục "Sửa và soát" liệt kê các câu hỏi có/không, bản nháp caption và những câu đã bị bỏ.

## 6. Rủi ro còn lại

- Chưa đo trên Qwen thật, nên chưa biết:
  - model 2B có trả lời bằng một chữ cái hay không (`letter_mass`);
  - ngưỡng 0,5 có hợp không;
  - mô tả người có chép gợi ý của mẫu hay không. Giá trị trùng nguyên văn gợi ý thì đã bị bỏ, nhưng chép một phần thì chưa bắt được.
- Danh sách động từ theo loại vật (`staged.predicates`) soạn tay, chưa phủ mọi tình huống.
- Soát caption chỉ thấy các vật có trong từ điển tiếng Việt (`app/naming.py`). Vật diễn đạt lạ, hoặc vật ngoài 6 nhóm, không được soát.
- Ghép cặp tương tác dựa vào việc box chạm nhau. Người lái ô tô ngồi khuất bên trong sẽ không được hỏi.

## 7. Sửa sau khi phân tích 3 ảnh hiện trường (staged-v2)

Phân tích lỗi caption trên farmer-1, construction-2, market-1 (DINO và LLMDet base) cho thấy phần lớn lỗi nằm ở cách hỏi, không chỉ ở detector:
- 26% câu kiểm chứng đổi họ thắng khi đổi thứ tự đáp án; thiên vị chữ cái rõ (B được 0,49 khi có 3 đáp án, E và H gần 0 khi có 8);
- trắc nghiệm ép chọn nhãn gần nhất khi danh mục thiếu vật (máy hàn thành "quạt", dây khẩu trang thành "khuyên tai"), còn khi hỏi mở model gọi đúng;
- đáp án "hình người trong tranh, ảnh…" kéo người thật xuống (0,59–0,62) vì mọi câu hỏi đều là ảnh;
- tên bị ép làm đầu câu mô tả khiến model tả cái cuốc như "dùi cui";
- hai box của cùng cái cuốc mang nhãn khác họ đi qua như hai vật.

Đã sửa:
1. **Tự gọi tên trước** (`name_region`): tên ánh xạ vào danh mục thì thành đáp án; không ánh xạ được thì lời của model thành đáp án thay "vật khác". Chọn lời đó: vật ngoài danh mục → `uncertain`, hoặc `rejected` nếu là thứ đã biết ngoài 6 nhóm. Tên tự gọi thuộc họ khác với họ thắng (xác suất < 0,8) → `uncertain`.
2. **Người không có thật** viết lại không có chữ "ảnh"; chỉ loại khi ≥ 0,8, thấp hơn thì quyết định lại khi bỏ đáp án đó.
3. **4 thứ tự và tiêu chí đồng thuận**: nền/không thật mà các thứ tự không đồng ý thì `uncertain` chứ không loại.
4. **B3–B5**: tên chỉ là gợi ý khi chưa chắc; đồ đeo chỉ có "đeo"/"đội"; tương tác cần đồng thuận; mỗi dòng sự thật mở đầu bằng tên vật và prompt caption cấm chuyển chi tiết giữa các dòng.
5. **Danh mục**: máy hàn, khẩu trang, giày thể thao, túi ni lông (số forward detector không đổi: 25).
6. **Detection**: gộp box cùng vật khác họ (IoU ≥ 0,8), trừ người.

Lần chạy lại thứ nhất còn 4 lỗi, đã sửa tiếp:
7. Tên tự gọi không có trong danh mục ("đùi cày", "băng dính") cũng giữ nhãn thắng dưới 0,8 lại ở `uncertain`; trước đó chỉ tên thuộc họ khác mới làm vậy.
8. Đồ gắn cố định (đèn, điều hòa, tủ lạnh, máy giặt, camera an ninh) không được hỏi động từ.
9. Prompt caption bỏ danh sách nơi chốn ví dụ (model đã viết "không có đường phố hay lớp học") và thêm "không nêu những gì không có".
10. Soát caption thêm hành động (cầm, dùng, vác, xách, đẩy, dắt, làm việc với + vật): hành động không có tương tác đã xác nhận với vật cùng họ, và không do dòng sự thật nói, bị viết lại, rồi chỉ mệnh đề chứa nó bị cắt; câu chỉ bỏ hẳn khi mệnh đề đầu chứa nó (mechanic-1: cái cưa treo trên tường bị viết thành người cầm cưa, rồi chi tiết của cưa chuyển sang người thứ hai).

Chi phí: mỗi vùng thêm 1 lượt sinh ngắn (≤ 16 token) và gấp đôi số forward trắc nghiệm (4 thay vì 2).
