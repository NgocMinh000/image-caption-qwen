# Kế hoạch triển khai profile v4

Kế hoạch này làm theo [scope-v4.md](scope-v4.md). Mỗi giai đoạn kết thúc bằng một commit, kèm kiểm thử chạy được không cần GPU. Giai đoạn nào có số đo trên GPU thì kết quả được ghi vào cuối file này.

## Hiện trạng liên quan

- **Dùng lại được:**
  - detector (`app/detection.py`, `grounding_backend.py`, `vision_registry.py`, `vision_results.py`);
  - crop và khung đỏ (`staged.Views`, `crops.fit/expand`);
  - Qwen runtime (`app/qwen_backend.py`): chấm xác suất chữ cái đáp án (`letter_probabilities`), sinh ngắn (`write`);
  - ép format khi sinh (`constrained.SlotTemplate`);
  - lọc chữ đọc từ ảnh (`naming.strip_read_text`);
  - engine giữ model trên GPU, web, `run_field.py`, `score_field.py`.
- **Đã xoá (08/12/2026):** profile v1, v2 và code chỉ chúng dùng (region token, parity, JSON một lượt, crop v2), cùng tài liệu `iteration-1..3.md`. v3 còn lại làm mốc đến G7.
- **Checkpoint:** đã ghim Qwen3.5-4B abliterated ở `app/checkpoint.py` (G0).
- **Dữ liệu đo:** field-20 có 20 ảnh nhưng **chưa có `answer-key.json`**. Muốn có số đo thì phải gán nhãn trước.

## Ước lượng độ trễ (cần đo ở G0)

Ngân sách dưới khoảng 60 giây mỗi ảnh trên 4B. Các con số dưới đây là giả định, chưa đo.

| Bước | Số lượt gọi Qwen | Ước tính |
|---|---|---|
| Detector | 0 | 3–5 s |
| Cổng ảnh (1 JSON có ràng buộc) | 1 | 2–3 s |
| Qwen grounding | 1 lượt cho mỗi nhóm bật | 3–6 s mỗi nhóm |
| Kiểm chứng + thuộc tính, gộp thành 1 JSON cho mỗi vật | ≤ 16 | 1,5–2,5 s mỗi vật |
| Caption + soát | 2–4 | 5–8 s |

Hệ quả cho thiết kế:
- **Gộp kiểm chứng nhãn vào lượt thuộc tính.** Trường đầu tiên của JSON là `class`, chọn trong các ứng viên cộng `background` và `other`. Bỏ trắc nghiệm 4 thứ tự của v3.
- **Qwen grounding chỉ chạy cho những nhóm detector yếu**: vùng chữ, dấu vết, cửa/cổng, vật giống vũ khí. Nếu G0 cho thấy còn ngân sách thì bật thêm cho người và xe.

Cả hai quyết định đều chốt lại sau khi đo ở G0 và G4.

## G0. Nền: model 4B và số đo gốc

1. Ghim checkpoint Qwen3.5-4B:
   - `app/checkpoint.py`, `QWEN_DIRECTORY`, `scripts/download_models.py`;
   - nạp được bằng runtime hiện tại (Transformers đang khóa commit).
2. Chạy `scripts/probe_coordinates.py` trên 4B để xác nhận thang toạ độ grounding (0–1000 hay pixel).
3. Đo trên server: thời gian một forward chấm chữ cái, một lượt sinh 40 token, một lượt grounding, và VRAM đỉnh khi giữ detector và 4B cùng lúc.
4. Chạy v3 (đổi sang 4B) trên field-20 để làm mốc trước khi xoá v3.

Phần code đã làm: ghim `huihui-ai/Huihui-Qwen3.5-4B-abliterated@5581467d` (`app/checkpoint.py`), nới kiểm kiến trúc theo `text_config.hidden_size` (4B: 2560), thêm `scripts/benchmark_qwen.py`. Mọi bước đo chạy **trên server**, không chạy trên máy phát triển (GPU 8 GB không chứa được 4B BF16):

```bash
git pull && .venv-region-tokens/bin/python scripts/download_models.py
.venv-region-tokens/bin/python scripts/probe_coordinates.py --output eval-runs/g0-probe --thinking off
.venv-region-tokens/bin/python scripts/benchmark_qwen.py --images eval-data/field-20/images \
  --output eval-runs/g0-benchmark --with-detectors
.venv-region-tokens/bin/python scripts/run_field.py --images eval-data/field-20/images \
  --profile v3 --output eval-runs/field-v3-4b
```

Gửi lại `eval-runs/g0-probe/non-thinking/summary.json`, `eval-runs/g0-benchmark/summary.json` (và `records.json`) để ghi số đo vào cuối file này.

Lưu ý runtime: checkpoint 4B được lưu bằng Transformers 5.3 (`processor_config.json`, `tokenizer_config.json` dạng mới, chat template bật thinking mặc định). Code luôn truyền `enable_thinking=False`, nhưng chưa biết commit Transformers đang ghim có nạp được processor/tokenizer dạng mới không: lệnh đầu tiên trên server sẽ cho biết. Nếu không nạp được, phải nâng commit Transformers trước khi làm tiếp. Sau khi nạp được, thay `assets/region-token-processor/` (đang là bản 2B, chỉ dùng cho test) bằng file của bản 4B.

**Xong khi:** có bảng số đo trong file này và quyết định cuối về hai điểm thiết kế ở trên.

## G1. Schema và danh mục

1. Tạo `app/schema.py` làm nguồn duy nhất cho:
   - enum của cấp ảnh, từng lớp, bảng màu, nhãn `*_vi`;
   - hàm `validate(obj, scene)`: đổi giá trị ngoài enum thành `unknown`, đặt `color = null` khi hồng ngoại, đặt `needs_review` cho II.4.
2. Thu hẹp danh mục detector (`app/grounding_catalog.py`) theo scope:
   - người;
   - phương tiện (9 loại);
   - thiết bị (4 loại);
   - đồ cá nhân (7 loại);
   - vật giống vũ khí (nhãn detector vẫn mịn để tăng recall, nhưng ánh xạ về 3 nhóm hình thái);
   - giấy tờ (4 dạng);
   - lớp mới: dấu vết (9), vùng chữ (7), cửa/cổng (4).
3. Cập nhật `CONCEPT_FAMILIES` và `naming.py` theo danh mục mới.

**Xong khi:** kiểm thử bao phủ được mọi enum, ánh xạ nhãn detector sang lớp v4, và `validate`.

**Đã làm (08/12/2026):**
- `app/schema.py`: enum cấp ảnh và từng nhóm, nhãn `*_vi`, `validate` và `validate_scene`. Trường `class` của một vật là loại của nhóm đó (`vehicle_type`, `device_type`…), nên model chỉ trả lời một lần; `validate` chép sang trường loại. Áo và quần được hỏi dạng phẳng (`upper_type`, `upper_color`) rồi lồng lại thành `upper {type, color}`.
- `app/grounding_catalog.py`: 9 nhóm; nhãn detector vẫn mịn, mỗi nhãn ánh xạ về một lớp v4 (`LABEL_CLASS`). Họ khái niệm (`CONCEPT_FAMILIES`) giờ chính là lớp v4. `labels_for(group, image_type)` bỏ các dấu vết chỉ thấy ở ảnh gần khi ảnh là CCTV.
- `app/naming.py`: từ đồng nghĩa và danh sách vật ngoài danh mục theo danh mục mới.
- **Mốc v3:** đổi danh mục làm v3 khác đi, vì v3 gắn với danh mục cũ. Mốc v3 vì thế chạy từ commit `de8b483` (trước G1) trong một `git worktree`. Test riêng của v3 (`test_staged.py`, `test_naming_first.py`) đã bị xoá; code v3 còn lại đến G7.

## G2. Phát hiện và hình học

1. Tạo `app/qwen_grounding.py`:
   - mỗi nhóm một prompt theo kiểu cookbook, chỉ dùng nhãn của nhóm đó;
   - parse `bbox_2d` nới lỏng và đổi về pixel theo thang đo được ở G0;
   - nhóm nào được bật phụ thuộc vào `image_type` của cổng ảnh.
2. Gộp box Qwen với box detector: IoU ≥ ngưỡng và cùng lớp thì gộp, ghi `source`. Box chỉ đến từ Qwen vẫn đi tiếp sang kiểm chứng như box detector.
3. Tạo `app/geometry.py` để tính:
   - `region` 3×3 theo tâm box;
   - `area_ratio`;
   - `parent_id`: đồ vật, vùng chữ hoặc dấu vết gắn vào người hoặc xe có tỉ lệ chứa lớn nhất, trên một ngưỡng;
   - `attributes_enabled` theo cạnh ngắn tính bằng pixel;
   - `too_small` cho vùng chữ theo chiều cao box;
   - gợi ý `placement` từ `parent_id`;
   - số người trên xe hai bánh.
4. Chọn vùng: giữ cách của v3 (16 vật, người tính riêng). Vùng chữ và dấu vết có hạn mức riêng.

**Xong khi:** có kiểm thử hình học, gộp box và parse grounding với output mẫu, và một lượt chạy thật trên vài ảnh field-20 có vẽ box.

## G3. Cổng ảnh (mục III)

1. Thêm `EnumTemplate` vào `app/constrained.py`. Template tự viết khoá; giá trị chỉ được chọn trong cây token (trie) của các giá trị enum. Đây là một phiên bản tổng quát của `SlotTemplate` cho giá trị đóng.
2. Gọi một lượt trên ảnh toàn cảnh để lấy các trường ở mục 4.1 của scope.
   - `scene_disturbed` chỉ hỏi khi ảnh chụp gần và ở trong nhà.
   - Kết quả nằm ở `scene` của JSON đầu ra.

**Xong khi:** có kiểm thử `EnumTemplate` trên tiny model với tokenizer thật (giá trị luôn thuộc enum, kết thúc lượt đúng chỗ) và kiểm thử cổng với model kịch bản.

## G4. Kiểm chứng và thuộc tính từng vật

1. Mỗi vật được sinh một JSON có ràng buộc trên ảnh toàn cảnh có khung đỏ và crop:
   - trường `class` chọn trong các ứng viên (nhãn detector hoặc Qwen, nhãn thay thế, `background`, `other`);
   - sau đó là các thuộc tính lõi của lớp đó, chỉ khi `attributes_enabled`.
2. Trạng thái: `class` trùng họ ứng viên thì `confirmed`; `background` thì `rejected`; `other`, hoặc xác suất token đầu của `class` thấp, thì `uncertain`.
3. Vùng chữ: hỏi `region_type` và `legibility`. Lưu crop và đặt `needs_ocr` theo quy tắc trong scope.
4. Gọi `validate`, sau đó lọc trùng theo hình học như v3.
5. Đo trên field-20: độ trễ, tỉ lệ `unknown` của từng thuộc tính, và so tỉ lệ loại/giữ với trắc nghiệm của v3. Nếu bản gộp kém rõ, quay lại kiểm chứng trắc nghiệm với 2 thứ tự.

**Xong khi:** toàn luồng chạy với model kịch bản, và có số đo trên field-20 ghi ở cuối file.

**Đã làm (08/12/2026):**
- `app/object_check.py`: ứng viên `class` là lớp của nhãn detector hoặc Qwen, rồi lớp của các nhãn thay thế (tối đa 5), cộng `background`, `other`; box người có thêm `not_real_person` (poster, màn hình, gương, tượng). Thuộc tính đi theo lớp vừa chọn; ảnh hồng ngoại không hỏi màu. Trạng thái: lớp ứng viên thì `confirmed`; `other` hoặc xác suất lớp < `class_min_p` (0,5) thì `uncertain`; `background` hoặc `not_real_person` thì `rejected` (đưa vào `candidates`).
- `app/v4.py` điều phối toàn luồng; `pipeline.run_image` nạp Qwen trước vì cổng ảnh quyết định detector hỏi gì. Vùng chữ được lưu crop và đặt `needs_ocr` khi `legibility` là clear / blurry / partly_covered và box không `too_small`.
- **Jump-forward decoding** (`constrained.jump_forward`): token bắt buộc của template (khoá, ngoặc) được nạp thành cụm trong một forward. Mỗi forward trên V100 bị giới hạn bởi CPU (khoảng 1.100 kernel/token vì Gated DeltaNet chạy bằng PyTorch thuần, 62 ms/token), nên cách này giảm thời gian một vật có đủ thuộc tính người từ 8,4 s xuống 1,5 s. Đã kiểm: cụm token cho cùng logits với từng token (sai lệch 0,002, FP16), và tiny model cho kết quả giống greedy từng bước.
- Qwen grounding mặc định chỉ còn `text_region` và `trace`. Thử trên ảnh thật: nhóm `weapon_like` gọi ván trượt là gậy, còn nhóm `entrance` chỉ lặp lại box detector.

## G5. Caption và kiểm tra theo JSON

1. Viết caption từ các dòng sự thật dựng từ JSON: cấp ảnh, người, vật, dấu vết, vùng chữ (chỉ nói "có biển số", không nói nội dung). LLM được tự viết quan hệ giữa các vật.
2. Soát caption bằng code trước, không gọi model:
   - vật trong danh mục mà JSON không có;
   - màu khác với JSON, hoặc có màu khi ảnh hồng ngoại;
   - số đếm sai;
   - tên vũ khí cụ thể;
   - chữ đọc từ ảnh.

   Có lỗi thì viết lại một lần, nếu vẫn sai thì cắt mệnh đề hoặc câu (`drop_clauses`, `drop_sentences`).
3. Bỏ `relate`, `predicates` và phần soát hành động trong caption.

**Xong khi:** có kiểm thử cho từng loại lỗi soát, và caption field-20 không còn lỗi thuộc các loại trên.

**Đã làm (08/12/2026):** `app/caption_v4.py`. Các dòng sự thật chỉ lấy vật `confirmed`. Soát bằng code năm loại: `unsupported` (kể cả tên hình dạng như "vật có hình dạng giống súng" khi JSON không có lớp đó), `colour` (màu trong vòng 3 từ sau vật hoặc áo/quần/mũ, so với màu trong JSON), `infrared_colour`, `count` (chỉ khi số ≥ 2 lớn hơn số trong JSON), `weapon_name`; chữ đọc từ ảnh bị xoá bằng regex như trước. Sai thì viết lại một lần, còn sai thì cắt mệnh đề. Các hàm dùng chung (`drop_clauses`, `clean_caption`…) chuyển sang `app/caption_text.py`, phần dựng ảnh sang `app/views.py`.

## G6. Đầu ra, giao diện, đánh giá

1. Bố cục kết quả mới `v4`:
   - `scene`, `objects`, `text_regions`, `traces`, `candidates`, `caption`, `caption_check`, `timing`;
   - không còn `relations`.
2. Cập nhật web (`app/web.py`):
   - hiện bảng cấp ảnh, thuộc tính và vùng 3×3;
   - lọc theo `needs_review` và `needs_ocr`;
   - xem crop vùng chữ.
3. Mở rộng bộ chấm:
   - `evaluation/field.py`, `scripts/score_field.py`: chấm cấp ảnh, thuộc tính (độ chính xác khi khác `unknown`, và coverage), vùng chữ, dấu vết;
   - lệnh `draft` sinh nháp đáp án theo schema v4.
4. **Gán nhãn field-20 (cần bạn làm):** dùng `draft` rồi `draw` để duyệt và sửa JSON. Ước tính 2–3 giờ cho 20 ảnh.

**Xong khi:** có bảng điểm v4 trên field-20, đặt cạnh mốc v3 đo ở G0.

**Đã làm (08/12/2026):**
- Bố cục `v4` (`app/v4.py`): `scene`, `objects`, `text_regions`, `traces`, `candidates` (rejected, duplicate, not_checked), `caption`, `caption_check`, `timing`, cùng `gate`, `grounding`, `usage`, `runtime`. Không còn `relations`.
- Web: bước chạy riêng cho v4; bảng cấp ảnh (giá trị `unknown` hiện mờ, độ tin khi rê chuột); bộ lọc `needs_review` và `needs_ocr`; ngăn chi tiết có thuộc tính, vùng 3×3, `parent_id`, lớp và ứng viên; crop Qwen nhận được, gồm cả crop vùng chữ.
- Bộ chấm `evaluation/field_v4.py` cho đáp án phiên bản 2 (định dạng ở đầu file). `scripts/score_field.py` tự chọn bộ chấm theo `version`: `draft` từ kết quả v4 tạo đáp án phiên bản 2, `draw` vẽ cả ba danh sách. Kết quả v3 chấm được phần phát hiện (nhãn ánh xạ về lớp v4), nên đặt được cạnh v4 trong cùng bảng.
- **Còn lại G6.4 (cần bạn):** chạy v4 trên field-20, `draft`, `draw`, rồi sửa đáp án.

## G7. Dọn code cũ

v1, v2 đã được xoá trước (08/12/2026). Còn lại:

1. Xoá profile v3: `staged.py` sau khi đã chuyển phần dùng lại sang module v4, các bước `relate`/`predicates`, kiểm thử riêng của v3, và `research-output-quality.md`, `p0-results-and-answer-key.md`, `p1-p5-staged.md` nếu không còn được tham chiếu.
2. `DEFAULT_PROFILE = "v4"`. Cập nhật CLI, web, `evaluate.py`, `run_field.py`, README.

**Xong khi:** bộ kiểm thử và ruff đều qua, README chỉ còn mô tả v4.

**Đã làm (08/12/2026):**
- Xoá `app/staged.py`, `evaluation/field.py` (đáp án v1), `selection.merge_objects`, `results.split`, `constrained.SlotTemplate`/`parse_slots`, `naming.head`, profile v3 và các override chỉ v3 dùng (`accept`, `agree`, `relation_accept`, `permutations`, `open_naming`). Cấu hình detector nằm ở `profiles.DETECTION`.
- `DEFAULT_PROFILE = "v4"`. `pipeline.run_image` chỉ còn v4 và `detect`; web chỉ còn các bước của v4 và bỏ khung tương tác; `score_field.py` chỉ nhận đáp án version 2; `evaluate.py`, `run_field.py`, README nói về v4.
- `results.all_objects` và `field_v4` vẫn đọc được kết quả v3 đã lưu, để chấm mốc v3 (commit `de8b483`) theo phát hiện vật.
- Test v3 chuyển sang v4: `person_backend` là `EnumBackend`; Qwen nạp trước detector nên test thứ tự nạp đổi theo. Xoá `research-output-quality.md`, `p0-results-and-answer-key.md`, `p1-p5-staged.md`.

## Thứ tự và phụ thuộc

G0 → G1 → G2 và G3 (làm song song được) → G4 → G5 → G6 → G7.

Có thể bắt đầu G6.3–G6.4 (bộ chấm và nháp đáp án) ngay sau G1, để có đáp án sẵn sàng trước khi đo G4.

## Rủi ro

- **Checkpoint 4B:** bản trên server là bản gốc `Qwen/Qwen3.5-4B` hay bản abliterated? Có cần dùng chung revision không? Việc này ảnh hưởng tới việc ghim checkpoint và receipt.
- **Gộp kiểm chứng vào lượt thuộc tính** có thể đưa lại thiên vị vị trí mà v3 đã khử. Phải đo ở G4 trước khi bỏ hẳn cách cũ.
- **Danh mục detector hẹp hơn** có thể làm giảm recall với các vật trước đây được tìm nhờ nhãn gần nghĩa (ví dụ "hoe" để tìm vật dài). Nên giữ nhãn detector mịn và ánh xạ về lớp v4, không xoá hẳn.
- **20 ảnh là ít** cho 30+ thuộc tính. Số đo chỉ dùng để phát hiện lỗi lớn, chưa đủ để đặt ngưỡng giữ hay bỏ thuộc tính như file khả thi đề xuất.

## Số đo

### G0 (08/12/2026, Tesla V100-SXM2-32GB)

**Runtime.**
- V100 không có BF16 phần cứng, nên chạy **FP16**: `runtime_dtype` chọn BF16 khi compute capability ≥ 8, còn lại FP16; ép bằng `QWEN_DTYPE`.
- FP16 khớp FP32 trên cùng input: top-5 token trùng, KL ≈ 4·10⁻⁶, không có giá trị vô hạn.
- Processor và tokenizer dạng Transformers 5.3 nạp được với commit đang ghim.
- Server không có trình biên dịch C, nên `USE_HUB_KERNELS=NO`: Gated DeltaNet và causal conv1d chạy bằng PyTorch thuần (đúng nhưng chậm hơn).
- Qwen 4B FP16 chiếm 8,55 GiB VRAM, nạp trong 8,6 s.

**Thang toạ độ** (`probe_coordinates.py`, 6 cảnh tổng hợp, 24 hình chữ nhật, non-thinking):

| | abliterated (ghim) | `Qwen/Qwen3.5-4B` gốc |
|---|---|---|
| Model ghi box: IoU trung bình theo thang 0–1000 | 0,30 (7/24 ≥ 0,5) | 0,37 (8/24) |
| … theo pixel ảnh đã resize | 0,11 | 0,09 |
| Đọc box trong prompt, JSON 0–1000 | 1,00 | 1,00 |
| Đọc box trong prompt, pixel gốc | 0,54 | 0,54 |

- Thang là **0–1000**, cả khi ghi lẫn khi đọc box.
- Model đặt tâm gần đúng, nhưng các box trong một cảnh thường cùng một kích thước (ví dụ 185×350 cho cả 4 hình). Box của Qwen vì thế chỉ là đề xuất vùng thô; phải đo trên ảnh thật (`benchmark_qwen.py`) mới quyết định được G2.
- Bản abliterated và bản gốc gần như nhau, nên abliteration không phải nguyên nhân.

### G4–G5 (08/12/2026, chạy thử một ảnh COCO 640×480, không phải field-20)

Ảnh `000000087038` (sân trượt ván, có người, xe đạp, chữ trên tường), V100, FP16:

| Bước | Ban đầu (4 nhóm grounding, sinh từng token) | Jump-forward, 2 nhóm grounding |
|---|---|---|
| Cổng ảnh | 5,3 s | 1,7 s |
| Detector (DINO + OWLv2, 9 nhóm) | 13,7 s | (dùng lại) |
| Qwen grounding | 35,7 s | 19,3 s (vùng chữ 15,9 s / 251 token) |
| Kiểm chứng + thuộc tính | 40,2 s (22 vật) | 10,7 s (17 vật) |
| Caption | 7,3 s | 9,2 s |
| Tổng (không tính nạp model) | 102 s | 41 s + detector ≈ 55 s |

Đây là số đo runtime, chưa phải số đo chất lượng: chất lượng cần đáp án field-20 (G6).


### field-20, lượt đầu và sau khi siết vũ khí, dấu vết (09/12/2026, V100, FP16)

Chưa có đáp án, nên đây là số đếm và đọc tay, chưa phải precision.

Lượt đầu (`eval-runs/field-v4`) báo giả nhiều ở hai nhóm nhạy cảm:
- box "phone" thành `blade_like` p 1,00, "hammer" và "metal pipe" thành `gun_like`;
- Qwen grounding vẽ fire, smoke, burn_mark trên ảnh thường (tiệm cắt tóc, quán cà phê, lớp học), có khi cùng một box cho cả bốn lớp;
- "bloodstain" từ detector giữ lại với box 14–17% ảnh.

Sửa: lớp vũ khí chỉ đến từ nhãn detector của chính box, rồi qua một câu có/không riêng (`weapon_min_p` 0,8); Qwen grounding chỉ cho vùng chữ; bỏ nhãn "bloodstain"; vết bẩn, vết cháy, kính vỡ trên 10% ảnh bị bỏ (`too_large`).

| | Lượt đầu | Sau khi sửa (`field-v4b`) |
|---|---|---|
| Thời gian trung bình / trung vị / chậm nhất | 61,8 / 64,4 / 100 s | 49,4 / 48,7 / 75,5 s |
| Qwen grounding trung bình | 26,3 s | 15,9 s |
| Vũ khí confirmed / uncertain | 23 / 3 | 7 / 13 |
| Dấu vết confirmed / uncertain | 22 / 15 | 21 / 0 |
| fire (mọi trạng thái) | 9 | 0 |

Còn lại: 7 vũ khí confirmed đều là vật dài thật (gậy bóng chày, xẻng, dùi cui, xà beng, thanh sắt). Dấu vết còn báo giả: "sack", "fallen object", "puddle" thành `stain`, thùng các-tông trong tiệm thành `object_on_road`. Cổng ảnh xếp cả 20 ảnh là `close_up`.

### field-20, câu có/không cho dấu vết (09/12/2026, `field-v4c`)

Mọi dấu vết qua một câu có/không (`trace_min_p` 0,8); `object_on_road` không hỏi trên ảnh trong nhà. Thời gian không đổi (49,6 s trung bình). Dấu vết confirmed 21 → 15, uncertain 0 → 3; thùng các-tông trong tiệm cắt tóc đã hết.

Nhưng đọc crop của 11 dấu vết còn confirmed thì gần như tất cả sai: ghế chờ có người ngồi thành `object_on_road`, mặt đường và vỉa hè trống thành `stain`, lưỡi cuốc thành `object_on_road`, tấm gỗ thành `stain`. Model trả "yes" ở p 0,83–0,99, nên câu có/không với 4B nghiêng hẳn về "yes" cho dấu vết, và nâng ngưỡng không cứu được.

### field-20, hai cách xử lý dấu vết (09/12/2026)

Cả hai lượt đã bỏ giới tính, tuổi (scope sửa 09/12/2026): từ chỉ giới tính, tuổi trong caption 24 → 0. Thời gian không đổi (~49,5 s).

| | `field-v4c` (có/không) | `field-v4d-choice` (`trace_check=choice`) | `field-v4d-off` (`traces_off=stain,object_on_road`) |
|---|---|---|---|
| Dấu vết confirmed / uncertain | 15 / 3 | 6 / 0 | 4 / 4 |
| Đúng khi xem crop | ~0 | 1 (khói), 1 lưng chừng (lá rác trên đường) | 1 (khói) |

- choice loại phần lớn box bằng "mặt đường, sàn, tường bình thường". Còn sai: xe đỗ bình thường thành `damaged_vehicle`, vũng nước phản chiếu thành `stain`, mép vỉa hè ướt thành `broken_glass`, một mảng tóc thành `burn_mark`.
- off: box "sack", "puddle" chuyển sang lớp dấu vết khác (`burn_mark`) và vẫn qua câu có/không.
- Phần lớn đề xuất sai đến từ nhãn detector "puddle", "debris on road", "debris stain".

### field-20, mặc định mới (09/12/2026, `field-v4e`)

`trace_check` mặc định là `choice`; bỏ nhãn detector "puddle", "debris on road".

| | Lượt đầu `field-v4` | `field-v4e` |
|---|---|---|
| Thời gian TB / trung vị / chậm nhất | 61,8 / 64,4 / 100 s | 48,6 / 47,2 / 76,3 s |
| Vũ khí confirmed / uncertain | 23 / 3 | 7 / 13 |
| Dấu vết confirmed / uncertain | 22 / 15 | 4 / 3 |
| Từ chỉ giới tính, tuổi trong caption | 33 | 0 |

4 dấu vết confirmed, xem crop: khói (đúng), mảng đường ướt có lá rác thành `stain` (lưng chừng), xe đỗ bình thường thành `damaged_vehicle` (sai), mảng tóc thành `burn_mark` (sai, nhãn detector "burn mark").
