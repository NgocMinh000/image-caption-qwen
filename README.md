# Caption ảnh tiếng Việt cho 6 nhóm đối tượng

Luồng: ảnh → DINO/OWLv2 tìm vật trong 6 nhóm (người, phương tiện, thiết bị điện tử, đồ vật cá nhân, công cụ/vật giống vũ khí, giấy tờ) → Qwen3.5 kiểm chứng từng vật → caption, danh sách đối tượng và tương tác bằng tiếng Việt. Mọi đối tượng trả về đều thuộc 6 nhóm này.

Trạng thái: profile **v3** (`app/profiles.py`, `app/staged.py`) là luồng duy nhất. Scope mới (mô tả ảnh hiện trường CSHS, JSON có cấu trúc là sản phẩm chính) đã chốt trong `docs/plans/scope-v4.md`; v4 sẽ thay v3 theo `docs/plans/v4-plan.md`. v1 và v2 đã bị xoá.

v3 tóm tắt:

| Bước | Cách làm |
|---|---|
| Detection | Grounding DINO (hoặc LLMDet) với tối đa 12 nhãn mỗi prompt, cộng OWLv2 một forward cho mọi nhãn và top-5 nhãn OWLv2 cho mỗi box. Ngưỡng box / text / OWLv2: 0.30 / 0.25 / 0.16 |
| Lọc trùng | NMS trong từng detector theo họ nhãn, fusion lấy trung bình box, gộp box cùng vật khác họ; sau kiểm chứng lọc trùng theo hình học |
| Chọn vùng | 16 vật, người tính riêng tối đa 20; bỏ box nhỏ hơn 20 px hoặc 0,05% ảnh; người ×2, quần áo ×0,5; mỗi nhãn tối đa 3 box (trừ người) |
| Qwen nhìn vùng | Mỗi câu hỏi một vùng: toàn cảnh có khung đỏ cộng crop có khung đỏ |
| Cách hỏi | Trắc nghiệm, chấm xác suất chữ cái đáp án; mô tả và caption là lượt sinh ngắn riêng. Greedy, không thinking, chặn token chữ Hán/Nhật/Hàn; mẫu mô tả người được ép khi sinh |
| Trạng thái | Theo xác suất cộng theo họ nhãn (ngưỡng 0,5): đúng họ detector thì `confirmed`, nhãn khác thì `corrected`, "nền" hoặc "hình người trong ảnh/gương" thì `rejected`, còn lại `uncertain` |
| Tương tác | Cặp người × vật chạm nhau, chấm điểm danh sách động từ hợp với vật |
| Caption | Viết sau cùng từ các sự thật đã kiểm chứng, rồi soát vật và hành động không có bằng chứng |

```mermaid
flowchart TD
    A[Ảnh đầu vào] --> B[Detection, thêm top-5 nhãn OWLv2 mỗi box]
    B --> C[Chọn vùng: 16 vật, người tính riêng]
    C --> D[B1 Kiểm chứng từng vùng: tự gọi tên, rồi trắc nghiệm nhãn qua 4 thứ tự đáp án]
    D --> E[B2 Lọc trùng theo hình học]
    E --> F[B3 Mô tả từng vùng; người theo mẫu ép khi sinh]
    F --> G[B4 Tương tác: cặp người × vật, chấm động từ]
    G --> H[B5 Caption từ sự thật đã kiểm chứng]
    H --> I[B6 Soát caption: hỏi có/không, viết lại, bỏ câu]
    I --> J[objects, candidates, groups, relations, caption]
```

Lý do thiết kế v3 nằm trong `docs/plans/research-output-quality.md`; phần triển khai và cách chỉnh ngưỡng nằm trong `docs/plans/p1-p5-staged.md`.

## Cài đặt

Chạy trên Linux với GPU CUDA hỗ trợ BF16.

```bash
bash scripts/install_region_tokens.sh cuda
```

Tải 3 checkpoint đúng revision vào `models/` (khoảng 11 GB; Qwen3.5-4B BF16 chiếm 9,1 GB nên cần GPU lớn hơn 8 GB, chạy lại để tiếp tục nếu bị ngắt). Script kiểm checksum trọng số detector và ghi receipt mà pipeline kiểm khi nạp:

```bash
.venv-region-tokens/bin/python scripts/download_models.py
```

| Thư mục | Checkpoint | Receipt |
|---|---|---|
| `grounding-dino-base` | `IDEA-Research/grounding-dino-base`, revision `12bdfa3120f3e7ec7b434d90674b3396eccf88eb` | `grounding_checkpoint.json` |
| `owlv2-base-patch16-ensemble` | `google/owlv2-base-patch16-ensemble`, revision `cfd3195ba4ea9592eec887ded089f4c08eff231d` | `vision_checkpoint.json` |
| `Huihui-Qwen3.5-4B-abliterated` | `huihui-ai/Huihui-Qwen3.5-4B-abliterated`, revision `5581467dfd52bf338c782006a6cdce05c42594be` | `correction-model-info.json` |

### Detector theo chữ: Grounding DINO hoặc LLMDet

Nhánh detector theo chữ mặc định là Grounding DINO base. Có thể thay bằng LLMDet:
- kiến trúc MM-Grounding-DINO, nạp bằng cùng processor với Grounding DINO;
- giấy phép Apache 2.0;
- số liệu tác giả công bố trên LVIS minival, zero-shot: tiny 44,7 AP, base 48,3 AP.

OWLv2 giữ nguyên, vì v3 lấy top-5 nhãn của OWLv2 cho mỗi box.

| Tên (`--detector`) | Thư mục | Checkpoint | Cỡ |
|---|---|---|---|
| `dino` (mặc định) | `grounding-dino-base` | như trên | 0,9 GB |
| `llmdet_tiny` | `llmdet-tiny` | `iSEE-Laboratory/llmdet_tiny`, revision `d05199165a19320a9236396e20fca0a5e065189c` | 0,7 GB |
| `llmdet_base` | `llmdet-base` | `iSEE-Laboratory/llmdet_base`, revision `3537869413e7dca01cfd86d6ab10553b72e4fe29` | 0,9 GB |

LLMDet không được tải mặc định:

```bash
.venv-region-tokens/bin/python scripts/download_models.py --only llmdet_tiny
```

Chọn detector khi chạy:
- CLI: `python -m app caption --detector llmdet_tiny`;
- `scripts/run_field.py` và `scripts/evaluate.py run`: thêm `--detector llmdet_tiny`;
- giao diện web: chọn trong mục Tinh chỉnh.

Profile ghi `detection.grounding`. Kết quả detection ghi `grounding`, và giao diện hiện tên detector trong số liệu kỹ thuật.

Khi chạy LLMDet, hai bước khác với Grounding DINO. Cả hai được rút ra từ lần chạy thử đầu tiên trên ảnh hiện trường.
- **Đặt tên box theo cụm nhãn** (`decode: "phrases"`).
  - Mỗi nhãn được chấm bằng trung bình xác suất các token của chính nó, và box lấy nhãn cao nhất. MM-Grounding-DINO cũng giải mã theo cách này.
  - Cách lấy mọi token vượt `text_threshold` của Grounding DINO cho ra nhãn dính chữ với LLMDet, kiểu "sewing machine electric lamp", "[SEP]" hay "scooter....".
- **Gộp box trùng giữa các prompt** (`grounding_merge_iou` 0,8).
  - Với prompt 12 nhãn, LLMDet gán cho mỗi vật nổi bật nhãn tốt nhất có trong prompt. Vì vậy cùng một cái cuốc trở lại ở mọi lượt, lần lượt là "hoe", "stun gun", "rolling pin", "ticket"…
  - Bước gộp giữ box điểm cao nhất. Tối đa 3 nhãn còn lại được đưa lên đầu `alternatives`, thành đáp án ứng viên cho bước kiểm chứng của v3.

Hai thiết lập này nằm trong preset của LLMDet (`app/vision_registry.py`) và chỉ áp khi chọn LLMDet. Override ngưỡng truyền vào vẫn được ưu tiên.

Ngưỡng 0.30 / 0.25 được chỉnh cho Grounding DINO. Điểm của LLMDet có thể nằm ở mức khác, nên hãy so trên cùng bộ ảnh (mục Đánh giá chất lượng) trước khi đổi mặc định.

Transformers khóa commit `fd3cf0140de03f7619ac95b5cfed05b711ff9e22`. Torch 2.6.0, Torchvision 0.21.0. Installer có chế độ `cpu` cho kiểm thử tiny model.

## Giao diện thử nghiệm

```bash
.venv-region-tokens/bin/python -m app.web --models-root models --output outputs/web --port 8090
```

Mở `http://127.0.0.1:8090/`; nếu chạy trên server qua SSH, forward cổng 8090. Model nạp ở lượt đầu và giữ trên GPU giữa các lượt, nên cần đủ VRAM cho DINO, OWLv2 và Qwen cùng lúc.

- **Chạy:** kéo thả, chọn hoặc dán (Ctrl+V) một hay nhiều ảnh, chọn profile, rồi bấm chạy (Ctrl+Enter). Mục Tinh chỉnh đổi ngưỡng, số vùng, seed và detector cho riêng lượt đó.
- **Hàng đợi:** các lượt chạy lần lượt trên một GPU. Thanh tiến độ hiển thị từng bước kèm thời gian.
- **Xem kết quả:** box tô màu theo nhóm. Nét liền là xác nhận hoặc đã sửa, nét đứt là chưa chắc, nét chấm là loại, trùng hoặc không đưa vào. Rê chuột lên box hay dòng trong danh sách để làm nổi vật tương ứng; bấm để xem vùng trên ảnh, crop Qwen thực sự nhận, nhãn detector, score và nguồn. Có thể lọc theo nhóm và trạng thái.
- **So sánh:** ảnh chạy cả hai profile có tab chuyển nhanh và thẻ so sánh caption cùng số vật giữ hoặc cần xem.
- **Số liệu kỹ thuật:** thời gian từng bước, token vào/ra, token/giây, VRAM đỉnh, JSON thô và các chỗ JSON phải sửa. Với v3 có nhật ký mọi lượt gọi Qwen (`calls.jsonl`), xác suất từng đáp án khi bấm vào vật, và các bước soát caption.

Mỗi lượt là một archive `run_image` bình thường trong `outputs/web/<job>/run/` kèm `job.json`, nên lịch sử còn sau khi khởi động lại server. API có tại `/api/docs`.

## Xử lý ảnh

```bash
.venv-region-tokens/bin/python -m app caption \
  --image /path/to/image.jpg --models-root models --output outputs [--detector llmdet_tiny]
```

Mỗi lệnh tạo thư mục UUID mới trong `outputs/`. Để chỉ tạo detection archive, thay `caption` bằng `detect`. Có thể dùng lại detection của cùng ảnh bằng `--detection outputs/<UUID>/detection/response.json`.

Bbox dùng hệ pixel của ảnh chuẩn hóa EXIF.

Checksum detector chỉ băm lại khi kích thước hoặc thời gian sửa file đổi (`~/.cache/qwen-region-caption/`).

Mỗi câu hỏi gồm ảnh toàn cảnh khoảng 256 token có khung đỏ quanh vùng, cộng crop của vùng (nới 15%, 64–256 token) cũng có khung đỏ. Trước tiên model tự gọi tên vùng (tối đa 6 từ, `open_naming`), tên này được ánh xạ vào danh mục qua `app/naming.py`. Sau đó kiểm chứng hỏi "vật trong khung đỏ là gì" với tối đa 8 đáp án:
- nhãn detector;
- nhãn mà tên tự gọi ánh xạ tới; nếu danh mục không có, chính lời của model thay cho đáp án "vật khác";
- các nhãn detector khác cho box (nhãn của box cùng vật đã gộp, nhãn OWLv2 điểm ≥ 0,05);
- tối đa 2 nhãn cùng họ;
- "nền", "vật khác", và với người thêm "người không có thật: hình vẽ, poster, màn hình, gương, tượng".

Xác suất là xác suất của chữ cái đáp án (một forward, không sinh chữ), lấy trung bình qua 4 thứ tự: một thứ tự trộn có seed, một bản xoay nửa vòng, và đảo ngược của cả hai, nên mỗi đáp án đứng ở 4 vị trí khác nhau. Họ nhãn thắng phải thắng ở ít nhất 75% số thứ tự (`agree`); nếu không, hoặc tên tự gọi thuộc họ khác hay không có trong danh mục mà xác suất dưới 0,8, vùng là `uncertain`. "Người không có thật" chỉ loại người khi xác suất ≥ 0,8; thấp hơn thì quyết định lại khi bỏ đáp án đó. Kết quả, tên tự gọi, độ đồng thuận và mọi xác suất lưu ở `verification` của từng vật.

Sau đó:
- vật đã chấp nhận mà trùng box với vật cùng họ thành `duplicate`;
- mỗi vật được tả bằng một lượt sinh ngắn. Khi chắc (xác suất ≥ 0,7 và mọi thứ tự đồng ý) câu bắt đầu bằng tên đã kiểm chứng; nếu không, tên chỉ là gợi ý, và lời tả gọi vật thuộc họ khác thì vật thành `uncertain`;
- người được tả theo mẫu Người / Tóc / Áo / Quần hoặc váy / Mũ / Phụ kiện / Tư thế (`attributes_vi`); box có cạnh dưới 40 px không được tả chi tiết;
- mỗi cặp người × vật chạm nhau được hỏi động từ, có đáp án "không tương tác". Đồ đeo (đồng hồ, kính, mũ, khẩu trang, khuyên tai) chỉ có "đeo" hoặc "đội". Đồ gắn cố định (đèn, điều hòa, tủ lạnh, camera) không được hỏi. Tương tác vào caption khi xác suất ≥ 0,6 và các thứ tự đồng ý;
- caption được viết từ các sự thật đó trên ảnh toàn cảnh khoảng 576 token. Vật trong 6 nhóm mà caption nhắc nhưng chưa kiểm chứng được hỏi có/không; xác suất "có" dưới 0,5 thì caption được viết lại một lần, rồi câu còn nhắc vật đó bị bỏ. Hành động cầm/dùng/vác/xách/đẩy/dắt/làm việc với một vật cũng được soát: phải có tương tác đã xác nhận với vật cùng họ, hoặc chính dòng sự thật nói vậy, nếu không thì hành động bị viết lại rồi bỏ như trên (không hỏi thêm).

Chữ đọc từ ảnh (trong ngoặc kép hoặc chữ in hoa) bị lọc khỏi mô tả và caption. `caption_check` lưu bản nháp và từng bước soát. Ngưỡng chỉnh được qua override `accept`, `agree`, `relation_accept`, `permutations`, `open_naming`, `max_people`.

Ở bước detection, v3 gộp các box của cùng một vật mà hai detector gắn nhãn khác họ (IoU ≥ 0,8, `object_merge_iou`), vd. "dùi cui điện" và "gậy bóng chày" trên cùng cái cuốc. Nhãn thua thành đáp án thay thế; box người không bao giờ bị gộp. Danh mục có thêm máy hàn, khẩu trang, giày thể thao, túi ni lông.

Trước khi nạp Qwen, các bbox chồng nhau cùng nhãn hoặc cùng nhóm gần nghĩa (`CONCEPT_FAMILIES` trong `app/grounding_catalog.py`, ví dụ knife/kitchen knife, car/taxi, paper/document) được gộp, giữ bbox điểm cao hơn; sau đó chỉ giữ số bbox theo giới hạn của profile. Detection archive vẫn giữ mọi nhãn gốc. Mọi ID bị bỏ có trong `candidates` với `status: "not_captioned"` và lý do (`too_small`, `duplicate_box`, `label_limit`, `region_limit`), tổng hợp tại `region_selection`. Đầu ra gồm `caption`, `objects`, `candidates`, `groups`, `relations`; nhãn detector là giả thuyết.

Bố cục kết quả (`app/results.py`, `result_layout: "objects-candidates-groups-v1"`):

- `objects`: chỉ các vùng Qwen đã xem và giữ lại. Gồm `confirmed` và `corrected` (`accepted: true`), cộng `uncertain` (`accepted: false`, cần người xem).
- `candidates`: mọi box còn lại (`rejected`, `duplicate`, `not_captioned`). Các box này không có `category`; nhóm của detector được giữ trong `detector_category`.
- `groups`: 6 nhóm, mỗi nhóm liệt kê ID các vật `accepted`. Muốn biết ảnh có những vật nào thuộc 6 nhóm thì đọc mục này.
- Nhãn ghép của DINO như "bicycle bicycle" được đổi về nhãn catalog; cụm gốc giữ trong `detector_phrase`.

Mọi lượt gọi Qwen (câu hỏi, đáp án, xác suất) được ghi vào `caption/<attempt>/calls.jsonl`, crop Qwen nhận ở `caption/<attempt>/crops/`. Lượt xử lý dừng khi detection lỗi; bằng chứng đã có vẫn được lưu. Ảnh đầu vào tối đa 50 MB và 50 MP (đặt `CAPTION_MAX_UPLOAD_BYTES`, `CAPTION_MAX_SOURCE_PIXELS` để giảm).

Mỗi lượt lưu ảnh nguồn, ảnh chuẩn hóa, detection response/ledger, nhật ký lượt gọi Qwen, crop và kết quả. Lượt thất bại được giữ để đối chiếu. Khi chủ động chạy lại, dùng lượt mới.

## Thử cách model đọc và viết tọa độ

```bash
.venv-region-tokens/bin/python scripts/probe_coordinates.py \
  --output probe-coords --thinking both \
  --image /path/to/photo.jpg --categories "person, bag"
```

Script tạo 6 ảnh tổng hợp (nhiều tỉ lệ khung, có ảnh lớn bị processor thu nhỏ), mỗi ảnh 4 hình chữ nhật màu với bbox chính xác, rồi đo hai chiều:

- **Model viết tọa độ:** dùng prompt grounding của cookbook Qwen3-VL, đổi số model trả về theo ba thang (0–1000 tương đối, pixel ảnh đã resize, pixel ảnh gốc) và so IoU với đáp án. Thang khớp nhất là thang checkpoint thật sự dùng.
- **Model đọc tọa độ:** viết bbox vào prompt theo 5 cách (JSON 0–1000, JSON pixel gốc, JSON pixel đã resize, phần trăm như `bbox_percent`, `<|box_start|>` 0–1000) và hỏi màu của hình trong vùng đó. Mức đoán mò là 0.25.

Ảnh thật (`--image`) chỉ đo chiều viết: kiểm khoảng giá trị và lưu một ảnh overlay cho mỗi thang để xem bằng mắt. Kết quả nằm ở `probe-coords/<non-thinking|thinking>/summary.json`, chi tiết và output thô ở `records.json`.

## Đánh giá chất lượng

`scripts/evaluate.py` so sánh các hệ caption trên ảnh có đáp án. Mặc định dùng 200 ảnh COCO val2017 lấy ngẫu nhiên có seed: COCO gán nhãn đầy đủ 80 lớp, nên một vật thuộc 80 lớp mà không có trong annotation được coi là không có trong ảnh.

```bash
# Tải annotation (một lần, ~250 MB) và 200 ảnh vào eval-data/coco-200
.venv-region-tokens/bin/python scripts/evaluate.py prepare-coco --output eval-data/coco-200

# Chạy trên GPU; chạy lại đúng lệnh để tiếp tục sau khi bị ngắt
.venv-region-tokens/bin/python scripts/evaluate.py run --dataset eval-data/coco-200 \
  --system baseline --output eval-runs/baseline
.venv-region-tokens/bin/python scripts/evaluate.py run --dataset eval-data/coco-200 \
  --system pipeline --profile v3 --output eval-runs/v3

# Chấm điểm và in bảng so sánh (CPU)
.venv-region-tokens/bin/python scripts/evaluate.py score --dataset eval-data/coco-200 \
  eval-runs/baseline eval-runs/v3

# So detector: Grounding DINO và LLMDet sau cùng profile, chỉ box, không nạp Qwen
.venv-region-tokens/bin/python scripts/evaluate.py run --dataset eval-data/coco-200 \
  --system detector --profile v3 --output eval-runs/det-dino
.venv-region-tokens/bin/python scripts/evaluate.py run --dataset eval-data/coco-200 \
  --system detector --profile v3 --detector llmdet_tiny --output eval-runs/det-llmdet-tiny
.venv-region-tokens/bin/python scripts/evaluate.py score --dataset eval-data/coco-200 \
  eval-runs/det-dino eval-runs/det-llmdet-tiny
```

Ba hệ:

- `baseline`: Qwen viết caption thẳng từ ảnh, không qua detector. Đây là mốc pipeline phải vượt.
- `pipeline`: `run_image` đầy đủ, theo `--profile` (mặc định v3).
- `detector`: chỉ chạy detection theo `--profile`, dùng để chỉnh ngưỡng và so detector (`--detector`).

Trong một lượt đánh giá, model chỉ nạp một lần và giữ trên GPU, nên cần đủ VRAM cho DINO, OWLv2 và Qwen cùng lúc. Ảnh lỗi được ghi lại kèm mã lỗi và traceback, không làm dừng cả lượt.

Chỉ số:

- **Caption**: CHAIR_i là tỉ lệ vật được nhắc nhưng không có trong ảnh; CHAIR_s là tỉ lệ caption có ít nhất một vật như vậy. Độ phủ là tỉ lệ lớp có trong ảnh được caption nhắc tới; độ phủ nổi bật chỉ tính lớp có vật chiếm ≥ 1% diện tích ảnh. Vật được nhận ra bằng từ điển tiếng Việt cho 80 lớp COCO (`evaluation/lexicon.py`). Từ đa nghĩa như "ly" tính cho mọi lớp nó có thể chỉ, còn cụm như "bàn tay" hay "mặc dù" bị bỏ qua.
- **Detection**: recall khớp theo lớp với IoU ≥ 0.5, tách theo cỡ small/medium/large của COCO. Precision chỉ tính các box có nhãn ứng với một lớp COCO. Chỉ số cần theo dõi là recall trong từ vựng, tức các lớp COCO thuộc 6 nhóm. Vật ngoài 6 nhóm (động vật, đồ ăn…) được báo riêng và không phải mục tiêu nhận dạng.
- **Kiểm chứng**: trong các box đúng, Qwen giữ lại (confirmed/corrected) bao nhiêu; trong các box sai hoặc trùng, Qwen loại bao nhiêu.

Kết quả từng ảnh nằm ở `eval-runs/<hệ>/scores.json`. Thư mục `eval-data/` và `eval-runs/` không đưa vào git.

Trong bộ 200 ảnh có 28,3% vật được gán nhãn nằm ngoài 6 nhóm, nhiều nhất là bench, skis, banana, bird, zebra và elephant. 56 ảnh không có vật nào thuộc 6 nhóm. Những ảnh này đo hai việc: detector không báo nhầm vật ngoài nhóm thành vật trong nhóm, và caption vẫn tả được bối cảnh khi không có vật nào được xác nhận.

Giới hạn: chỉ đo vật thuộc 80 lớp COCO, chưa chấm độ đúng của thuộc tính, quan hệ hay văn phong.

### Đáp án cho ảnh hiện trường

COCO không có 6 nhóm, mô tả tiếng Việt hay thuộc tính người, nên ảnh hiện trường dùng bộ đáp án riêng. Định dạng đáp án mô tả trong `evaluation/field.py`; gồm box và nhãn catalog của từng vật, thuộc tính bắt buộc của mô tả, tương tác, các vật có trong ảnh nhưng không đóng box, và các cụm caption không được viết.

```bash
# 1. Lập nháp từ một lần chạy: mọi vật là lời của model, reviewed = false
.venv-region-tokens/bin/python scripts/score_field.py draft \
  --results eval-runs/field-iter3-final --key eval-data/field-20/answer-key.json
# 2. Vẽ đáp án lên ảnh để duyệt; sửa JSON rồi đặt "reviewed": true
.venv-region-tokens/bin/python scripts/score_field.py draw \
  --key eval-data/field-20/answer-key.json --images eval-data/field-20/images \
  --out eval-runs/answer-key-overlays
# Chạy một profile trên cả thư mục ảnh, mỗi ảnh một tiến trình (tiếp tục được khi bị ngắt)
.venv-region-tokens/bin/python scripts/run_field.py --images eval-data/field-20/images \
  --profile v3 --output eval-runs/field-v3
# 3. Chấm một lần chạy (chỉ chấm ảnh đã duyệt)
.venv-region-tokens/bin/python scripts/score_field.py score \
  --key eval-data/field-20/answer-key.json --results eval-runs/field-iter3-final \
  --out eval-runs/field-iter3-final/score.json
```

Chỉ số:

- **precision:** tỉ lệ vật `accepted` trùng box (IoU ≥ 0.5) với vật cùng họ nhãn trong đáp án; `precision_exact_label` đòi đúng nhãn, ví dụ quần short mà ghi "chân váy" thì không tính. Có tách theo từng nhóm.
- **recall:** tỉ lệ vật trong đáp án được giữ đúng, tính riêng cho người. `missed_by_stage` cho biết vật bị mất ở đâu: detector không có box (`no_box`), hay có box nhưng bị `not_captioned`, `rejected`, `duplicate` hoặc `uncertain`.
- **Mô tả:** cụm danh từ đầu có khớp vật không (bắt lỗi lệch vùng), thuộc tính bắt buộc có xuất hiện không, và có cụm sai nào không.
- **Tương tác:** precision và recall.
- **Caption:** vật được nhắc mà không có trong đáp án (so đúng nhãn, không theo họ), các cụm sai, và chữ đọc từ ảnh.

Kết quả lưu ở dạng cũ (mọi box trong `objects`) cũng chấm được. Từ điển tiếng Việt là đối chiếu theo cụm từ nên có thể bỏ sót cách diễn đạt lạ. Ảnh COCO thuộc giấy phép Flickr của từng ảnh, chỉ dùng để đánh giá.

## Kiểm thử

```bash
.venv-region-tokens/bin/python -m pip install pytest
.venv-region-tokens/bin/python -m pytest -q
```

Assets processor/tokenizer trong `assets/region-token-processor/` lấy từ checkpoint Qwen3.5-2B trước đây và chỉ phục vụ kiểm thử với tiny model ngẫu nhiên. Checkpoint 4B dùng định dạng tokenizer/processor của Transformers mới hơn; khi G0 xác nhận runtime đang ghim nạp được 4B thì thay assets theo bản 4B. Nghiệm thu GPU với weights thật, chất lượng nhận dạng và latency/VRAM cần chạy trên server.

Kiểm chứng ngày 08/12/2026: 132 kiểm thử qua, lint qua. Bộ kiểm thử bao gồm:
- pipeline ảnh với model thay thế, hậu xử lý OWLv2 thật, chọn vùng, cảnh đông người, ảnh lớn và ảnh 16-bit;
- detection: prompt chia nhỏ, NMS, fusion, gộp box cùng vật khác họ;
- profile v3: tự gọi tên trước trắc nghiệm, danh sách đáp án, quyết định theo xác suất và độ đồng thuận giữa các thứ tự, ngưỡng người không có thật, tên chỉ làm gợi ý khi chưa chắc, triệt thiên vị vị trí, lọc trùng, mẫu mô tả người, cặp tương tác, soát caption và hành động, toàn luồng với model kịch bản, chấm chữ cái, ép mẫu khi sinh và token dừng trên tiny model với tokenizer thật;
- chọn detector: registry và receipt LLMDet, override `detector` và preset, nạp lại detector khi đổi, nạp và hậu xử lý một MM-Grounding-DINO tí hon qua đúng backend của Grounding DINO, giải mã theo cụm nhãn, gộp box trùng giữa các prompt;
- API web, script thử tọa độ, bộ đánh giá và bộ chấm ảnh hiện trường.

Chất lượng của v3 và của LLMDet trên ảnh thật chưa được đo.
