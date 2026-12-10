# Mô tả ảnh hiện trường bằng JSON có cấu trúc và caption tiếng Việt

Luồng v4: ảnh → cổng ảnh (Qwen trả JSON các trường bối cảnh) → DINO/OWLv2 cộng Qwen grounding tìm vật trong 9 nhóm → mỗi vật một JSON có ràng buộc (lớp rồi thuộc tính) → caption tiếng Việt viết từ JSON và được code soát lại theo JSON. Sản phẩm chính là JSON; caption là phần diễn đạt của JSON đó.

Trạng thái: profile **v4** (`app/profiles.py`, `app/v4.py`) là luồng duy nhất. Scope nằm trong `docs/plans/scope-v4.md`, kế hoạch và số đo trong `docs/plans/v4-plan.md`. v1, v2, v3 đã bị xoá; mốc v3 chạy từ commit `de8b483` trong một `git worktree`.

Schema (`app/schema.py`, nguồn duy nhất cho lớp, trường và nhãn tiếng Việt):

| Nhóm | Lớp |
|---|---|
| người | person |
| phương tiện | motorbike, bicycle, car, pickup, bus, truck, cart, boat, other_vehicle |
| thiết bị | phone, laptop, tablet, camera |
| đồ cá nhân | backpack, handbag, crossbody_bag, suitcase, plastic_bag, carton_box, sack |
| vật giống vũ khí | blade_like, stick_like, gun_like (luôn `needs_review`) |
| giấy tờ | card, sheet, booklet, envelope |
| dấu vết | fire, smoke, burn_mark, broken_glass, damaged_door, damaged_vehicle, overturned_vehicle, object_on_road, stain |
| vùng chữ | license_plate, sign (cả biển số nhà), clothing_text, document_text (cả nhãn hàng), screen_text |
| cửa, cổng | door, gate, shutter (không nhận diện cửa sổ) |

Trường bối cảnh: `image_type` (cctv, close_up), `indoor_outdoor`, `place`, `lighting`, `infrared`, `backlit`, `weather`, `image_quality`, và `scene_disturbed` (chỉ hỏi khi ảnh chụp gần và ở trong nhà).

| Bước | Cách làm |
|---|---|
| Cổng ảnh | Một JSON có ràng buộc trên ảnh toàn cảnh (`app/scene_gate.py`). Trường sau phụ thuộc trường trước |
| Detection | Grounding DINO (hoặc LLMDet) tối đa 12 nhãn mỗi prompt, cộng OWLv2 một forward cho mọi nhãn và top-5 nhãn OWLv2 mỗi box. Ngưỡng 0.30 / 0.25 / 0.16. Ảnh CCTV không hỏi các dấu vết chỉ thấy khi chụp gần |
| Qwen grounding | Chỉ cho vùng chữ và dấu vết (detector tìm kém, box của Qwen thô). Box Qwen trùng box detector cùng lớp thì gộp (`source: "both"`), còn lại đứng riêng (`app/qwen_grounding.py`) |
| Chọn vùng | 16 vật, người tính riêng tối đa 20, vùng chữ 8, dấu vết 6; bỏ box nhỏ hơn 20 px (chữ 6 px) hoặc 0,05% ảnh; mỗi nhãn tối đa 3 box (trừ người) |
| Hình học | `region` 3×3, `area_ratio`, `parent_id` (vật gắn vào người hoặc xe chứa nó nhiều nhất), số người trên xe hai bánh, `attributes_enabled` theo cạnh ngắn, `too_small` cho vùng chữ (`app/geometry.py`) |
| Kiểm chứng + thuộc tính | Mỗi vật một JSON có ràng buộc trên toàn cảnh có khung đỏ cộng crop: trường đầu là `class` trong các lớp ứng viên cộng `background`, `other` (người thêm `not_real_person`), sau đó là thuộc tính của lớp đã chọn (`app/object_check.py`). Xác suất lớp ≥ 0,5 thì `confirmed`, thấp hơn hoặc `other` thì `uncertain`, `background`/`not_real_person` thì `rejected` |
| Hợp lệ | `schema.validate` đưa mọi giá trị về enum hoặc `unknown`, bỏ màu khi ảnh hồng ngoại; vật cùng lớp trùng box thành `duplicate` |
| Caption | Viết từ JSON (chỉ vật `confirmed`), rồi code soát: vật không có trong JSON, tên vũ khí, màu sai hoặc màu trên ảnh hồng ngoại, số lượng vượt JSON. Có lỗi thì viết lại một lần, rồi bỏ mệnh đề, cuối cùng là câu dựng từ số đếm (`app/caption_v4.py`) |

```mermaid
flowchart TD
    A[Ảnh đầu vào] --> B[Cổng ảnh: JSON bối cảnh]
    B --> C[Detection theo image_type]
    C --> D[Qwen grounding: vùng chữ, dấu vết]
    D --> E[Gộp box, chọn vùng, hình học]
    E --> F[Mỗi vật một JSON: lớp, rồi thuộc tính]
    F --> G[schema.validate, lọc trùng]
    G --> H[Caption từ JSON]
    H --> I[Soát caption bằng code: viết lại, bỏ mệnh đề, câu dự phòng]
    I --> J[scene, objects, text_regions, traces, candidates, caption]
```

Mọi câu hỏi cho Qwen đều là greedy, không thinking, chặn token chữ Hán/Nhật/Hàn. JSON được ép khi sinh (`EnumTemplate` trong `app/constrained.py`): template tự viết khoá, model chỉ chọn giá trị trong cây token của enum. Token bị ép được đưa vào model theo cả cụm trong một forward (jump-forward), nên một JSON chỉ tốn khoảng số forward bằng số trường.

## Cài đặt

Chạy trên Linux với GPU CUDA. Qwen chạy BF16 trên GPU có compute capability ≥ 8 (Ampere trở lên) và FP16 trên GPU cũ hơn như V100; đặt `QWEN_DTYPE=float16|bfloat16|float32` để chọn tay. Kernel Gated DeltaNet từ Hub mặc định tắt (`USE_HUB_KERNELS=NO`), vì cần trình biên dịch C; khi đó Transformers dùng bản PyTorch, chậm hơn nhưng không cần build.

```bash
bash scripts/install_region_tokens.sh cuda
```

Tải 3 checkpoint đúng revision vào `models/` (khoảng 11 GB; Qwen3.5-4B BF16/FP16 chiếm 9,1 GB nên cần GPU lớn hơn 8 GB, chạy lại để tiếp tục nếu bị ngắt). Script kiểm checksum trọng số detector và ghi receipt mà pipeline kiểm khi nạp:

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

OWLv2 giữ nguyên, vì v4 lấy top-5 nhãn của OWLv2 cho mỗi box làm lớp ứng viên.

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
  - Bước gộp giữ box điểm cao nhất. Tối đa 3 nhãn còn lại được đưa lên đầu `alternatives`, thành lớp ứng viên cho bước kiểm chứng.

Hai thiết lập này nằm trong preset của LLMDet (`app/vision_registry.py`) và chỉ áp khi chọn LLMDet. Override ngưỡng truyền vào vẫn được ưu tiên.

Ngưỡng 0.30 / 0.25 được chỉnh cho Grounding DINO. Điểm của LLMDet có thể nằm ở mức khác, nên hãy so trên cùng bộ ảnh (mục Đánh giá chất lượng) trước khi đổi mặc định.

Transformers khóa commit `fd3cf0140de03f7619ac95b5cfed05b711ff9e22`. Torch 2.6.0, Torchvision 0.21.0. Installer có chế độ `cpu` cho kiểm thử tiny model.

## Giao diện thử nghiệm

```bash
.venv-region-tokens/bin/python -m app.web --models-root models --output outputs/web --port 8091
```

Mở `http://127.0.0.1:8091/`. Nếu chạy trên server qua SSH, forward cổng trước: `ssh -L 8091:127.0.0.1:8091 <server>`.

- **Chạy:** kéo thả, chọn hoặc dán (Ctrl+V) một hay nhiều ảnh, rồi bấm chạy (Ctrl+Enter). Các ảnh chạy lần lượt trên một GPU. Thanh tiến độ hiện bước đang chạy và thời gian đã chạy.
- **Ảnh:**
  - Ba chế độ xem: *Kết quả + bbox*, *Ảnh đầu vào* và *Song song*.
  - Box tô màu theo nhóm. Nét liền là xác nhận, nét đứt là chưa chắc, nét chấm là bị loại hoặc trùng.
  - Có thể bật/tắt nhãn, box chưa chắc và box bị loại, và lọc box theo nhóm.
  - Rê chuột lên box hay dòng trong danh sách để làm nổi vật tương ứng. Bấm vào để xem bbox, nhãn và điểm detector, nguồn, xác suất lớp, lý do loại.
- **Kết quả:**
  - Tab *Tổng quan* có caption (kèm nút sao chép), bối cảnh ảnh, và danh sách đối tượng, vùng chữ, dấu vết kèm thuộc tính.
  - Tab *JSON* có hai chế độ: *Kết quả* (scene, các danh sách, caption) và *Toàn bộ* (cả response). Có nút sao chép; nút *Tải JSON* ở đầu trang tải file về.
- **Lịch sử:**
  - Mọi ảnh đã chạy nằm ở cột trái, có ảnh nhỏ, caption, số vật và thời gian chạy.
  - Có thể tìm theo tên ảnh hoặc caption, và lọc theo trạng thái.
  - Đường dẫn `#/job/<id>` mở lại đúng ảnh, kể cả sau khi tải lại trang.
  - Nút *Xoá* xoá lượt chạy cùng thư mục lưu trữ của nó.
- **GPU dùng chung:**
  - Model nạp ở lượt đầu và giữ trên GPU giữa các lượt.
  - Sau `--idle-unload` giây (mặc định 600) không có ảnh nào, server giải phóng model; đặt 0 để giữ model luôn.
  - Khi một lượt bị lỗi hết bộ nhớ GPU, model cũng được giải phóng và lượt đó báo rõ lý do. Hãy chạy lại khi GPU rảnh.
  - Không nên chạy demo cùng lúc với `scripts/run_field.py` trên một GPU 32 GB đang có tiến trình khác.

Mỗi lượt là một archive `run_image` bình thường trong `outputs/web/<job>/run/` kèm `job.json`, nên lịch sử còn sau khi khởi động lại server. API có tại `/api/docs`. Ảnh xem trước nằm ở `/api/jobs/<id>/image?size=thumb|large`.

## Xử lý ảnh

```bash
.venv-region-tokens/bin/python -m app caption \
  --image /path/to/image.jpg --models-root models --output outputs [--detector llmdet_tiny]
```

Mỗi lệnh tạo thư mục UUID mới trong `outputs/`. Để chỉ tạo detection archive, thay `caption` bằng `detect`. Có thể dùng lại detection của cùng ảnh bằng `--detection outputs/<UUID>/detection/response.json`.

Bbox dùng hệ pixel của ảnh chuẩn hóa EXIF.

Checksum detector chỉ băm lại khi kích thước hoặc thời gian sửa file đổi (`~/.cache/qwen-region-caption/`).

Mỗi câu hỏi về một vật gồm ảnh toàn cảnh khoảng 256 token có khung đỏ quanh vùng, cộng crop của vùng (nới 15%, 64–256 token) cũng có khung đỏ. Cổng ảnh và caption dùng ảnh toàn cảnh khoảng 576 token, Qwen grounding khoảng 1024 token.

Kết quả (`result_layout: "v4"`):

- `scene`: các trường của cổng ảnh; `gate` giữ xác suất từng trường.
- `objects`, `text_regions`, `traces`: vật `confirmed` và `uncertain`, mỗi vật có `id`, `class`, `group`, `label_vi`, `bbox`, `region`, `area_ratio`, `parent_id`, `attributes_enabled`, `status`, `needs_review`, `source`, `attributes`, `attributes_vi` và `verification` (lớp ứng viên, xác suất, crop). Vùng chữ có `legibility`, `needs_ocr` và đường dẫn crop; chữ không được đọc.
- `candidates`: mọi box còn lại, với `status` `rejected`, `duplicate` hoặc `not_checked` và lý do (`too_small`, `duplicate_box`, `label_limit`, `region_limit`, `outside_catalog`, `background`…).
- `caption` và `caption_check` (sự thật đưa vào, bản nháp, các lỗi tìm thấy, có viết lại, bỏ mệnh đề hay dùng câu dự phòng không).
- `timing` từng bước, `usage` số lượt gọi Qwen theo loại, `grounding`, `detection_summary`, `runtime.dtype`.

Override chỉnh được: `threshold`, `text_threshold`, `owl_threshold`, `max_regions`, `max_people`, `seed`, `class_min_p`, `detector`.

Mọi lượt gọi Qwen (câu hỏi, đáp án, xác suất từng trường) được ghi vào `caption/<attempt>/calls.jsonl`, crop Qwen nhận ở `caption/<attempt>/crops/`. Qwen nạp trước detector vì cổng ảnh quyết định detector hỏi gì. Lượt xử lý dừng khi detection lỗi; bằng chứng đã có vẫn được lưu. Ảnh đầu vào tối đa 50 MB và 50 MP (đặt `CAPTION_MAX_UPLOAD_BYTES`, `CAPTION_MAX_SOURCE_PIXELS` để giảm).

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
  --system pipeline --profile v4 --output eval-runs/v4

# Chấm điểm và in bảng so sánh (CPU)
.venv-region-tokens/bin/python scripts/evaluate.py score --dataset eval-data/coco-200 \
  eval-runs/baseline eval-runs/v4

# So detector: Grounding DINO và LLMDet sau cùng profile, chỉ box, không nạp Qwen
.venv-region-tokens/bin/python scripts/evaluate.py run --dataset eval-data/coco-200 \
  --system detector --profile v4 --output eval-runs/det-dino
.venv-region-tokens/bin/python scripts/evaluate.py run --dataset eval-data/coco-200 \
  --system detector --profile v4 --detector llmdet_tiny --output eval-runs/det-llmdet-tiny
.venv-region-tokens/bin/python scripts/evaluate.py score --dataset eval-data/coco-200 \
  eval-runs/det-dino eval-runs/det-llmdet-tiny
```

Ba hệ:

- `baseline`: Qwen viết caption thẳng từ ảnh, không qua detector. Đây là mốc pipeline phải vượt.
- `pipeline`: `run_image` đầy đủ, theo `--profile` (mặc định v4).
- `detector`: chỉ chạy detection theo `--profile`, dùng để chỉnh ngưỡng và so detector (`--detector`).

Trong một lượt đánh giá, model chỉ nạp một lần và giữ trên GPU, nên cần đủ VRAM cho DINO, OWLv2 và Qwen cùng lúc. Ảnh lỗi được ghi lại kèm mã lỗi và traceback, không làm dừng cả lượt.

Chỉ số:

- **Caption**: CHAIR_i là tỉ lệ vật được nhắc nhưng không có trong ảnh; CHAIR_s là tỉ lệ caption có ít nhất một vật như vậy. Độ phủ là tỉ lệ lớp có trong ảnh được caption nhắc tới; độ phủ nổi bật chỉ tính lớp có vật chiếm ≥ 1% diện tích ảnh. Vật được nhận ra bằng từ điển tiếng Việt cho 80 lớp COCO (`evaluation/lexicon.py`). Từ đa nghĩa như "ly" tính cho mọi lớp nó có thể chỉ, còn cụm như "bàn tay" hay "mặc dù" bị bỏ qua.
- **Detection**: recall khớp theo lớp với IoU ≥ 0.5, tách theo cỡ small/medium/large của COCO. Precision chỉ tính các box có nhãn ứng với một lớp COCO. Chỉ số cần theo dõi là recall trong từ vựng, tức các lớp COCO có trong danh mục. Vật ngoài danh mục (động vật, đồ ăn…) được báo riêng và không phải mục tiêu nhận dạng.
- **Kiểm chứng**: trong các box đúng, Qwen giữ lại (confirmed) bao nhiêu; trong các box sai hoặc trùng, Qwen loại bao nhiêu.

Kết quả từng ảnh nằm ở `eval-runs/<hệ>/scores.json`. Thư mục `eval-data/` và `eval-runs/` không đưa vào git.

Nhiều vật COCO (bench, skis, banana, bird, zebra, elephant…) nằm ngoài danh mục. Những ảnh như vậy đo hai việc: detector không báo nhầm vật ngoài danh mục thành vật trong danh mục, và caption vẫn tả được bối cảnh khi không có vật nào được xác nhận.

Giới hạn: chỉ đo vật thuộc 80 lớp COCO, chưa chấm độ đúng của thuộc tính, quan hệ hay văn phong.

### Đáp án cho ảnh hiện trường

COCO không có các lớp, trường bối cảnh và thuộc tính của v4, nên ảnh hiện trường dùng bộ đáp án riêng theo schema v4 (`"version": 2`, định dạng mô tả trong `evaluation/field_v4.py`): bối cảnh, `objects`, `text_regions`, `traces` với box, lớp và thuộc tính, cùng các cụm caption không được viết. Ảnh field đặt trong `eval-data/field-20/images/`.

```bash
# Chạy v4 trên cả thư mục ảnh, mỗi ảnh một tiến trình (tiếp tục được khi bị ngắt)
.venv-region-tokens/bin/python scripts/run_field.py --images eval-data/field-20/images \
  --profile v4 --output eval-runs/field-v4
# 1. Lập nháp từ lần chạy: mọi vật là lời của model, reviewed = false
.venv-region-tokens/bin/python scripts/score_field.py draft \
  --results eval-runs/field-v4 --key eval-data/field-20/answer-key.json
# 2. Vẽ đáp án lên ảnh để duyệt; sửa JSON rồi đặt "reviewed": true
.venv-region-tokens/bin/python scripts/score_field.py draw \
  --key eval-data/field-20/answer-key.json --images eval-data/field-20/images \
  --out eval-runs/answer-key-overlays
# 3. Chấm một lần chạy (chỉ chấm ảnh đã duyệt)
.venv-region-tokens/bin/python scripts/score_field.py score \
  --key eval-data/field-20/answer-key.json --results eval-runs/field-v4 \
  --out eval-runs/field-v4/score.json
```

Chỉ số:

- **Danh sách vật** (`objects`, `text_regions`, `traces` chấm riêng): mỗi dự đoán khớp box (IoU ≥ 0.5) là `correct`, `wrong_class` (cùng nhóm, sai lớp), `wrong_group`, `duplicate`, `spurious`, hoặc `ignored` (trùng vật `crowd`). Có precision, recall và bảng theo từng lớp.
- **Thuộc tính và bối cảnh:** mỗi trường có `coverage` (tỉ lệ model trả lời khác `unknown`) và `accuracy` (trong các câu đã trả lời). Trường đáp án bỏ trống thì không chấm.
- **Caption:** số cụm sai (`caption_false_vi`) xuất hiện trong caption.

Kết quả v3 cũ vẫn chấm được phần phát hiện vật: nhãn v3 được ánh xạ sang lớp v4, không chấm thuộc tính. Ảnh COCO thuộc giấy phép Flickr của từng ảnh, chỉ dùng để đánh giá.

## Kiểm thử

```bash
.venv-region-tokens/bin/python -m pip install pytest
.venv-region-tokens/bin/python -m pytest -q
```

Assets processor/tokenizer trong `assets/region-token-processor/` lấy từ checkpoint Qwen3.5-4B đang ghim và chỉ phục vụ kiểm thử với tiny model ngẫu nhiên. Nghiệm thu GPU với weights thật, chất lượng nhận dạng và latency/VRAM cần chạy trên server.

Kiểm chứng ngày 08/12/2026: 164 kiểm thử qua, lint qua. Bộ kiểm thử bao gồm:
- schema: lớp, trường, nhãn tiếng Việt, `validate` (enum, hồng ngoại, quần áo lồng nhau, `needs_review`);
- hình học: gộp box Qwen với detector, `region`, `parent_id`, người trên xe, chọn vùng có hạn mức riêng, parse output grounding;
- `EnumTemplate` và jump-forward trên tiny model với tokenizer thật (khớp greedy của Transformers), cổng ảnh;
- kiểm chứng từng vật, soát caption theo JSON, toàn luồng v4 với model kịch bản, dùng lại detection đã lưu, API web;
- pipeline ảnh với model thay thế, hậu xử lý OWLv2 thật, cảnh đông người, ảnh lớn và ảnh 16-bit;
- detection: prompt chia nhỏ, NMS, fusion, gộp box cùng vật khác họ; chọn detector LLMDet;
- script thử tọa độ, bộ đánh giá COCO và bộ chấm ảnh hiện trường v4.

Chất lượng của v4 trên ảnh hiện trường chưa được đo: cần đáp án đã duyệt cho field-20.

