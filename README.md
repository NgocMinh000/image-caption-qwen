# Caption ảnh tiếng Việt cho 6 nhóm đối tượng

Luồng: ảnh → DINO/OWLv2 tìm vật trong 6 nhóm (người, phương tiện, thiết bị điện tử, đồ vật cá nhân, công cụ/vật giống vũ khí, giấy tờ) → Qwen3.5 kiểm chứng từng vật → caption, danh sách đối tượng và tương tác bằng tiếng Việt. Mọi đối tượng trả về đều thuộc 6 nhóm này.

Hai profile (`app/profiles.py`) chạy cùng một luồng, khác nhau ở cách tìm và kiểm chứng vật:

| | **v2** (mặc định) | **v1** (gốc, để so sánh) |
|---|---|---|
| Prompt DINO | Tối đa 12 nhãn mỗi prompt | Một câu 30–80 nhãn mỗi nhóm |
| OWLv2 | Một forward cho mọi nhãn | Một forward mỗi nhóm |
| Ngưỡng DINO box / text / OWLv2 | 0.30 / 0.25 / 0.16 | 0.5 / 0.4 / 0.4 |
| Lọc trùng | NMS trong từng detector theo họ nhãn, rồi fusion lấy trung bình box | Fusion giữ box DINO |
| Qwen nhìn vùng | Crop từ ảnh gốc, nới 15% ngữ cảnh, encode lại 64–256 token mỗi vùng | Token cắt từ ảnh toàn cảnh |
| Vị trí vùng trong prompt | Vùng R1…Rn theo thứ tự ảnh, `bbox_2d` thang 0–1000, vị trí bằng chữ, gợi ý tiếng Việt | Không có |
| Sinh | Không thinking, sampling 0.7 / 0.8 / top-k 20, seed cố định, chặn token chữ Hán/Nhật/Hàn | Thinking, greedy |
| Trạng thái | Đối chiếu tên model ghi với catalog: nhãn khác thì `corrected` và đổi nhóm; vật ngoài 6 nhóm hoặc người trong gương/ảnh thì `rejected` | Theo model |
| Caption | Mô tả toàn cảnh; ảnh không có detection vẫn có caption | Chỉ khẳng định vật đã kiểm chứng; không có detection thì dừng |
| Số vùng tối đa | 12; bỏ box nhỏ hơn 20 px hoặc 0,05% ảnh; người ×2, quần áo ×0,5; mỗi nhãn tối đa 3 box (trừ người) | 31 |

```mermaid
flowchart TD
    A[Ảnh đầu vào] --> B[Chuẩn hóa EXIF, 16-bit, RGB]
    B --> C[DINO prompt ngắn + OWLv2 một lượt, 6 nhóm]
    C --> D[NMS từng detector, fusion, ID ổn định]
    D --> E[Lọc trùng và box lồng nhau, ưu tiên người, tối đa 12 vùng]
    E --> F[Toàn cảnh + crop R1..Rn, bbox_2d, gợi ý tiếng Việt]
    F --> G[Một generation Qwen3.5]
    G --> H[Kiểm tra JSON, đổi R về ID thật, đối chiếu tên với 6 nhóm]
    H --> I[Caption, objects, relations]
```

Quá trình cải tiến v2 trên ảnh hiện trường, gồm phân tích lỗi và kết quả từng vòng, được ghi trong `docs/plans/iteration-1.md` … `iteration-3.md`.

## Cài đặt

Chạy trên Linux với GPU CUDA hỗ trợ BF16.

```bash
bash scripts/install_region_tokens.sh cuda
```

Tải 3 checkpoint đúng revision vào `models/` (khoảng 6 GB, chạy lại để tiếp tục nếu bị ngắt). Script kiểm checksum trọng số detector và ghi receipt mà pipeline kiểm khi nạp:

```bash
.venv-region-tokens/bin/python scripts/download_models.py
```

| Thư mục | Checkpoint | Receipt |
|---|---|---|
| `grounding-dino-base` | `IDEA-Research/grounding-dino-base`, revision `12bdfa3120f3e7ec7b434d90674b3396eccf88eb` | `grounding_checkpoint.json` |
| `owlv2-base-patch16-ensemble` | `google/owlv2-base-patch16-ensemble`, revision `cfd3195ba4ea9592eec887ded089f4c08eff231d` | `vision_checkpoint.json` |
| `Huihui-Qwen3.5-2B-abliterated` | `huihui-ai/Huihui-Qwen3.5-2B-abliterated`, revision `b2e291a65f29a9b148981fa5299caea5d35bd4c8` | `correction-model-info.json` |

Transformers khóa commit `fd3cf0140de03f7619ac95b5cfed05b711ff9e22`. Torch 2.6.0, Torchvision 0.21.0. Installer có chế độ `cpu` cho kiểm thử tiny model.

## Giao diện thử nghiệm

```bash
.venv-region-tokens/bin/python -m app.web --models-root models --output outputs/web --port 8090
```

Mở `http://127.0.0.1:8090/`; nếu chạy trên server qua SSH, forward cổng 8090. Model nạp ở lượt đầu và giữ trên GPU giữa các lượt, nên cần đủ VRAM cho DINO, OWLv2 và Qwen cùng lúc.

- **Chạy:** kéo thả, chọn hoặc dán (Ctrl+V) một hay nhiều ảnh, chọn v2, v1 hoặc cả hai, rồi bấm chạy (Ctrl+Enter). Mục Tinh chỉnh đổi ngưỡng, số vùng, seed và thinking cho riêng lượt đó.
- **Hàng đợi:** các lượt chạy lần lượt trên một GPU. Thanh tiến độ hiển thị từng bước kèm thời gian.
- **Xem kết quả:** box tô màu theo nhóm. Nét liền là xác nhận hoặc đã sửa, nét đứt là chưa chắc, nét chấm là loại, trùng hoặc không đưa vào. Rê chuột lên box hay dòng trong danh sách để làm nổi vật tương ứng; bấm để xem vùng trên ảnh, crop Qwen thực sự nhận, nhãn detector, score và nguồn. Có thể lọc theo nhóm và trạng thái.
- **So sánh:** ảnh chạy cả hai profile có tab chuyển nhanh và thẻ so sánh caption cùng số vật giữ hoặc cần xem.
- **Số liệu kỹ thuật:** thời gian từng bước, token vào/ra, token/giây, VRAM đỉnh, JSON thô và các chỗ JSON phải sửa.

Mỗi lượt là một archive `run_image` bình thường trong `outputs/web/<job>/run/` kèm `job.json`, nên lịch sử còn sau khi khởi động lại server. API có tại `/api/docs`.

## Xử lý ảnh

```bash
.venv-region-tokens/bin/python -m app caption \
  --image /path/to/image.jpg --models-root models --output outputs [--profile v1]
```

Mỗi lệnh tạo thư mục UUID mới trong `outputs/`. Để chỉ tạo detection archive, thay `caption` bằng `detect`. Có thể dùng lại detection của cùng ảnh bằng `--detection outputs/<UUID>/detection/response.json`.

Bbox dùng hệ pixel của ảnh chuẩn hóa EXIF.

**v2:** ảnh toàn cảnh được resize trong khoảng 200.704–602.112 pixel. Mỗi vùng được crop từ ảnh chuẩn hóa, nới 15% kích thước box (tối thiểu 24 px), rồi resize về bội số của 32 trong khoảng 64–256 token, nên vật nhỏ được phóng to. Các crop Qwen nhận được lưu trong `caption/<attempt>/crops/`, bố cục ghi ở `multimodal.json`. Khi prompt cộng 3072 token output vượt context 16384, số token mỗi crop giảm dần trước, sau đó mới bỏ vùng điểm thấp. Checksum detector chỉ băm lại khi kích thước hoặc thời gian sửa file đổi (`~/.cache/qwen-region-caption/`).

**v1:** mỗi bbox chọn mọi ô merged grid giao vùng bằng floor/ceil, giữ thứ tự row-major. Toàn cảnh encode một lần, mỗi ID có một khối embeddings. Native MRoPE dùng grid cục bộ từng khối; tọa độ tuyệt đối và token indices lưu trong manifest.

Giới hạn số vùng theo profile cộng một khối toàn cảnh, context 16384; v1 dùng thinking 2048 và kết quả 3072 token. Trước khi nạp Qwen, các bbox chồng nhau (IoU ≥ 0.6) cùng nhãn hoặc cùng nhóm gần nghĩa (`CONCEPT_FAMILIES` trong `app/grounding_catalog.py`, ví dụ knife/kitchen knife, car/taxi, paper/document) được gộp, giữ bbox điểm cao hơn; sau đó chỉ giữ số bbox điểm cao nhất theo profile. Detection archive vẫn giữ mọi nhãn gốc. Nếu prompt vẫn vượt context, backend bỏ dần vùng điểm thấp nhất. Mọi ID bị bỏ vẫn có trong `objects` với `status: "not_captioned"` và lý do (`duplicate_box`, `region_limit`, `context_budget`), tổng hợp tại `region_selection`. Với v1, preflight parity chạy riêng trước generation, một lần cho mỗi bộ runtime và mã nguồn: kết quả đạt được cache tại `outputs/.parity-cache/`, các lượt sau ghi `"cached": true` vào `native-parity.json`. Dùng `--recheck-parity` để buộc chạy lại. Thinking bị đóng sớm khi phát hiện lặp; câu trả lời lặp thì dừng ngay. Đầu ra gồm `caption`, `objects`, `relations`; nhãn detector là giả thuyết.

JSON từ mô hình được đọc nới lỏng: bỏ code fence và chữ thừa, ID thiếu hoặc sai thành `uncertain`, relation sai bị bỏ hoặc hạ xuống `uncertain`. Mọi chỉnh sửa ghi trong `repairs`, bản gốc ở `raw-output.txt`. Lượt xử lý chỉ dừng khi lỗi detection, không có ứng viên (chỉ v1), không parse được JSON, không còn đối tượng hợp lệ hoặc thiếu caption; bằng chứng đã có vẫn được lưu. Ảnh đầu vào tối đa 50 MB và 50 MP (đặt `CAPTION_MAX_UPLOAD_BYTES`, `CAPTION_MAX_SOURCE_PIXELS` để giảm).

Mỗi lượt lưu ảnh nguồn, ảnh chuẩn hóa, detection response/ledger, parity audit, embeddings, token trace, prompt/grid mapping, raw output và kết quả. Lượt thất bại được giữ để đối chiếu. Khi chủ động chạy lại, dùng lượt mới.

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
  --system pipeline --profile v2 --output eval-runs/v2
.venv-region-tokens/bin/python scripts/evaluate.py run --dataset eval-data/coco-200 \
  --system pipeline --profile v1 --output eval-runs/v1

# Chấm điểm và in bảng so sánh (CPU)
.venv-region-tokens/bin/python scripts/evaluate.py score --dataset eval-data/coco-200 \
  eval-runs/baseline eval-runs/v1 eval-runs/v2
```

Ba hệ:

- `baseline`: Qwen viết caption thẳng từ ảnh, không qua detector. Đây là mốc pipeline phải vượt.
- `pipeline`: `run_image` đầy đủ, theo `--profile` (mặc định v2).
- `detector`: chỉ chạy detection theo `--profile`, dùng để chỉnh ngưỡng.

Trong một lượt đánh giá, model chỉ nạp một lần và giữ trên GPU, nên cần đủ VRAM cho DINO, OWLv2 và Qwen cùng lúc. Ảnh lỗi được ghi lại kèm mã lỗi và traceback, không làm dừng cả lượt.

Chỉ số:

- **Caption**: CHAIR_i là tỉ lệ vật được nhắc nhưng không có trong ảnh; CHAIR_s là tỉ lệ caption có ít nhất một vật như vậy. Độ phủ là tỉ lệ lớp có trong ảnh được caption nhắc tới; độ phủ nổi bật chỉ tính lớp có vật chiếm ≥ 1% diện tích ảnh. Vật được nhận ra bằng từ điển tiếng Việt cho 80 lớp COCO (`evaluation/lexicon.py`). Từ đa nghĩa như "ly" tính cho mọi lớp nó có thể chỉ, còn cụm như "bàn tay" hay "mặc dù" bị bỏ qua.
- **Detection**: recall khớp theo lớp với IoU ≥ 0.5, tách theo cỡ small/medium/large của COCO. Precision chỉ tính các box có nhãn ứng với một lớp COCO. Chỉ số cần theo dõi là recall trong từ vựng, tức các lớp COCO thuộc 6 nhóm. Vật ngoài 6 nhóm (động vật, đồ ăn…) được báo riêng và không phải mục tiêu nhận dạng.
- **Kiểm chứng**: trong các box đúng, Qwen giữ lại (confirmed/corrected) bao nhiêu; trong các box sai hoặc trùng, Qwen loại bao nhiêu.

Kết quả từng ảnh nằm ở `eval-runs/<hệ>/scores.json`. Thư mục `eval-data/` và `eval-runs/` không đưa vào git.

Trong bộ 200 ảnh có 28,3% vật được gán nhãn nằm ngoài 6 nhóm, nhiều nhất là bench, skis, banana, bird, zebra và elephant. 56 ảnh không có vật nào thuộc 6 nhóm. Những ảnh này đo hai việc: detector không báo nhầm vật ngoài nhóm thành vật trong nhóm, và v2 vẫn viết được caption toàn cảnh.

Giới hạn: chỉ đo vật thuộc 80 lớp COCO, chưa chấm độ đúng của thuộc tính, quan hệ hay văn phong. Từ điển tiếng Việt là đối chiếu theo cụm từ nên có thể bỏ sót cách diễn đạt lạ. Ảnh COCO thuộc giấy phép Flickr của từng ảnh, chỉ dùng để đánh giá.

## Kiểm thử

```bash
.venv-region-tokens/bin/python -m pip install pytest
.venv-region-tokens/bin/python -m pytest -q
```

Assets processor/tokenizer đúng revision nằm trong `assets/region-token-processor/`, phục vụ kiểm thử phần mềm. Các kiểm thử native dùng tiny model ngẫu nhiên và fixture output. Nghiệm thu GPU với weights Huihui thật, chất lượng nhận dạng và latency/VRAM vẫn cần thực hiện trên máy có checkpoint.

Kiểm chứng ngày 02/12/2026 gồm 106 kiểm thử qua, lint qua, package cài editable thành công, CLI và cú pháp Bash qua. Bộ kiểm thử bao gồm pipeline ảnh với model thay thế, hậu xử lý OWLv2 thật, ánh xạ bbox, native tensor injection/MRoPE, JSON, chọn vùng, profile v2 (prompt chia nhỏ, NMS, fusion, crop qua processor thật với tiny model), API web, script thử tọa độ và bộ đánh giá.
