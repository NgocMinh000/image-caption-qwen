# Caption ảnh bằng region tokens

Project chỉ giữ luồng ảnh → DINO/OWLv2 → bbox/ID → visual embeddings vùng → Qwen3.5 → caption tiếng Việt.

```mermaid
flowchart TD
    A[Ảnh đầu vào] --> B[Chuẩn hóa EXIF và RGB]
    B --> C[6 nhóm query, DINO và OWLv2, 12 forward]
    C --> D[Lọc và fusion, bbox xyxy và ID ổn định]
    D --> E[Giải phóng detector]
    E --> F[Encode toàn cảnh sạch một lần]
    F --> G[Ánh xạ bbox lên merged grid, chọn tensor vùng]
    G --> H[Toàn cảnh và từng khối vùng qua mm_encoder_outputs]
    H --> I[Native MRoPE, một generation Qwen3.5]
    I --> J[Kiểm tra JSON, ID, trạng thái và tương tác]
    J --> K[Caption, objects, relations và bằng chứng tensor]
```

## Cài đặt

Chạy trên Linux với GPU CUDA hỗ trợ BF16.

```bash
bash scripts/install_region_tokens.sh cuda
```

Checkpoint phải có sẵn trong `models/`, kèm receipt và checksum từ quy trình tải đã sử dụng.

| Thư mục | Checkpoint | Receipt |
|---|---|---|
| `grounding-dino-base` | `IDEA-Research/grounding-dino-base`, revision `12bdfa3120f3e7ec7b434d90674b3396eccf88eb` | `grounding_checkpoint.json` |
| `owlv2-base-patch16-ensemble` | `google/owlv2-base-patch16-ensemble`, revision `cfd3195ba4ea9592eec887ded089f4c08eff231d` | `vision_checkpoint.json` |
| `Huihui-Qwen3.5-2B-abliterated` | `huihui-ai/Huihui-Qwen3.5-2B-abliterated`, revision `b2e291a65f29a9b148981fa5299caea5d35bd4c8` | `correction-model-info.json` |

Transformers khóa commit `fd3cf0140de03f7619ac95b5cfed05b711ff9e22`. Torch 2.6.0, Torchvision 0.21.0. Installer có chế độ `cpu` cho kiểm thử tiny model.

## Xử lý ảnh

```bash
.venv-region-tokens/bin/python -m app caption \
  --image /path/to/image.jpg --models-root models --output outputs
```

Mỗi lệnh tạo thư mục UUID mới trong `outputs/`. Để chỉ tạo detection archive, thay `caption` bằng `detect`. Có thể dùng lại detection của cùng ảnh bằng `--detection outputs/<UUID>/detection/response.json`.

Detection giữ baseline gồm sáu nhóm, DINO threshold 0.5, text threshold 0.4, OWL threshold 0.4, fusion IoU 0.6. Bbox dùng hệ pixel của ảnh chuẩn hóa EXIF. Crop padding bằng 0 vì VLM nhận tensor vùng chọn từ đặc trưng toàn cảnh. Mỗi bbox chọn mọi ô merged grid giao vùng bằng floor/ceil, giữ thứ tự row-major. Toàn cảnh encode một lần, mỗi ID có một khối embeddings. Native MRoPE dùng grid cục bộ từng khối; tọa độ tuyệt đối và token indices lưu trong manifest.

Giới hạn 31 đối tượng cộng một khối toàn cảnh, context 16384, thinking 2048 và kết quả 3072 token. Trước khi nạp Qwen, các bbox chồng nhau (IoU ≥ 0.6) cùng nhãn hoặc cùng nhóm gần nghĩa (`CONCEPT_FAMILIES` trong `app/grounding_catalog.py`, ví dụ knife/kitchen knife, car/taxi, paper/document) được gộp, giữ bbox điểm cao hơn; sau đó chỉ giữ 31 bbox điểm cao nhất. Detection archive vẫn giữ mọi nhãn gốc. Nếu prompt vẫn vượt context, backend bỏ dần vùng điểm thấp nhất. Mọi ID bị bỏ vẫn có trong `objects` với `status: "not_captioned"` và lý do (`duplicate_box`, `region_limit`, `context_budget`), tổng hợp tại `region_selection`. Preflight parity chạy riêng trước generation, một lần cho mỗi bộ runtime và mã nguồn: kết quả đạt được cache tại `outputs/.parity-cache/`, các lượt sau ghi `"cached": true` vào `native-parity.json`. Dùng `--recheck-parity` để buộc chạy lại. Thinking bị đóng sớm khi phát hiện lặp; câu trả lời lặp thì dừng ngay. Đầu ra gồm `caption`, `objects`, `relations`; nhãn detector là giả thuyết.

JSON từ mô hình được đọc nới lỏng: bỏ code fence và chữ thừa, ID thiếu hoặc sai thành `uncertain`, relation sai bị bỏ hoặc hạ xuống `uncertain`. Mọi chỉnh sửa ghi trong `repairs`, bản gốc ở `raw-output.txt`. Lượt xử lý chỉ dừng khi lỗi detection, không có ứng viên, không parse được JSON, không còn đối tượng hợp lệ hoặc thiếu caption; bằng chứng đã có vẫn được lưu. Ảnh đầu vào tối đa 50 MB và 50 MP (đặt `CAPTION_MAX_UPLOAD_BYTES`, `CAPTION_MAX_SOURCE_PIXELS` để giảm).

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

## Kiểm thử

```bash
.venv-region-tokens/bin/python -m pip install pytest
.venv-region-tokens/bin/python -m pytest -q
```

Assets processor/tokenizer đúng revision nằm trong `assets/region-token-processor/`, phục vụ kiểm thử phần mềm. Các kiểm thử native dùng tiny model ngẫu nhiên và fixture output. Nghiệm thu GPU với weights Huihui thật, chất lượng nhận dạng và latency/VRAM vẫn cần thực hiện trên máy có checkpoint.

Kiểm chứng ngày 02/12/2026 gồm 69 kiểm thử qua, lint qua, package cài editable thành công, CLI và cú pháp Bash qua. Bộ kiểm thử bao gồm pipeline ảnh với model thay thế, hậu xử lý OWLv2 thật, ánh xạ bbox, native tensor injection/MRoPE, JSON, chọn vùng và script thử tọa độ.
