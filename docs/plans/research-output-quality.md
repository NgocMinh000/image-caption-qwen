# Nghiên cứu: vì sao output caption chưa tốt và cách người khác đã xử lý

Phạm vi: chỉ chất lượng output (đúng vật, đúng nhóm, đúng mô tả, đúng tương tác, caption không bịa). Tốc độ và vận hành để sau.

Dữ liệu dùng để phân tích: lần chạy cuối `eval-runs/field-iter3-final` (5 ảnh: busstop-2, cafe-1, classroom-3, cyclist-3, farmer-1). Tôi đã đọc output thô của Qwen (`raw-output.txt`), thứ tự vùng (`multimodal.json`) và xem ảnh có vẽ box.

## 1. Tổng hợp lỗi và nguyên nhân

### L1. Vật chưa kiểm chứng vẫn được trả như kết quả 6 nhóm

- **Biểu hiện:** 127/185 object (69%) có `status: "not_captioned"` nhưng vẫn mang `category`. Trong đó có nhãn `tool_or_weapon_like` báo nhầm:
  - classroom-3: bow, chisel, file tool ×2, paintbrush ×2;
  - busstop-2: crowbar.
- **Nguyên nhân:** thiết kế output. `select_regions` giữ mọi detection trong `objects` để truy vết (`app/selection.py:165`). Kết quả là danh sách đã kiểm chứng và danh sách ứng viên nằm chung một mảng. Đây không phải lỗi của model.

### L2. Model chép gợi ý detector làm tên vật (anchoring)

- **Biểu hiện:**
  - farmer-1: cái cuốc được `confirmed` là "dùi cui điện" (stun gun), dù mô tả ghi "cái cuốc điện, đầu lưỡi bén, tay cầm gỗ".
  - cyclist-3: quần short thành "chân váy"; thùng rác thành "túi mua sắm"; vùng đầu thành "khuyên tai"; giày thành "tất" (2 lần).
- **Nguyên nhân:**
  - Prompt chỉ đưa **một** nhãn gợi ý cho mỗi vùng, và model được hỏi theo kiểu "có phải là X không". Model nhỏ có xu hướng đồng ý với gợi ý trong prompt. Hiện tượng này được nghiên cứu dưới tên *sycophancy* hay *language prior* của VLM (Zhao et al. 2024).
  - Câu trả lời là văn bản tự do, nên pipeline chỉ thấy một tên và không biết model tin tên đó đến mức nào.
  - Vòng 3 đã thử bỏ hẳn gợi ý (model tự gọi tên). Kết quả tệ hơn: model mất dấu vùng đang mô tả và gọi theo bộ phận cơ thể. Như vậy vấn đề không nằm ở việc có gợi ý, mà ở chỗ **chỉ có một gợi ý và không có cách đo độ tin cậy**.

### L3. Lệch vùng: mô tả trượt sang box khác

- **Biểu hiện (cafe-1, output thô):** prompt có 12 vùng nhưng model viết 14 mục.
  - Ở R9 (ghế), model chèn một mục "người, duplicate_of R1" không có thật.
  - Từ đó mọi mục sau trượt một vị trí: R10 (bàn) nhận mô tả ghế, R11 (ba lô) nhận "bàn", R12 (quần) nhận "ba lô".
  - Cuối cùng dư R13 và R14 "quần dài".
  - `naming.decide` thấy tên khác nhãn detector nên chuyển các mục lệch thành `corrected`, tức là **hợp thức hóa lỗi lệch thành đổi nhãn sai**.
- **Nguyên nhân:**
  - Một lần sinh phải viết 12 mục liên tiếp. Model sinh theo quán tính văn bản chứ không bám từng ảnh crop.
  - ROPE (NeurIPS 2024) đo đúng hiện tượng này: hỏi nhiều vật trong một lượt sinh hallucination nhiều hơn hẳn so với hỏi từng vật một. Lỗi tích lũy dần theo các vật phía sau; khi ép đúng các token trước bằng đáp án (teacher forcing), độ chính xác tăng mạnh.
  - Ngoài ra, khi nhận nhiều ảnh trong một prompt, các model mã nguồn mở dễ nhầm ảnh này với ảnh kia (MIBench, EMNLP 2024).
  - Không có ràng buộc cấu trúc lúc sinh: không ép đúng 12 mục, không ép đúng thứ tự ID, không ép `status` thuộc tập cho phép (model đã viết `"status": "duplicate_of"`).

### L4. Mô tả người bị lẫn thuộc tính của người khác

- **Biểu hiện:**
  - busstop-2: R3 là người đàn ông nhỏ phía sau, nhưng nhận gần nguyên mô tả "người phụ nữ áo khoác xanh dài, túi đeo vai" của R2.
  - busstop-2: R4 mặc hoodie nâu nhưng được tả "áo khoác xanh đậm, đội mũ be đen".
  - cafe-1: R2 là một người khác ở mép phải, nhưng nhận nguyên mô tả của R1.
- **Nguyên nhân:**
  - Cùng cơ chế với L3. Các mục giống loại nhau ("người", "người", "người") là trường hợp *homogeneous* trong ROPE: model đi tắt bằng cách lặp lại câu trước.
  - Crop quá nhỏ làm lỗi nặng thêm. R3 chỉ rộng khoảng 32/1000 ảnh, được phóng to nhiều lần mà không có chi tiết mới, nên model điền thông tin từ ngữ cảnh. Theo "MLLMs know where to look" (ICLR 2025), crop chỉ giúp khi ảnh gốc còn đủ điểm ảnh.

### L5. Caption bịa chi tiết và đọc chữ

- **Biểu hiện:**
  - cafe-1: "đeo vali", trong khi người đó đeo ba lô.
  - farmer-1: "cuốc điện".
  - Caption ghi tên cửa hàng "Bakery Cafe", mô tả ghi "TAYLORS" và "VANS", dù prompt cấm đọc chữ.
- **Nguyên nhân:**
  - Caption được viết **cùng lượt** với phần kiểm chứng (thậm chí viết trước `objects` trong JSON), nên không dựa trên kết quả kiểm chứng.
  - Sau đó không có bước nào đối chiếu danh từ trong caption với các vật đã xác nhận.
  - Lệnh cấm trong prompt không đủ mạnh với model 2B.

### L6. Người vẫn bị bỏ

- **Biểu hiện:** busstop-2 có 2 người bị loại vì `region_limit` (tối đa 12 vùng).
- **Nguyên nhân:** giới hạn vùng tồn tại vì mọi vùng phải nằm chung một lượt sinh. Người chỉ được miễn giới hạn theo nhãn, không được miễn giới hạn tổng.

### L7. Trạng thái mâu thuẫn và trùng lặp không được đánh dấu

- **Biểu hiện:**
  - farmer-1: vòng cổ, đồng hồ, thắt lưng có mô tả "Không phát hiện…" nhưng trạng thái là `uncertain`.
  - Box cuốc chim nằm đúng trên cái cuốc nhưng bị `rejected`. Đúng ra phải là `duplicate` của box cuốc, hoặc `corrected` thành cuốc.
  - Các vật mô tả giống hệt nhau không được đánh `duplicate`.
- **Nguyên nhân:** model 2B tự chọn trạng thái bằng văn bản tự do, không có điểm tin cậy. Trạng thái trùng (`duplicate`) cũng để model quyết, trong khi việc này có thể tính được bằng hình học.

### L8. Không có tương tác

- **Biểu hiện:** `relations` rỗng ở 5/5 ảnh.
- **Nguyên nhân:**
  - Khi đặt sau `objects`, model dừng trước khi tới khóa `relations`.
  - Khi đặt trước (vòng 3), model chép ví dụ thành chuỗi R1→R2→… vô nghĩa.
  - Bắt model 2B suy ra tương tác giữa 12 ID chỉ bằng chữ, trong một lượt sinh dài, là quá sức.

### L9. Detector báo nhầm hoặc thiếu nhãn

- **Biểu hiện:**
  - cafe-1: khung cửa được nhận là "camera an ninh".
  - Ghế băng ở busstop-2 không có nhãn trong catalog.
  - Trường `label` vẫn giữ nhãn ghép như "bicycle bicycle".
- **Nguyên nhân:**
  - Điểm của open-vocabulary detector trộn lẫn kích thước và ngữ nghĩa, nên báo nhầm nhiều với vật nhỏ.
  - Detector đã tính sẵn điểm của mọi nhãn cho mỗi box, nhưng pipeline chỉ dùng nhãn top-1.

### Bảng nguyên nhân gốc

| Nguyên nhân gốc | Lỗi gây ra |
|---|---|
| G1. Một lượt sinh cho mọi vùng | L3, L4, L6, L8, một phần L5 |
| G2. Chỉ một gợi ý, câu trả lời tự do, không có điểm tin cậy | L2, L7, một phần L9 |
| G3. Caption viết trước hoặc cùng lúc với kiểm chứng, không có bước đối chiếu sau | L5 |
| G4. Schema output trộn ứng viên với kết quả | L1 |
| G5. Không ép cấu trúc lúc sinh | L3 (mục thừa), L7 (status sai) |

## 2. Người khác đã giải quyết thế nào

### 2.1. Hỏi từng vật một thay vì hỏi tất cả cùng lúc (G1)

- **ROPE — Multi-Object Hallucination in VLMs (Chen et al., NeurIPS 2024).**
  - Benchmark có 4 cách hỏi: một lượt cho 5 vật (Default), ép định dạng (Student-Forcing), ép đáp án các vật trước (Teacher-Forcing), và hỏi từng vật (Single-Object).
  - Kết luận: hỏi từng vật cho độ chính xác trung bình cao hơn đáng kể so với cả ba kiểu hỏi nhiều vật. Ví dụ LLaVA-7B trên tập vật khác loại tăng từ 8.00 lên 17.37.
  - Tập vật cùng loại cho điểm cao "giả" do model đi tắt bằng văn bản.
  - Khuyến nghị của tác giả: "probe objects individually in visual prompts".
- **Describe Anything Model (NVIDIA, ICCV 2025).** Model chuyên mô tả **một** vùng mỗi lần: encode vùng ở độ phân giải cao (focal prompt) và vẫn giữ ngữ cảnh toàn ảnh. Đây chính là cấu trúc "một vùng, một câu hỏi" mà dự án đang thiếu.
- **Áp dụng:** tách lượt sinh JSON lớn thành nhiều lượt nhỏ độc lập, mỗi lượt một vùng (crop cộng vị trí trên ảnh toàn cảnh). Như vậy:
  - không thể lệch vùng (L3), vì mỗi câu trả lời chỉ thuộc về một vùng;
  - không chép mô tả từ vùng trước (L4), vì không có vùng trước trong ngữ cảnh;
  - không cần giới hạn 12 vùng vì lý do context (L6); giới hạn chỉ còn là chi phí tính toán.

### 2.2. Chấm điểm danh sách ứng viên thay vì để model tự viết tên (G2)

- **DA-HOI — Zero-shot HOI Detection with MLLM-based Detector-agnostic Interaction Recognition (Xuan et al., 2026).**
  - Dùng Qwen2.5-VL 3B. Thay vì để model sinh câu trả lời, họ đưa **danh sách ứng viên** và tính xác suất có điều kiện (likelihood) của từng ứng viên, nên câu trả lời luôn nằm trong danh sách và có tính quyết định (deterministic).
  - Họ báo cáo rằng định dạng trắc nghiệm hay câu hỏi mở bị lỗi định dạng 14–19%.
  - LLaVA-OneVision 0.5B chỉ kém Qwen2.5-VL 3B khoảng 1,6 điểm, nghĩa là cách chấm điểm này vẫn ổn với model nhỏ.
  - Code: https://github.com/SY-Xuan/DA-HOI
- **VQAScore (Lin et al., ECCV 2024).** Dùng xác suất token "Yes" cho câu hỏi "ảnh có thể hiện … không?" làm điểm khớp ảnh–chữ. Không cần fine-tune và đạt kết quả tốt nhất trên 8 benchmark. Đây là cách biến câu trả lời có/không thành một điểm số có thể đặt ngưỡng.
- **Trắc nghiệm so với câu hỏi mở (arXiv 2512.15977).** Trên 372 bộ dữ liệu, chuyển từ trắc nghiệm sang câu hỏi mở làm độ chính xác giảm 12–28 điểm. Một nghiên cứu khác (arXiv 2603.06578) lưu ý: phương án nhiễu phải đủ khó, nếu không kết quả trắc nghiệm bị thổi phồng.
- **MarvelOVD (2024).** Phân lớp lại crop của detector bằng CLIP thì sai nhiều với box chỉ phủ một phần vật hoặc box rơi vào nền, vì crop mất ngữ cảnh và CLIP không có khái niệm "nền". Cách họ xử lý:
  - dùng detector để đánh giá box có chứa vật thật hay không;
  - dùng CLIP để chọn nhãn;
  - kết hợp hai điểm.
- **Sycophancy trong VLM (Zhao et al. 2024, arXiv 2408.11261).** Câu hỏi dẫn dắt khiến VLM đồng ý theo gợi ý, và gợi ý càng mạnh thì càng dễ đồng ý. Đây là cơ chế đứng sau L2.
- **Áp dụng cho bước kiểm chứng từng vùng:**
  - **Danh sách ứng viên:** top-k nhãn của OWLv2 cho chính box đó (OWLv2 đã chấm mọi nhãn trong một lượt chạy), cộng nhãn DINO, cộng các nhãn cùng họ, cộng hai lựa chọn "không có vật nào (nền)" và "vật khác ngoài danh sách".
  - **Trộn thứ tự ứng viên,** vì ROPE ghi nhận model thiên về các lựa chọn đứng đầu danh sách.
  - **Chấm điểm:** log-likelihood của từng ứng viên, chuẩn hóa theo độ dài, rồi softmax trên cả danh sách.
  - **Quyết định trạng thái theo điểm, không theo chữ model viết:**
    - nhãn top-1 cùng họ với detector và có xác suất ≥ ngưỡng: `confirmed`;
    - nhãn khác trong 6 nhóm và có xác suất ≥ ngưỡng: `corrected`;
    - "nền" thắng: `rejected`;
    - "vật khác" thắng, hoặc không lựa chọn nào vượt ngưỡng: `uncertain`.
  - **Kiểm tra lần hai (tùy chọn):** hỏi có/không với nhãn top-1, kiểu VQAScore.
  - **Ví dụ cụ thể:** cái cuốc sẽ có "hoe", "pickaxe", "stun gun", "baseball bat" trong danh sách. Model chỉ phải chọn trong đó, không bị một gợi ý "dùi cui điện" dắt đi.

### 2.3. Viết caption sau, từ các sự thật đã kiểm chứng, rồi soát lại (G3)

- **Woodpecker (Yin et al., Science China 2024).** Sửa hallucination sau khi sinh, gồm 5 bước:
  1. trích các vật chính trong câu trả lời;
  2. đặt câu hỏi cho từng vật ("có X không, bao nhiêu?") và từng thuộc tính ("X màu gì, đang làm gì?");
  3. trả lời câu hỏi về vật bằng Grounding DINO, câu hỏi về thuộc tính bằng mô hình VQA;
  4. ghép thành các "sự thật thị giác" kèm bbox;
  5. cho LLM viết lại câu trả lời theo các sự thật đó, sửa ít nhất có thể.

  Trên POPE, độ chính xác của MiniGPT-4 tăng từ 54,67 lên 85,33. Ablation cho thấy phần tồn tại và số lượng tốt lên chủ yếu nhờ detector, phần màu sắc nhờ VQA. Code: https://github.com/BradyFU/Woodpecker
- **HALC (Chen et al., ICML 2024).** Giảm hallucination ngay lúc decode. Khi sinh tới token danh từ, phương pháp dùng Grounding DINO để tìm vùng bằng chứng rồi so sánh các phân phối token. Phương pháp này xử lý cả ba loại lỗi: tồn tại, thuộc tính, quan hệ. Code: https://github.com/BillChan226/HALC
- **Áp dụng:**
  - Đảo thứ tự: kiểm chứng vùng, rồi mô tả vùng, **cuối cùng** mới viết caption. Prompt caption chỉ nhận danh sách vật và tương tác đã xác nhận, kèm ảnh toàn cảnh.
  - Soát sau khi viết: dùng lexicon tiếng Việt sẵn có (`evaluation/lexicon.py`) để trích danh từ trong caption. Danh từ nào không khớp vật đã xác nhận thì hỏi có/không với ảnh, kiểu VQAScore. Nếu điểm thấp thì bỏ cụm đó hoặc cho model viết lại với chỉ thị sửa ít nhất có thể, như Woodpecker.
  - Lọc cụm trong ngoặc kép hoặc chữ in hoa dài (tên riêng đọc từ ảnh) bằng regex. Cách này chắc chắn hơn lệnh cấm trong prompt.
  - HALC can thiệp sâu vào decode, khó gắn với Qwen3.5. Chỉ nên tham khảo ý tưởng, không nên áp dụng trực tiếp.

### 2.4. Tương tác: ghép cặp bằng hình học, chấm điểm từng cặp (L8)

- **DA-HOI (2026).**
  - Ghép mọi người với mọi vật, lọc bằng điểm khả năng tương tác, rồi cho MLLM chọn trong danh sách động từ phù hợp với loại vật, ví dụ "cầm chim", "cho chim ăn". Việc chọn dùng likelihood, giống mục 2.2.
  - Kết quả training-free trên HICO-DET là 31,50 mAP với Qwen2.5-VL 3B.
- **RECODE (NeurIPS 2023).** Tách mỗi vị từ thành tín hiệu chủ thể, đối tượng và vị trí tương đối. Vị trí được biểu diễn bằng hai box màu khác nhau cho chủ thể và đối tượng.
- **Đánh dấu vùng trực tiếp lên ảnh:**
  - "What does CLIP know about a red circle?" (ICCV 2023) và ViP-LLaVA cho thấy vẽ dấu đỏ lên ảnh là cách chỉ vùng hiệu quả, không cần crop.
  - Set-of-Mark ghi nhận model mã nguồn mở hiểu số đánh dấu kém hơn GPT-4V. Vì vậy nên dùng box màu kèm chữ mô tả màu ("người trong khung đỏ, vật trong khung xanh"), không dùng số.
- **Áp dụng:**
  - **Tạo cặp ứng viên:** người × vật đã xác nhận, chỉ giữ cặp có box chồng nhau hoặc ở gần nhau. Ví dụ ba lô nằm trong box người, mũ nằm ở phần trên box người.
  - **Chấm điểm mỗi cặp:**
    - ảnh đầu vào: crop vùng hợp của hai box, người khung đỏ, vật khung xanh;
    - danh sách vị từ theo loại vật, ví dụ ba lô có "đeo", "cầm", "không tương tác";
    - chọn vị từ bằng likelihood, có lựa chọn "không tương tác" làm mặc định.
  - **Kết quả:** loại bỏ hoàn toàn việc model tự sinh chuỗi R1→R2.

### 2.5. Ép cấu trúc khi vẫn cần JSON (G5)

- **XGrammar** có `LogitsProcessor` cho HF transformers. Processor này nhận JSON schema và ép từng token hợp lệ, ví dụ `status` chỉ được nằm trong tập cho phép và `objects` có đúng N mục theo đúng thứ tự ID. Outlines dùng XGrammar làm backend. Cần kiểm tra API theo phiên bản đã cài.
- **"Let Me Speak Freely?" (Tam et al., EMNLP 2024).** Ép định dạng chặt (JSON mode) làm giảm khả năng suy luận, nhưng có thể **tăng** độ chính xác cho tác vụ phân loại.
- **Áp dụng:**
  - Phần phân loại (trạng thái, nhãn) chuyển sang chấm điểm, không cần JSON.
  - Phần văn bản (mô tả, caption) để tự do nhưng ngắn.
  - Nếu vẫn giữ một JSON nào đó, ép bằng grammar thay vì dựa vào `repair` sau khi sinh.

### 2.6. Tách kết quả với ứng viên (G4)

Đây là việc thiết kế, không cần nghiên cứu.

- `objects` chỉ chứa `confirmed`, `corrected`, cộng `uncertain` có gắn cờ.
- Detection chưa kiểm chứng chuyển sang `candidates` (hoặc `detections`), không mang trường `category` ở cấp kết quả.
- Web UI đổi theo.

### 2.7. Lựa chọn nặng hơn (chỉ ghi nhận, chưa đề xuất)

- **DAM-3B** cho mô tả vùng. Model 3B không chạy chung với Qwen 2B trên 8 GB, nên phải nạp luân phiên. Một số checkpoint dùng giấy phép NVIDIA non-commercial. Nên thử sau khi các bước trên đã có số đo.
- **RAM++** (Recognize Anything) để tag mở toàn ảnh, đối chiếu với caption và bù cho catalog đóng (ví dụ ghế băng). Pipeline RAM + Grounded-SAM đã được dùng rộng rãi.

## 3. Phương án đề xuất: luồng "kiểm chứng trước, mô tả sau"

```
detect (giữ nguyên) ──> chọn vùng (người ưu tiên, bỏ giới hạn tổng theo context)
   │
   ├─ B1 Kiểm chứng từng vùng: ảnh toàn cảnh có khung đỏ + crop,
   │     chấm likelihood danh sách ứng viên (top-k OWL + DINO + nền + vật khác)
   │     ──> status, verified_label, p  (không có văn bản tự do)
   ├─ B2 Trùng lặp: IoU / containment + cùng verified_label ──> duplicate (tính toán, không hỏi model)
   ├─ B3 Mô tả từng vùng đã xác nhận: 1 câu, prompt riêng cho từng vùng,
   │     người theo khung cố định (tóc, áo, quần, mũ, phụ kiện, tư thế);
   │     crop quá nhỏ (cạnh gốc < ~40 px) thì không mô tả thuộc tính
   ├─ B4 Tương tác: cặp người×vật gần nhau ──> chấm likelihood danh sách vị từ
   ├─ B5 Caption: viết từ ảnh toàn cảnh + danh sách sự thật đã xác nhận
   └─ B6 Soát caption: danh từ không có trong sự thật ──> hỏi có/không (P(yes)) ──> bỏ hoặc viết lại;
         lọc chữ đọc từ ảnh
output: objects (đã kiểm chứng) | candidates (chưa kiểm chứng) | relations | caption | scores
```

Phương án mới khác các vòng trước ở bốn điểm:
- Vòng 3 bỏ gợi ý và cho model gọi tên tự do. Phương án mới đưa **nhiều** ứng viên và chấm điểm, nên vẫn giữ được "mỏ neo" giúp model biết đang nhìn vật gì, mà không bị một nhãn duy nhất dắt đi.
- Vòng 2 cho model tự chọn nhóm. Phương án mới lấy nhóm từ nhãn đã chấm điểm, nên luôn nằm trong catalog.
- Mọi quyết định trạng thái đều có số xác suất, có thể chỉnh ngưỡng trên tập đánh giá.
- Không còn lượt sinh nào phải đi qua nhiều vùng.

### Thứ tự triển khai

Trạng thái: P0–P5 đã có mã (profile v3, `app/staged.py`), chưa đo trên model thật. Chi tiết và chỗ khác với kế hoạch: `p1-p5-staged.md`.

| Bước | Nội dung | Sửa lỗi | Rủi ro |
|---|---|---|---|
| P0 | Tách `objects` và `candidates`. Lập đáp án cho 10 ảnh hiện trường: vật trong 6 nhóm, box, thuộc tính người chính, tương tác. Viết script chấm điểm. | L1; đo được mọi bước sau | Gán đáp án tốn công: tôi soạn nháp, bạn duyệt |
| P1 | B1 + B2: kiểm chứng bằng likelihood trên danh sách ứng viên | L2, L3, L7, một phần L9 | Likelihood của tên tiếng Việt nhiều token bị lệch theo độ dài, cần chuẩn hóa. Ngưỡng cần chỉnh trên P0 |
| P2 | B3: mô tả từng vùng, khung cố định cho người | L4, L6 | Thời gian tăng theo số vùng (để sau) |
| P3 | B5 + B6: caption từ sự thật, rồi soát | L5 | Danh từ ngoài lexicon không soát được |
| P4 | B4: tương tác bằng cặp và chấm vị từ | L8 | Danh sách vị từ theo loại vật phải soạn tay |
| P5 | Ép grammar cho JSON còn lại (nếu còn) | phần còn lại của L3, L7 | Phiên bản XGrammar với transformers đang ghim |

### Cách đo cho mỗi bước (trên đáp án P0)

- **Độ chính xác của `objects`:** tỉ lệ vật được giữ có nhãn và nhóm đúng, tính riêng `tool_or_weapon_like`.
- **Độ phủ:** tỉ lệ vật trong đáp án được giữ đúng, tính riêng cho người.
- **Tỉ lệ lệch vùng:** số mô tả nói về vật khác với vật trong box.
- **Thuộc tính người:** tỉ lệ đúng của màu áo, loại quần, mũ, phụ kiện.
- **Tương tác:** precision và recall.
- **Caption:** số cụm sai sự thật, CHAIR theo lexicon.

Chỉ chuyển sang bước tiếp theo khi chỉ số của bước hiện tại tốt hơn bản `field-iter3-final`, so trên cùng ảnh.

## Nguồn

- ROPE, Multi-Object Hallucination in Vision-Language Models: https://arxiv.org/abs/2407.06192
- MIBench, nhầm lẫn khi nhận nhiều ảnh: https://arxiv.org/abs/2407.15272
- Describe Anything (DAM): https://arxiv.org/abs/2504.16072 · https://github.com/NVlabs/describe-anything
- DA-HOI, MLLM-based Detector-agnostic Interaction Recognition: https://arxiv.org/abs/2602.15124 · https://github.com/SY-Xuan/DA-HOI
- VQAScore: https://arxiv.org/abs/2404.01291
- Trắc nghiệm so với câu hỏi mở cho VLM: https://arxiv.org/abs/2512.15977 · https://arxiv.org/abs/2603.06578
- MarvelOVD: https://arxiv.org/abs/2407.21465
- Sycophancy in Vision-Language Models: https://arxiv.org/abs/2408.11261
- Woodpecker: https://arxiv.org/abs/2310.16045 · https://github.com/BradyFU/Woodpecker
- HALC: https://arxiv.org/abs/2403.00425 · https://github.com/BillChan226/HALC
- RECODE, Zero-shot Visual Relation Detection: https://arxiv.org/abs/2305.12476
- What does CLIP know about a red circle?: https://arxiv.org/abs/2304.06712
- Set-of-Mark Prompting: https://arxiv.org/abs/2310.11441
- XGrammar JSON generation: https://xgrammar.mlc.ai/docs/how_to/json_generation.html
- Let Me Speak Freely?: https://arxiv.org/abs/2408.02442
- MLLMs Know Where to Look (crop cho vật nhỏ): https://arxiv.org/abs/2502.17422
- Recognize Anything (RAM/RAM++): https://github.com/xinyu1205/recognize-anything
- Confidence Scores in Open-Vocabulary Detection Are a Biased Mixture of Scale and Semantics: https://arxiv.org/abs/2607.10993

Ghi chú: các số liệu của ROPE, Woodpecker và DA-HOI ở trên lấy từ phần văn bản đã đọc trực tiếp. Một số chi tiết phụ của ROPE (thiên vị theo thứ tự trong danh sách, ảnh hưởng của kích thước vật) lấy từ phần tóm tắt và chưa đối chiếu nguyên văn.
