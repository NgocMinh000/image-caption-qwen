# Scope v4: mô tả ảnh hiện trường CSHS

Chốt ngày 08/12/2026, sửa ngày 09/12/2026 (người: bỏ giới tính, nhóm tuổi; thiết bị: chỉ loại và màu). Tài liệu tham khảo: "Phạm vi khả thi image captioning CSHS với Qwen3.5-VL". Khi tài liệu đó khác với file này, làm theo file này.

## 1. Bài toán

Từ **một ảnh tĩnh** (CCTV hoặc ảnh chụp gần hiện trường), hệ thống:
- phát hiện các đối tượng thuộc danh mục đóng;
- gán cho mỗi đối tượng một bộ thuộc tính nhỏ, chọn từ danh sách cố định;
- xuất JSON có cấu trúc, và một caption tiếng Việt được kiểm tra theo JSON.

**JSON là sản phẩm chính.** Caption chỉ để đọc nhanh.

## 2. Quyết định đã chốt

| Vấn đề | Quyết định |
|---|---|
| Ảnh đầu vào | Cả CCTV xa và ảnh chụp gần. Bước đầu tiên phân loại ảnh, và kết quả đó làm cổng cho các bước sau |
| Model | Qwen3.5-4B (bản chạy được trên server). Pipeline không giả định cỡ model |
| Phát hiện | Detector (DINO hoặc LLMDet, cộng OWLv2), **thêm** Qwen grounding theo từng nhóm lớp để tăng recall. Qwen kiểm chứng box |
| Đầu ra chính | JSON. Khoá và giá trị enum bằng tiếng Anh cố định, kèm trường `*_vi` để hiển thị |
| Caption | LLM viết tự do từ JSON. Sau đó kiểm tra lại theo JSON và sửa hoặc cắt chỗ sai |
| Mục trong scope | I (người), II (đồ vật), III (bối cảnh và cổng), V (dấu vết), VI (vùng chữ, không OCR) |
| Ngoài scope | IV (hành động), VII (diễn biến), IX (âm thanh), OCR, nhận dạng danh tính |
| Tương tác người – vật | Bỏ bước hỏi động từ (`relate`). Quan hệ giữa các đối tượng do LLM tự viết trong caption, không ép và không xác minh. Code chỉ tính `parent_id` theo hình học |
| Danh mục | Thu hẹp theo file khả thi, bỏ đồ gia dụng, đồ ăn uống, đồ chơi… |
| Vật giống vũ khí | Chỉ 3 nhóm hình thái: `blade_like`, `stick_like`, `gun_like`. Luôn có `needs_review: true`. Không dùng tên "súng", "dao", "dùi cui" |
| Vùng chữ | Định vị, chấm `legibility`, lưu crop và đặt cờ `needs_ocr`. OCR là hệ thống khác |
| Bộ thuộc tính | Làm bộ lõi trước (mục 4). Chỉ mở rộng sau khi đã đo |
| Độ trễ | Dưới khoảng 1 phút mỗi ảnh. Mỗi đối tượng được hỏi bằng **một** lượt sinh JSON có ràng buộc, không hỏi trắc nghiệm từng trường |
| Profile | Làm profile mới **v4**. Xoá v1, v2, v3 cùng code chỉ chúng dùng |
| Dữ liệu đo | Chỉ có field-20. Mở rộng đáp án field-20 theo schema mới |

## 3. Pipeline v4

1. **Cổng ảnh** (một lượt trên cả ảnh): lấy các trường cấp ảnh ở mục 4.1.
2. **Phát hiện**:
   - detector chạy theo danh mục đã thu hẹp;
   - Qwen grounding chạy theo từng nhóm: người; phương tiện; đồ mang theo; vật giống vũ khí; giấy tờ và thiết bị; vùng chữ; dấu vết;
   - các lớp ở mục V chỉ bật theo `image_type`.
3. **Hậu xử lý bằng code**:
   - gộp box giữa các nguồn, lọc box nhỏ;
   - tính `region` (vùng 3×3), `area_ratio`, `parent_id`, `attributes_enabled` (theo ngưỡng pixel);
   - với vùng chữ, quyết định `too_small` theo chiều cao box.
4. **Kiểm chứng nhãn** trên crop, như v3 (trắc nghiệm, có "nền" và "vật khác").
5. **Thuộc tính**: mỗi đối tượng có `attributes_enabled` được hỏi một lượt JSON trên crop, theo schema của lớp đó. Giá trị bị ràng buộc khi sinh, thinking tắt.
6. **Kiểm tra hợp lệ**:
   - giá trị ngoài enum đổi thành `unknown`;
   - nếu `infrared`, mọi trường `color` thành `null`;
   - đối tượng thuộc II.4 được đặt `needs_review`.
7. **Caption**: LLM viết từ JSON. Sau đó kiểm tra caption theo JSON:
   - đối tượng không có trong JSON;
   - màu hoặc số lượng trái với JSON;
   - tên vũ khí cụ thể;
   - màu trên ảnh hồng ngoại;
   - chữ đọc từ ảnh.

   Chỗ sai được viết lại một lần, nếu vẫn sai thì cắt.

## 4. Schema lõi (đợt 1)

Mọi enum đều có `unknown`. Trường đánh dấu *(code)* không bao giờ hỏi model.

### 4.1. Cấp ảnh (mục III)

| Trường | Giá trị |
|---|---|
| `image_type` | `cctv` / `close_up` / `unknown` |
| `indoor_outdoor` | `indoor` / `outdoor` / `unknown` |
| `place` | `street` / `alley` / `sidewalk` / `intersection` / `parking` / `shop` / `bank_atm` / `home_room` / `corridor_stairs` / `yard_gate` / `warehouse` / `station` / `other` |
| `lighting` | `day` / `night_lit` / `dark` |
| `infrared` | `yes` / `no` |
| `backlit` | `yes` / `no` |
| `weather` | `rain` / `fog` / `none_visible` |
| `image_quality` | `clear` / `blurry` / `noisy` / `partly_occluded` |
| `scene_disturbed` | `yes` / `no` (chỉ hỏi khi ảnh chụp gần và trong nhà) |

### 4.2. Trường chung của mọi đối tượng

`id`, `class`, `group`, `label_vi`, `bbox` (pixel), `region` *(code, 3×3)*, `area_ratio` *(code)*, `parent_id` *(code)*, `attributes_enabled` *(code)*, `status` (`confirmed` / `uncertain`), `needs_review`, `source` (`detector` / `qwen_grounding` / cả hai), `attributes`.

### 4.3. Thuộc tính theo lớp

| Lớp | Thuộc tính lõi |
|---|---|
| Người (I) | `upper` {type: short_sleeve / long_sleeve / jacket / raincoat / uniform, color}; `lower` {type: long_pants / shorts / skirt, color}; `headwear` (helmet / cap_hat / none) + color; `mask` (yes / no); `face_visibility` (visible / partly_covered / fully_covered / back_turned); `pose` (standing / sitting / on_vehicle / lying / bending_kneeling) |
| Phương tiện (II.1) | `vehicle_type` (motorbike / bicycle / car / pickup / bus / truck / cart / boat / other); `color`; `has_rider` (yes / no). Số người trên xe hai bánh *(code, theo `parent_id`)* |
| Thiết bị (II.2) | `device_type` (phone / laptop / tablet / camera); `color`. Chỉ hai trường này |
| Đồ cá nhân (II.3) | `asset_type` (backpack / handbag / crossbody_bag / suitcase / plastic_bag / carton_box / sack); `color` |
| Vật giống vũ khí (II.4) | `shape_group` (blade_like / stick_like / gun_like); `color`. Luôn có `needs_review` |
| Giấy tờ (II.5) | `doc_form` (card / sheet / booklet / envelope); `color` |
| Vị trí đồ vật (II, trừ thiết bị) | `placement` (in_hand / worn / on_vehicle / on_ground / on_surface). Gợi ý từ code theo `parent_id`, model xác nhận |
| Dấu vết (V) | Lớp: fire / smoke / burn_mark / broken_glass / damaged_door / damaged_vehicle / overturned_vehicle / object_on_road / stain. Thuộc tính lõi: `color`, chỉ áp cho smoke và stain. Lớp chỉ dành cho ảnh gần bị tắt khi `image_type = cctv` |
| Vùng chữ (VI) | `region_type` (license_plate / sign / place_info / clothing_text / product_label / document_text / screen_text); `legibility` (clear / blurry / partly_covered / fully_covered / too_small *(code)*); `needs_ocr` *(code)*; đường dẫn crop |
| Cửa, cổng (III) | `entrance_type` (door / gate / window / shutter); `state` (open / closed) |

Bảng màu cố định: black, white, gray, red, orange, yellow, green, blue, brown, pink, purple, beige, silver, multi.

## 5. Ngoài scope đợt này

- Giới tính, nhóm tuổi của người: không hỏi, không ghi vào JSON, caption không được nói (bỏ ngày 09/12/2026).
- Thiết bị: ngoài loại và màu thì không hỏi gì (màn hình bật/tắt, vị trí; bỏ ngày 09/12/2026).
- Thuộc tính không thuộc bộ lõi: tóc, hình xăm, giày dép, hoạ tiết áo, áo có chữ hoặc logo, quần áo rách, mức che thân, hãng xe, hướng đầu xe, cửa xe hoặc cốp mở/đóng, tình trạng giấy tờ, chi tiết biển số. Các thuộc tính này được thêm sau khi đo.
- Động từ tương tác, hành động, hướng di chuyển.
- Đọc chữ.

## 6. Ảnh hưởng tới code hiện có

- Profile v1, v2 và code riêng của chúng đã bị xoá (08/12/2026); v3 bị xoá ở G7. Một số phần được giữ lại để v4 dùng: detector, kiểm chứng trắc nghiệm, crop, ép mẫu khi sinh, lọc chữ đọc từ ảnh.
- Bước `relate` và phần soát hành động trong caption (commit `55b52b9`) bị bỏ, vì không còn quan hệ đã xác nhận để đối chiếu.
- `evaluation/field.py` và `scripts/score_field.py` cần chấm thêm:
  - thuộc tính (độ chính xác khi model không trả `unknown`, và coverage);
  - cấp ảnh;
  - vùng chữ;
  - dấu vết.
- Giao diện web hiển thị JSON mới và cờ `needs_review` / `needs_ocr`.

## 7. Cần xác nhận khi làm

- Thang toạ độ grounding của Qwen3.5-4B: chạy `scripts/probe_coordinates.py`.
- Cách gộp box từ Qwen grounding với box từ detector, và độ trễ thực tế trên server.
- Ngưỡng pixel cho `attributes_enabled` và `too_small`: đo trên field-20.
