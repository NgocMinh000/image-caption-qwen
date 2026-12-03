# P0: tách kết quả khỏi ứng viên, lập đáp án ảnh hiện trường

Bước đầu của lộ trình trong `research-output-quality.md`. P0 chỉ thay mã nguồn; chưa chạy lại model.

## 1. Bố cục kết quả (sửa L1)

Trước P0, mọi box của detector nằm chung trong `objects`, mỗi box có `category`. Một hệ thống đếm vật theo nhóm sẽ đếm cả 69% box Qwen chưa xem, trong đó có "chisel" và "bow" trong lớp học.

Sau P0, việc tách nằm trong `app/results.py` và được gọi từ `app/pipeline.py`:

| Khóa | Gồm |
|---|---|
| `objects` | `confirmed`, `corrected` (`accepted: true`); `uncertain` (`accepted: false`) |
| `candidates` | `rejected`, `duplicate`, `not_captioned`; không có `category`, chỉ có `detector_category` |
| `groups` | 6 nhóm → ID các vật `accepted` |
| `result_layout` | `"objects-candidates-groups-v1"` |

Các thay đổi đi kèm:
- Nhãn ghép của DINO được đổi về nhãn catalog; cụm gốc giữ trong `detector_phrase`.
- Web UI ghép `objects` với `candidates` để hiển thị. Số đếm trên chip nhóm lấy từ `groups`, tức chỉ đếm vật được giữ.
- `evaluation/systems.py` và phần tóm tắt job của web đọc mọi box qua `results.all_objects`, nên chỉ số detection không đổi.

## 2. Đáp án và bộ chấm điểm

- **`evaluation/field.py`:** định dạng đáp án, kiểm tra đáp án hợp lệ, so khớp và chấm điểm. Định dạng ghi ở đầu file.
- **`scripts/score_field.py`:** ba lệnh:
  - `draft` lập nháp từ một lần chạy;
  - `draw` vẽ đáp án lên ảnh để duyệt;
  - `score` chấm điểm.
- **`app/naming.py`:**
  - `head()` lấy cụm danh từ đầu của mô tả, dùng để bắt lỗi lệch vùng; P1 sẽ dùng lại hàm này;
  - `terms()` liệt kê các vật được nhắc trong một câu.

Các điểm cần biết khi đọc số:
- Ghép box dùng họ nhãn (`CONCEPT_FAMILIES`). Họ nhãn này được lập để gộp box trùng nên khá thô: skirt cùng họ với pants, suitcase cùng họ với backpack. Vì vậy có thêm `precision_exact_label`, và phần caption so đúng nhãn.
- Không có nhãn "shorts" trong catalog. Quần short được ghi là `pants`, đúng như từ đồng nghĩa "quần short" trong `app/naming.py`.
- Các từ hay dùng như động từ ("kéo", "cưa", "cuốc"…) không được tính là vật khi chấm caption. Danh sách này và regex chữ đọc từ ảnh nằm ở `app/naming.py` (`VERB_LIKE`, `READ_TEXT`), dùng chung với bước soát caption của v3.
- Bộ chấm chỉ so từ khóa và IoU, nên chỉ đếm được lỗi. Lỗi nó báo vẫn cần người xem ảnh để xác nhận.

## 3. Việc còn lại của P0

1. Lập nháp đáp án cho 10 ảnh. Lệnh `draft` lấy từ `eval-runs/field-iter3-final` cho 5 ảnh. 5 ảnh còn lại chỉ có kết quả của lần chạy đầu (`eval-runs/field-20/v2`), lúc còn lỗi lệch vùng, nên phải đóng box gần như từ đầu.
2. Duyệt từng ảnh trên bản vẽ:
   - sửa nhãn và box;
   - thêm vật bị sót;
   - đánh dấu `crowd` cho nhóm người ở xa;
   - ghi `attributes_vi` cho người chính, `relations`, `also_present`, `caption_false_vi`;
   - cuối cùng đặt `"reviewed": true`.
3. Chấm `field-iter3-final` để có mốc so sánh, rồi chạy v3 bằng `scripts/run_field.py` và chấm trên cùng ảnh (xem `p1-p5-staged.md`).
