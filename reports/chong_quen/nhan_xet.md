## Nhận xét (viết tay, cập nhật sau mỗi run)

Mọi số đo cùng `scripts/evaluation/eval_chong_quen.py`. best.pt chọn theo val (SOICT cam_07 + 4 điểm v10), không theo test.
"Ngã tư", "Ấn Độ", "Camera VN" chấm theo mốc/nhãn nháp yolov8x → thiên về model giống COCO; SOICT test và test v10 là nhãn người gán.

### Chất lượng nhãn giả yolov8x (trước khi train, 28/11)

`scripts/data_prep/audit_pseudo_labels.py` so nhãn giả với nhãn người gán sẵn có của chính các khung đó (`reports/v6split_pseudo/audit.json`):
- SOICT ngày, ngưỡng 0,6: yolov8x chỉ bắt **3%** xe máy người gán (8% được tô xám, còn ~89% thành "nền"), ô tô 37%; SOICT đêm gần như không bắt gì (xe máy 0,2%, ô tô 8%).
- Hộp yolov8x gán "bus" ở SOICT ngày: ~29% là xe tải thật (62/217 cặp trùng) → bản nhãn giả thuần có thể kéo AP xe tải/xe buýt xuống.
- Camera Đà Nẵng khá hơn (ô tô 77%, xe máy 37%, precision ô tô 0,95).
- Vì vậy chạy 2 bản trên cùng khung: **nhãn giả thuần** (`t2_pseudo`, theo kế hoạch) và **ghép** (`t2_ghep`: nhãn người gán gốc + bù hộp yolov8x không trùng — 691 ô tô, 138 xe buýt, 149 xe máy).

### T2 — 3 hạt giống (42, 0, 1), 29/11
- Độ dao động nhỏ ở các thước đo nhãn người gán: SOICT mAP50 0,789 ± 0,004, test v10 0,756 ± 0,005, xe máy SOICT 0,883 ± 0,001.
- Dao động lớn ở xe tải SOICT (0,620 ± 0,022), Ấn Độ ô tô (0,692 ± 0,028) và ngã tư xe máy ở conf 0,25 (0,903 ± 0,017) → chênh lệch < ~2 SD giữa các cấu hình ở những cột này (vd. T1 0,940 vs T2 0,907 ngã tư; xe tải 0,60 vs 0,64) KHÔNG đủ kết luận từ 1 seed.
- So với L2-SP + COCO 5k (1 seed): SOICT 0,773 vs 0,789 ± 0,004 (≈ 4 SD) → nhân đôi ảnh xe tải VN giúp SOICT là có thật; xe tải 0,585 vs 0,620 ± 0,022 chỉ ≈ 1,6 SD.
- Seed 42 (model đang dùng trong UI) không phải seed tốt nhất cũng không tệ nhất; từ đây so cấu hình mới với **trung bình 3 seed** của T2.

### T2 + ghép (nhãn người gán + bù yolov8x trên 4.050 khung VN mới), 1 seed, 29/11
So với T2 trung bình 3 seed:
- Tăng rõ (> 2 SD): ngã tư xe máy 0,956 (0,903 ± 0,017), ngã tư ô tô 0,777 (0,761 ± 0,005), xe tải SOICT 0,697 (0,620 ± 0,022), camera VN 0,834 (0,803 ± 0,012), mAP tập ngoài 0,538 (0,489 ± 0,001). SOICT mAP50 0,794 (0,789 ± 0,004) ngang.
- **Giảm rõ: xe máy SOICT 0,829 (0,883 ± 0,001)**; test v10 0,744 (0,756 ± 0,005) hơi giảm.
- Chẩn đoán trên 300 ảnh SOICT test (conf 0,25): hộp xe máy dự đoán vẫn cùng quy ước (cao bằng ~1,0 lần hộp người gán, IoU trung vị 0,73 vs 0,75) nhưng **sót nhiều hơn** (2.403 vs 1.851 / 8.023 xe máy không có hộp IoU ≥ 0,3) → model kém tự tin với xe máy nhỏ SOICT.
- Nghi nguồn: 2.000 khung Đà Nẵng (camera thấp, xe máy to; preview thấy nhiều xe máy đang chạy không có nhãn). Đang chạy `t2_ghep_nocctv` (bỏ khung Đà Nẵng) để tách nguyên nhân.

### T2 + nhãn giả thuần yolov8x (ngưỡng 0,6, 2.841 khung), 1 seed, 29/11
So với T2 trung bình 3 seed:
- Ngã tư xe máy 0,940 (0,903 ± 0,017, ~2 SD), ngã tư ô tô 0,783 (0,761 ± 0,005), mAP tập ngoài 0,526 (0,489 ± 0,001), camera VN 0,820 (0,803 ± 0,012). SOICT mAP50 0,791, test v10 0,751, xe tải 0,634 ≈ T2.
- **Trái với dự đoán từ bước kiểm tra nhãn**, xe máy SOICT chỉ giảm nhẹ 0,877 (0,883 ± 0,001): nhiều khung SOICT bị loại vì không còn hộp nào (còn 563/878 ngày, 172/932 đêm), và phần lớn khung giữ lại là Đà Nẵng.
- CẢNH BÁO vòng tròn: ngã tư, Ấn Độ, camera VN và "mAP tập ngoài" đều chấm theo nhãn yolov8x — model học trực tiếp nhãn yolov8x được lợi ở chính các thước đo này. Phần tăng đáng tin hơn là cột nhãn người gán: SOICT/v10 không đổi, tức nhãn giả **không làm hại** dữ liệu người gán; lợi thật trên camera ngoài cần nhãn sửa tay để khẳng định.
- So với bản ghép: nhãn giả thuần giữ được xe máy SOICT (0,877 vs 0,829) nhưng xe tải thấp hơn (0,634 vs 0,697). Xe máy SOICT tụt ở bản ghép nhiều khả năng do nhãn người gán của khung mới (đang kiểm tra bằng `t2_ghep_nocctv`).

### T2 + ghép bỏ khung Đà Nẵng (`t2_ghep_nocctv`), 1 seed, 29/11
- Xe máy SOICT 0,895 (T2 0,883 ± 0,001; ghép đủ 0,829) → **nhãn người gán của khung Đà Nẵng là nguyên nhân làm tụt xe máy SOICT**.
- Thước đo nhãn người gán tốt nhất từ trước tới nay: SOICT mAP50 **0,803** (0,789 ± 0,004, ~3,5 SD), mAP50-95 0,432 (T2 0,422); xe tải 0,657 (+1,7 SD); test v10 0,754 ngang.
- Mất phần lợi ở thước đo camera ngoài: ngã tư xe máy 0,891, camera VN 0,807, mAP tập ngoài 0,494 ≈ T2 → phần tăng ở các cột này của bản ghép/nhãn giả đến từ khung Đà Nẵng.
- Ghép SOICT/VNv3 (nhãn người gán + bù) giúp thật trên SOICT; khung Đà Nẵng nhãn giả (không phải nhãn người gán) giúp camera ngoài mà không hại SOICT → chạy `t2_tron` = ghép SOICT/VNv3 + nhãn giả Đà Nẵng.

### T2 + trộn (ghép SOICT/VNv3 + nhãn giả Đà Nẵng, `t2_tron`), 1 seed, 29/11
- Nhãn người gán ≈ bản bỏ Đà Nẵng: SOICT 0,801, xe máy 0,880, xe tải 0,648, test v10 0,760.
- Thước đo camera ngoài chỉ ngang T2 (ngã tư xe máy 0,913, camera VN 0,798, mAP tập ngoài 0,488) — không giữ được phần tăng của `t2_pseudo` (0,940 / 0,820 / 0,526) dù dùng cùng khung Đà Nẵng nhãn giả.
  → Phần tăng ở `t2_pseudo` nhiều khả năng do khung SOICT nhãn giả dạy model "giống yolov8x" (đúng kiểu mốc chấm, vòng tròn) và/hoặc dao động seed (ngã tư SD 0,017); khung Đà Nẵng nhãn giả không có lợi đo được.

### Chọn cấu hình thắng mục 2: `t2_ghep_nocctv`
- Ưu tiên thước đo nhãn người gán vì các thước đo camera ngoài đang chấm bằng yolov8x (vòng tròn với nhãn giả). `t2_ghep_nocctv` cao nhất SOICT mAP50 (0,803) và mAP50-95 (0,432), xe máy SOICT 0,895, đạt tiêu chí xe tải ≥ 0,65 (0,657), Ấn Độ ô tô cao nhất (0,725); không dùng khung Đà Nẵng nên đơn giản hơn `t2_tron`.
- Kết luận về "chưng cất nhãn giả": **nhãn giả yolov8x thuần không cải thiện được thước đo nhãn người gán**; thứ giúp là thêm khung SOICT/VNv3 cùng camera với nhãn người gán gốc + bù hộp ô tô/xe buýt yolov8x bỏ sót. Đây là thêm dữ liệu cùng miền hơn là chưng cất.
- Tiếp theo trên cấu hình này: 50 epoch (`g_e50`), λ_rel 0,4 / 2,0 (`g_lam04`, `g_lam20`, 30 epoch để so cùng điều kiện), thêm seed 0.

### Cấu hình thắng train 50 epoch (`g_e50`, close_mosaic 10), 1 seed, 29/11
- So với cùng cấu hình 30 epoch (`t2_ghep_nocctv`): SOICT mAP50 0,810 (0,803), xe máy SOICT 0,900 (0,895), xe tải 0,674 (0,657), test v10 0,759 (0,754) — tăng nhẹ nhưng đều ở mọi cột nhãn người gán; mAP50-95 0,433 ≈ 0,432.
- Camera ngoài tăng rõ hơn: ngã tư xe máy 0,945 (0,891), ngã tư ô tô 0,806 (0,772, lần đầu vượt COCO 0,770), camera VN 0,830 (0,807), mAP tập ngoài 0,512 (0,494). Ấn Độ ô tô 0,717 ≈ 0,725.
- Với L2-SP, train lâu hơn KHÔNG làm quên thêm kiến thức COCO (ngược với lo ngại ban đầu): lực kéo về COCO giữ backbone, còn lr cosine kéo dài giúp hội tụ tốt hơn. best.pt ở epoch 48/50 (val mAP50 0,839), chưa bão hoà rõ.
- Chênh 30 → 50 epoch ở SOICT (+0,007) chỉ ~1,7 SD của T2 → cần thêm seed nếu muốn khẳng định; ở camera ngoài chênh lớn hơn (ngã tư +0,054 ≈ 3 SD).
