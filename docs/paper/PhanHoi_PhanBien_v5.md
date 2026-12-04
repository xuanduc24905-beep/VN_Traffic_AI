# Phản hồi phản biện — Bài báo SSRC, Nhóm 02 (bản cập nhật v5)

Kính gửi Ban chương trình và các người đánh giá,

Nhóm em cảm ơn hai người đánh giá đã góp ý. Theo gợi ý chia lại dữ liệu của Người đánh giá B và nhận xét về tập xác thực của
Người đánh giá C, nhóm em đã **chia lại dữ liệu theo khung cảnh camera và huấn luyện lại toàn bộ mô hình**, rồi viết lại bài theo
kết quả mới. Dưới đây là các thay đổi chính.

## 1. Chia lại dữ liệu (Người đánh giá B, C)

- **Chia theo khung cảnh camera thay vì theo video.** Video ngày và đêm của cùng một khung cảnh luôn nằm trong cùng một tập. Tập xác
  thực (cam_07 + cam_08 đêm) và tập kiểm thử không còn chung khung cảnh với tập huấn luyện; kiểm tra băm ảnh không tìm thấy cặp ảnh
  gần trùng nào giữa các tập.
- **Tập kiểm thử mở rộng** từ 2 lên 3 khung cảnh, có cả ban đêm: 2,196 ảnh
  (thêm cam_04 ngày và cam_05 đêm).
- **Loại hai nguồn thiếu nhãn** theo ngưỡng đặt trước (tỉ lệ xe thiếu nhãn ước tính trên 15%): Vietnamese Vehicle v3 (36,5%) và
  Vehicle Vietnam-CanTho (18,5%).
- **Chọn mô hình bằng tập xác thực sạch** theo quy tắc ghi trong bài trước khi xem kết quả kiểm thử, khắc phục hạn chế "chọn cấu hình
  sau khi xem tập kiểm thử" của bản trước.
- Huấn luyện lại toàn bộ: 14 lượt YOLOv8s (kể cả 6 lượt đối chứng ba hạt giống) và Faster R-CNN 30 epoch.

## 2. Tính mới (Người đánh giá B)

Nhóm em bổ sung một câu hỏi thực tế: tinh chỉnh trên dữ liệu camera Việt Nam làm mô hình **quên một phần kiến thức COCO**. Bài so
sánh hai cách chống quên đơn giản, đo trên dữ liệu có nhãn người gán:
- **WiSE-FT** (trộn trọng số với COCO, không cần huấn luyện lại): tăng 6,07 điểm mAP@0,5
  trên tập kiểm thử [+5,43; +6,75].
- **Trộn lại 2.000 ảnh COCO** khi huấn luyện: tăng 11,08 điểm trên bộ ảnh
  ngoài miền VN Aerial [+9,56; +12,60].
- Mỗi cách cải thiện một phía; tinh chỉnh thêm làm tăng kết quả trong miền nhưng giảm ngoài miền. Phần Đóng góp và Thảo luận đã
  viết lại theo hướng này.

## 3. Kết quả chính thay đổi

| | Bản trước | Bản v5 |
|---|---|---|
| YOLOv8s cuối so với Faster R-CNN (mAP@0,5 kiểm thử) | 0,7950 so với 0,7916, ngang nhau | 0,7721 so với 0,7426, +2,95 điểm [+2,10; +3,91] |
| YOLOv8s-CW so với Faster R-CNN | — | +0,05 điểm [−0,84; +1,03], ngang nhau |
| Trọng số lớp (TB 3 hạt giống) | dưới 0,2 điểm | +0,89 điểm [+0,69; +1,03], dương ở cả 3 hạt giống |

Giá trị tuyệt đối thấp hơn bản trước, chủ yếu vì tập huấn luyện bị bớt dữ liệu (bỏ hai nguồn thiếu nhãn, chuyển một khung cảnh sang
tập kiểm thử); điều này được nêu rõ trong mục Thảo luận. Mức hơn 2,95 điểm so với Faster R-CNN
mới đo trên một lượt huấn luyện của mỗi mô hình và tương đương dao động giữa các hạt giống (mục 4), nên bài trình bày đây là bằng
chứng sơ bộ, cần lặp lại với nhiều hạt giống để khẳng định.

## 4. Huấn luyện một lần (Người đánh giá C)

Sáu lượt đối chứng cho thấy dao động giữa các hạt giống trên tập kiểm thử lên tới 3,84 điểm, lớn
hơn nhiều so với trên tập xác thực; hiệu số giữa hai lượt chạy đơn lẻ có độ lệch chuẩn khoảng 2,38 điểm.
Vì vậy bài nêu rõ các chênh lệch cỡ vài điểm giữa những cấu hình chỉ chạy một lần, kể cả giữa mô hình được chọn và Faster R-CNN,
chưa đủ để xếp hạng chắc chắn, và giữ kết luận ở mức bằng chứng sơ bộ.

## 5. Hạn chế mới phát hiện về dữ liệu

Khi soát lại dữ liệu, nhóm em thấy bản SOICT Night trên Roboflow chỉ có ảnh đã tăng cường (độ sáng ±20%, xoay ±10° theo hộp nhãn).
Mỗi khung hình chỉ được giữ một bản nên không có ảnh trùng giữa các tập, nhưng ảnh ban đêm có thể là bản đã biến đổi. Bài đã ghi
điểm này trong mục Thảo luận (điểm 6); kết quả ban đêm ở khung cảnh S04 cần được kiểm tra lại với ảnh gốc.

Nhóm em xin cảm ơn.
