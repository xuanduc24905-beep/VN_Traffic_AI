# Bản nháp mục III–IV cho bài v5 (V5_scene)

Soạn ngày 01/12/2026, trước khi có kết quả. Chỗ `[…]` sẽ điền số sau khi chấm. Văn bản này thay mục III và bổ sung mục IV của bản v4.

---

## III. DỮ LIỆU

### A. Nguồn dữ liệu và lược đồ nhãn bốn lớp

Bộ V5_scene dùng ba nguồn công khai theo giấy phép CC BY 4.0 trên Roboflow Universe: SOICT 2024 (camera ban ngày, TP.HCM), SOICT Night (camera ban đêm, TP.HCM) và Vietnam Vehicles v10 (Bảng I). Nhãn của mọi nguồn được quy đổi về bốn lớp: xe máy (motorcycle, hộp bao cả người lái), ô tô con (car), xe buýt (bus) và xe tải (truck, gồm cả container). Lớp duy nhất nằm ngoài bốn lớp là xe ba gác của Vietnam Vehicles v10; lớp này bị loại bỏ thay vì gộp sang lớp gần nhất, và 420 ảnh không còn hộp nào sau khi loại bị bỏ khỏi bộ dữ liệu.

Bản trước của bài dùng thêm hai nguồn, Vehicle Vietnam-CanTho (725 ảnh) và Vietnamese Vehicle v3 (310 ảnh). Trước khi huấn luyện lại, chúng tôi ước lượng tỉ lệ xe thiếu nhãn của từng nguồn: YOLOv8x (ảnh 1.280, ngưỡng tin cậy 0,4) đề xuất các xe không trùng hộp nhãn nào (IoU < 0,3), rồi chia số đề xuất cho số hộp có nhãn. Tỉ lệ này là 36,5% ở Vietnamese Vehicle v3 và 18,5% ở Vehicle Vietnam-CanTho, so với 9,4% ở SOICT 2024, 2,6% ở SOICT Night và khoảng 2,8% ở Vietnam Vehicles v10; xem bằng mắt các ảnh có nhiều đề xuất nhất xác nhận nhiều xe nhìn rõ không có nhãn. Chúng tôi đặt trước ngưỡng 15% và loại hai nguồn vượt ngưỡng. Tỉ lệ của SOICT Night có thể thấp hơn thực tế vì YOLOv8x phát hiện kém ban đêm.

Tổng cộng V5_scene có 9.168 ảnh và 81.969 hộp giới hạn. Kiểm tra toàn vẹn nhãn tìm thấy 11 hộp trùng lặp hoàn toàn (3 ở tập huấn luyện, 8 ở tập kiểm thử); Ultralytics tự loại các hộp này, còn pycocotools vẫn tính. Theo cách phân nhóm kích thước của COCO [19], 14,8% số hộp thuộc nhóm nhỏ, 67,4% nhóm vừa và 17,8% nhóm lớn, nhưng phân bố khác nhau giữa các tập: tập huấn luyện có 49,8% hộp lớn (chủ yếu từ ảnh snapshot của Vietnam Vehicles v10) và 8,5% hộp nhỏ, còn tập kiểm thử có 7,5% hộp lớn và 15,9% hộp nhỏ.

**Bảng I (mới).** Thành phần V5_scene theo camera (ảnh; số hộp xe máy / ô tô / xe buýt / xe tải)

| Tập | Camera (khung cảnh) | Ảnh | Xe máy | Ô tô | Xe buýt | Xe tải |
|---|---|---|---|---|---|---|
| Huấn luyện | SOICT 2024 cam_01, cam_02 (S01) | 471 | 1.315 | 1.252 | 497 | 1.349 |
| | SOICT 2024 cam_06 (S06) | 200 | 1.107 | 214 | 61 | 463 |
| | SOICT Night cam_03 (S01, đêm) | 597 | 738 | 2.140 | 691 | 708 |
| | Vietnam Vehicles v10 (44 điểm quay) | 4.404 | 3.336 | 265 | 253 | 1.859 |
| | **Tổng huấn luyện** | **5.672** | 6.496 | 3.871 | 1.502 | 4.379 |
| Xác thực | SOICT 2024 cam_07 + SOICT Night cam_08 (S07, ngày + đêm) | 1.300 | 9.151 | 2.040 | 504 | 1.992 |
| Kiểm thử | SOICT 2024 cam_09 (S09) | 1.000 | 28.385 | 5.873 | 580 | 17 |
| | SOICT 2024 cam_10 (S10) | 500 | 11.422 | 2.158 | 176 | 835 |
| | SOICT 2024 cam_04 (S04, ngày) | 208 | 1.610 | 109 | 18 | 28 |
| | SOICT Night cam_05 (S04, đêm) | 488 | 714 | 52 | 0 | 57 |
| | **Tổng kiểm thử** | **2.196** | 42.131 | 8.192 | 774 | 937 |
| Ngoài miền | VN Aerial (8 đoạn video, góc nhìn trên cao) | 635 | 2.422 | 3.001 | 177 | 1.268 |

Ghi chú: hai dòng S01 cộng từ số liệu từng camera (cam_01: 888/483/144/1.053; cam_02: 427/769/353/296).

### B. Chia tập theo khung cảnh camera

Chia theo video chưa đủ: hai video khác nhau vẫn có thể quay cùng một khung cảnh. So trực quan khung hình của từng camera SOICT cho thấy ba camera đêm quay cùng khung cảnh với camera ngày: cam_03 với cam_01 và cam_02, cam_05 với cam_04, cam_08 với cam_07. Chúng tôi gộp mọi camera cùng khung cảnh thành một nhóm (S01, S04, S06, S07, S09, S10) và gán **cả nhóm** vào đúng một tập: S01 và S06 cho huấn luyện, S07 cho xác thực, S04, S09 và S10 cho kiểm thử (Bảng I). Toàn bộ Vietnam Vehicles v10 nằm trong tập huấn luyện vì ảnh trong cùng một điểm quay có cùng nền và cả cùng xe (178 biển số xuất hiện ở nhiều tập con gốc của bộ này).

Như vậy tập xác thực không còn chung khung cảnh với tập huấn luyện, khác với bản trước (khi toàn bộ 1.466 ảnh xác thực đều chung khung cảnh), và có thể dùng để chọn mô hình. Tập kiểm thử gồm ba khung cảnh mới, có cả ban ngày (S09, S10, S04) và ban đêm (S04); điều kiện ban đêm có trong tập huấn luyện qua camera cam_03 nhưng ở khung cảnh khác. Kiểm tra băm ảnh (dHash 256 bit) không tìm thấy cặp ảnh nào giữa các tập có khoảng cách Hamming ≤ 20; khoảng cách nhỏ nhất là 59 giữa xác thực và huấn luyện, 43 giữa kiểm thử và huấn luyện.

Chúng tôi dùng các khung hình do bộ dữ liệu gốc cung cấp. Theo số thứ tự khung trong tên tệp, các camera ngày cam_01, cam_02, cam_04 và cam_06 được lấy cứ 5 khung một khung, còn cam_07, cam_09 và cam_10 giữ mọi khung liên tiếp; các camera đêm phần lớn cách nhau 1–2 khung nhưng không đều.

Để đo khả năng tổng quát hóa ngoài miền, chúng tôi gộp hai phần của bộ VN Aerial (486 + 149 ảnh) thành một tập kiểm thử 635 ảnh chụp từ góc nhìn trên cao; so khớp MD5 xác nhận không có ảnh nào trùng với V5_scene. VN Aerial gồm 8 đoạn video, 7 đoạn quay liên tiếp trong khoảng 30 phút cùng một buổi sáng, nên không chia được thành phần huấn luyện mà không trùng khung cảnh; bộ này chỉ dùng để đánh giá.

---

## IV. PHƯƠNG PHÁP (phần bổ sung)

### Huấn luyện lại

Mọi cấu hình YOLO được huấn luyện lại trên V5_scene với **đúng** siêu tham số của bản trước (Bảng II); chỉ dữ liệu thay đổi, và các cấu hình khởi tạo ấm nay khởi tạo từ mô hình cơ sở mới. Mọi lượt YOLO dùng PyTorch 2.7.1 và Ultralytics 8.4.126, cùng môi trường với phép đánh giá. Faster R-CNN được huấn luyện 30 epoch (bản trước 8 epoch, điểm lưu tốt nhất rơi vào epoch cuối) để chắc chắn hội tụ; các thiết lập khác giữ nguyên.

### Chống quên kiến thức COCO

Tinh chỉnh trên dữ liệu camera Việt Nam có thể làm mô hình quên một phần kiến thức học từ COCO, nên kém hơn trên ảnh khác kiểu dữ liệu huấn luyện. Chúng tôi thử hai cách đơn giản:

1. **Trộn lại ảnh COCO (replay).** Huấn luyện mô hình cơ sở với đúng công thức nhưng thêm 2.000 ảnh COCO train2017 có xe vào tập huấn luyện (chọn ngẫu nhiên với hạt giống 42 từ 5.000 ảnh có nhiều xe máy, ô tô, xe buýt), tức khoảng 26% số ảnh huấn luyện. Nhãn COCO được đổi theo quy ước của chúng tôi: hộp xe máy gộp với hộp người lái (dùng nhãn person gốc của COCO); xe tải COCO gộp cả xe bán tải nên không dùng làm nhãn mà tô xám vùng đó. Tập xác thực và kiểm thử giữ nguyên.
2. **Trộn trọng số (WiSE-FT [ref]).** Không huấn luyện lại; thay trọng số backbone (lớp 0–9) bằng w = α·w_tinh_chỉnh + (1 − α)·w_COCO với α ∈ {0,3; 0,5; 0,7}, giữ nguyên neck và đầu phát hiện bốn lớp, rồi tính lại thống kê BatchNorm của các lớp được trộn trên 256 ảnh huấn luyện. Áp dụng cho mô hình cơ sở và YOLOv8s-CW.

### Quy tắc chọn mô hình (đặt trước khi xem kết quả)

Mô hình YOLO cuối là cấu hình có mAP@0,5:0,95 cao nhất trên **tập xác thực** (chỉ số fitness của Ultralytics), trong các ứng viên: cơ sở, YOLOv8s-CW, cơ sở + COCO, các bản WiSE-FT và các cấu hình p4_scale, r_p2, r_progressive, p4_imgsz1280. Hệ số α của WiSE-FT cũng được chọn theo cách này. Các lượt đối chứng cls_pw chỉ dùng cho thí nghiệm trọng số lớp. Tập kiểm thử và VN Aerial chỉ dùng để báo cáo.

### Chỉ số đánh giá (thay đổi)

Báo cáo trên ba tập: kiểm thử V5_scene (2.196 ảnh), tách thêm ba nhóm con (S09 + S10 ban ngày; S04 ban ngày; S04 ban đêm), và VN Aerial (635 ảnh). Nhóm S04 ban đêm không có xe buýt nên mAP của nhóm này tính trên ba lớp. Các thiết lập khác giữ như bản trước (pycocotools, tối đa 300 hộp, NMS đa nhãn, bootstrap 1.000 lần, khoảng phân vị 95%).
