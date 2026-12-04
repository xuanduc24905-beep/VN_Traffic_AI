# Checkpoint bài báo SSRC v5 (bộ V5_scene)

Tải tại GitHub Release **`paper-ssrc-v5-weights`**: https://github.com/xuanduc24905-beep/VN_Traffic_AI/releases/tag/paper-ssrc-v5-weights

Tất cả mô hình trong bài v5 (`docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v5.pdf`). Số liệu: pycocotools, NMS đa nhãn, tối đa 300
hộp mỗi ảnh (`scripts/evaluation/v5_scene_eval.py`); tập kiểm thử V5_scene 2.196 ảnh; VN Aerial 635 ảnh. Mô hình cuối theo quy tắc
chọn trên tập xác thực: **`yolov8s_wise_v5sc_baseline_a0.7.pt`**.

| File | Vai trò | Xác thực mAP@0,5:0,95 | Kiểm thử mAP@0,5 | VN Aerial mAP@0,5 | MB | SHA-256 (12 ký tự đầu) |
|---|---|---|---|---|---|---|
| `fasterrcnn_r50fpn_v5_scene.pt` | Faster R-CNN R50-FPN, 30 epoch, tốt nhất epoch 5 | – | 0,7426 | 0,4312 | 165.8 | `a0cb76e8e3e7` |
| `yolov8s_v5sc_baseline.pt` | Cơ sở (Bảng II–VI) | 0,5534 | 0,7114 | 0,4422 | 22.5 | `e8f67b350ec8` |
| `yolov8s_v5sc_baseline_coco2k.pt` | Cơ sở + 2.000 ảnh COCO (chống quên) | 0,5499 | 0,7611 | 0,5530 | 22.5 | `3bbedd9d2dff` |
| `yolov8s_v5sc_ctrl_cw05_s0.pt` | Đối chứng trọng số lớp | 0,5555 | 0,7464 | 0,4232 | 22.5 | `5ed0403f8919` |
| `yolov8s_v5sc_ctrl_cw05_s1.pt` | Đối chứng trọng số lớp | 0,5526 | 0,7339 | 0,4254 | 22.5 | `c2ede965a16c` |
| `yolov8s_v5sc_ctrl_cw05_s2.pt` | Đối chứng trọng số lớp | 0,5543 | 0,7221 | 0,4223 | 22.5 | `4e35343606bb` |
| `yolov8s_v5sc_ctrl_cw0_s0.pt` | Đối chứng trọng số lớp | 0,5555 | 0,7416 | 0,4120 | 22.5 | `3d72b6d22765` |
| `yolov8s_v5sc_ctrl_cw0_s1.pt` | Đối chứng trọng số lớp | 0,5600 | 0,7263 | 0,4136 | 22.5 | `b3c97156130b` |
| `yolov8s_v5sc_ctrl_cw0_s2.pt` | Đối chứng trọng số lớp | 0,5580 | 0,7080 | 0,4132 | 22.5 | `46649c707f96` |
| `yolov8s_v5sc_cw.pt` | YOLOv8s-CW, cls_pw 0,5 | 0,5582 | 0,7431 | 0,4134 | 22.5 | `e51690b97dbb` |
| `yolov8s_v5sc_p4_imgsz1280.pt` | Cấu hình phụ / kết quả âm tính | 0,5590 | 0,6616 | 0,3948 | 22.6 | `653b5ef0eb73` |
| `yolov8s_v5sc_p4_scale.pt` | Cấu hình phụ / kết quả âm tính | 0,5539 | 0,7289 | 0,4271 | 22.5 | `32a5bc460d88` |
| `yolov8s_v5sc_r_p2.pt` | Cấu hình phụ / kết quả âm tính | 0,5344 | 0,6725 | 0,3486 | 21.8 | `08b2e9a488c1` |
| `yolov8s_v5sc_r_progressive.pt` | Cấu hình phụ / kết quả âm tính | 0,5466 | 0,7237 | 0,3610 | 22.6 | `a692545c5921` |
| `yolov8s_v5sc_r_progressive_s1.pt` | r_progressive giai đoạn 1 (960) | 0,5527 | 0,7292 | 0,4276 | 22.5 | `79b65392e0a7` |
| `yolov8s_wise_v5sc_baseline_a0.3.pt` | WiSE-FT | 0,5333 | 0,7584 | 0,4580 | 22.6 | `e105e3063aa9` |
| `yolov8s_wise_v5sc_baseline_a0.5.pt` | WiSE-FT | 0,5575 | 0,7764 | 0,4413 | 22.6 | `86c0be24c597` |
| `yolov8s_wise_v5sc_baseline_a0.7.pt` | **Mô hình cuối, chọn theo tập xác thực** (WiSE-FT α 0,7) | 0,5628 | 0,7721 | 0,4355 | 22.6 | `e8981dda9fde` |
| `yolov8s_wise_v5sc_cw_a0.3.pt` | WiSE-FT | 0,5240 | 0,7546 | 0,4573 | 22.6 | `ddece9f581c6` |
| `yolov8s_wise_v5sc_cw_a0.5.pt` | WiSE-FT | 0,5513 | 0,7806 | 0,4337 | 22.6 | `430c66f79fc4` |
| `yolov8s_wise_v5sc_cw_a0.7.pt` | WiSE-FT | 0,5615 | 0,7817 | 0,4223 | 22.6 | `dc2c3c75b74d` |

`p4_imgsz1280` và `r_progressive` được chấm ở ảnh 1.280, các mô hình khác ở 960. Danh sách SHA-256 đầy đủ: `SHA256SUMS.txt` trong Release
(kiểm tra bằng `sha256sum -c SHA256SUMS.txt`).

## Dựng lại dữ liệu kiểm thử

```bash
python3 scripts/data_prep/build_v5_scene.py
```

Cần `data/merged_v5plus` và `data/vn_vehicles_aerial` (đều có trong git). Script tạo `data/data_v5_scene.yaml` (train / val / test)
và `data/data_vn_aerial_all.yaml` (VN Aerial 635 ảnh, chỉ dùng split `test`). Bản trộn COCO chỉ dựng được khi có
`data/merged_v6split_coco`, chỉ cần khi train lại.

## Dùng thử

YOLOv8s (Ultralytics 8.4.126):

```python
from ultralytics import YOLO
m = YOLO("yolov8s_wise_v5sc_baseline_a0.7.pt")
m.val(data="data/data_v5_scene.yaml", split="test", imgsz=960, conf=0.001, iou=0.7, half=True)   # mAP theo Ultralytics
m.predict("anh_hoac_video.mp4", imgsz=960, conf=0.25)                                            # dùng thực tế
```

Faster R-CNN (PyTorch 2.7.1, TorchVision 0.22.1):

```python
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
ck = torch.load("fasterrcnn_r50fpn_v5_scene.pt", map_location="cpu", weights_only=False)
m = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=800, max_size=1333,
                            box_score_thresh=0.001, box_detections_per_img=300, box_nms_thresh=0.5)
m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 5)  # 4 lớp + nền
m.load_state_dict(ck["model"]); m.eval()
```

Chấm lại toàn bộ như trong bài: đặt các file về đúng chỗ (`runs/detect/<tên>/weights/best.pt`, `weights/wise_v5sc/<tên>.pt`,
`weights/trained/frcnn_v5_scene/best.pt`, theo tên file bỏ tiền tố `yolov8s_` / `wise_`), tạo file `DONE` trong mỗi thư mục
`runs/detect/v5sc_*`, rồi chạy `python scripts/evaluation/v5_scene_eval.py ultra frcnn coco select boot`.
