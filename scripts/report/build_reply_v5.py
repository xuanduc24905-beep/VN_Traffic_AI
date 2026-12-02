#!/usr/bin/env python3
"""Sinh thu phan hoi phan bien cho ban v5 (so lay tu outputs/v5_scene_eval/paper_numbers.json).
Ra: docs/paper/PhanHoi_PhanBien_v5.md
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
N = json.loads((ROOT / "outputs/v5_scene_eval/paper_numbers.json").read_text())
M = N["models"]; SEL = N["selected"]; B = N["bootstrap"]; CC = N["clspw_control"]; FR = N["epochs"]["frcnn"]
f4 = lambda x: f"{x:.4f}".replace(".", ",")
def pt(x, sign=True):
    v = 100 * x; s = f"{abs(v):.2f}".replace(".", ",")
    return (("+" if v >= 0 else "−") if sign else ("" if v >= 0 else "−")) + s
ci = lambda c: f"[{pt(c[0])}; {pt(c[1])}]"
d = lambda s, k: B[s]["diffs"][k]
txt = f"""# Phản hồi phản biện — Bài báo SSRC, Nhóm 02 (bản cập nhật v5)

Kính gửi Ban chương trình và các người đánh giá,

Nhóm em cảm ơn hai người đánh giá đã góp ý. Theo gợi ý chia lại dữ liệu của Người đánh giá B và nhận xét về tập xác thực của
Người đánh giá C, nhóm em đã **chia lại dữ liệu theo khung cảnh camera và huấn luyện lại toàn bộ mô hình**, rồi viết lại bài theo
kết quả mới. Dưới đây là các thay đổi chính.

## 1. Chia lại dữ liệu (Người đánh giá B, C)

- **Chia theo khung cảnh camera thay vì theo video.** Video ngày và đêm của cùng một khung cảnh luôn nằm trong cùng một tập. Tập xác
  thực (cam_07 + cam_08 đêm) và tập kiểm thử không còn chung khung cảnh với tập huấn luyện; kiểm tra băm ảnh không tìm thấy cặp ảnh
  gần trùng nào giữa các tập.
- **Tập kiểm thử mở rộng** từ 2 lên 3 khung cảnh, có cả ban đêm: {M[SEL]['test']['n_images']:,} ảnh
  (thêm cam_04 ngày và cam_05 đêm).
- **Loại hai nguồn thiếu nhãn** theo ngưỡng đặt trước (tỉ lệ xe thiếu nhãn ước tính trên 15%): Vietnamese Vehicle v3 (36,5%) và
  Vehicle Vietnam-CanTho (18,5%).
- **Chọn mô hình bằng tập xác thực sạch** theo quy tắc ghi trong bài trước khi xem kết quả kiểm thử, khắc phục hạn chế "chọn cấu hình
  sau khi xem tập kiểm thử" của bản trước.
- Huấn luyện lại toàn bộ: 14 lượt YOLOv8s (kể cả 6 lượt đối chứng ba hạt giống) và Faster R-CNN {FR['epochs_run']} epoch.

## 2. Tính mới (Người đánh giá B)

Nhóm em bổ sung một câu hỏi thực tế: tinh chỉnh trên dữ liệu camera Việt Nam làm mô hình **quên một phần kiến thức COCO**. Bài so
sánh hai cách chống quên đơn giản, đo trên dữ liệu có nhãn người gán:
- **WiSE-FT** (trộn trọng số với COCO, không cần huấn luyện lại): tăng {pt(d('test', SEL + ' - v5sc_baseline')['point'], False)} điểm mAP@0,5
  trên tập kiểm thử {ci(d('test', SEL + ' - v5sc_baseline')['ci95'])}.
- **Trộn lại 2.000 ảnh COCO** khi huấn luyện: tăng {pt(d('aerial', 'v5sc_baseline_coco2k - v5sc_baseline')['point'], False)} điểm trên bộ ảnh
  ngoài miền VN Aerial {ci(d('aerial', 'v5sc_baseline_coco2k - v5sc_baseline')['ci95'])}.
- Mỗi cách cải thiện một phía; tinh chỉnh thêm làm tăng kết quả trong miền nhưng giảm ngoài miền. Phần Đóng góp và Thảo luận đã
  viết lại theo hướng này.

## 3. Kết quả chính thay đổi

| | Bản trước | Bản v5 |
|---|---|---|
| YOLOv8s cuối so với Faster R-CNN (mAP@0,5 kiểm thử) | 0,7950 so với 0,7916, ngang nhau | {f4(M[SEL]['test']['mAP50'])} so với {f4(M['frcnn']['test']['mAP50'])}, {pt(d('test', SEL + ' - frcnn')['point'])} điểm {ci(d('test', SEL + ' - frcnn')['ci95'])} |
| YOLOv8s-CW so với Faster R-CNN | — | {pt(d('test', 'v5sc_cw - frcnn')['point'])} điểm {ci(d('test', 'v5sc_cw - frcnn')['ci95'])}, ngang nhau |
| Trọng số lớp (TB 3 hạt giống) | dưới 0,2 điểm | {pt(CC['boot_test']['cw05_mean - cw0_mean']['point'])} điểm {ci(CC['boot_test']['cw05_mean - cw0_mean']['ci95'])}, dương ở cả 3 hạt giống |

Giá trị tuyệt đối thấp hơn bản trước, chủ yếu vì tập huấn luyện bị bớt dữ liệu (bỏ hai nguồn thiếu nhãn, chuyển một khung cảnh sang
tập kiểm thử); điều này được nêu rõ trong mục Thảo luận.

## 4. Huấn luyện một lần (Người đánh giá C)

Sáu lượt đối chứng cho thấy dao động giữa các hạt giống trên tập kiểm thử lên tới {pt(max(CC['cw0_test_mAP50'][2] + CC['cw05_test_mAP50'][2]) - min(CC['cw0_test_mAP50'][2] + CC['cw05_test_mAP50'][2]), False)} điểm, lớn
hơn nhiều so với trên tập xác thực. Bài nêu rõ chênh lệch dưới khoảng hai điểm giữa các cấu hình chạy một lần chưa đủ để xếp hạng,
và giữ kết luận ở mức bằng chứng sơ bộ.

Nhóm em xin cảm ơn.
"""
(ROOT / "docs/paper/PhanHoi_PhanBien_v5.md").write_text(txt, encoding="utf-8")
print("saved docs/paper/PhanHoi_PhanBien_v5.md")
