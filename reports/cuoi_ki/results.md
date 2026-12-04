# Cuối kì — bộ chia theo khung cảnh CK_scene

Train: S01, S06, S09 + v10 (+ COCO / nhân đôi xe tải / khung thêm tuỳ run). Val: S07 (cam_07 + cam_08 đêm). Test: S04 (cam_04 ngày + cam_05 đêm, cùng cây cầu) + S10 (cam_10 ngã tư). Chọn checkpoint và cấu hình theo VAL.

Cột từ "Ngã tư" trở đi: mốc / nhãn nháp yolov8x (thiên về COCO), chỉ tham khảo. VN Aerial: flycam, nhãn người gán.

| Model | Val mAP50 | Test mAP50 | Test mAP50-95 | Ngày | Đêm | cam_10 ngã tư | Xe máy | Ô tô | Xe buýt | Xe tải | VN Aerial | Ngã tư xe máy | Ngã tư ô tô | Ấn Độ ô tô | Camera VN | mAP tập ngoài |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| coco_yolov8s | – | – | – | – | – | – | – | – | – | – | – | 0.940 | 0.770 | 0.557 | 0.727 | – |
| cs_default | 0.805 | 0.618 | 0.355 | 0.632 | 0.565 | 0.661 | 0.751 | 0.627 | 0.471 | 0.622 | 0.324 | 0.661 | 0.322 | 0.158 | 0.164 | 0.174 |
| cs_recipe | 0.832 | 0.723 | 0.424 | 0.733 | 0.827 | 0.740 | 0.873 | 0.832 | 0.516 | 0.673 | 0.417 | 0.853 | 0.338 | 0.230 | 0.505 | 0.263 |
| cs_l2sp | 0.815 | 0.722 | 0.400 | 0.731 | 0.822 | 0.751 | 0.883 | 0.775 | 0.503 | 0.727 | 0.449 | 0.918 | 0.665 | 0.290 | 0.706 | 0.311 |
| cs_coco | 0.807 | 0.753 | 0.416 | 0.756 | 0.784 | 0.766 | 0.880 | 0.832 | 0.584 | 0.715 | 0.554 | 0.962 | 0.767 | 0.678 | 0.789 | 0.495 |
| cs_tx2 | 0.806 | 0.735 | 0.404 | 0.742 | 0.732 | 0.753 | 0.875 | 0.820 | 0.549 | 0.696 | 0.546 | 0.984 | 0.765 | 0.687 | 0.762 | 0.501 |
| cs_full | 0.819 | 0.777 | 0.437 | 0.782 | 0.821 | 0.788 | 0.888 | 0.855 | 0.585 | 0.782 | 0.558 | 0.978 | 0.742 | 0.713 | 0.765 | 0.494 |
| cs_full_s0 | 0.822 | 0.773 | 0.428 | 0.779 | 0.816 | 0.783 | 0.886 | 0.854 | 0.600 | 0.751 | 0.551 | 0.984 | 0.790 | 0.708 | 0.794 | 0.480 |
| cs_full_s1 | 0.827 | 0.762 | 0.424 | 0.769 | 0.784 | 0.779 | 0.889 | 0.846 | 0.601 | 0.714 | 0.556 | 0.956 | 0.777 | 0.732 | 0.782 | 0.492 |
| cs_full_soup | 0.819 | 0.769 | 0.423 | 0.774 | 0.795 | 0.781 | 0.886 | 0.853 | 0.606 | 0.731 | 0.563 | 0.973 | 0.795 | 0.755 | 0.798 | 0.483 |

## Độ dao động theo seed — cs_full (seed 42, 0, 1)

| Chỉ số | cs_full | cs_full_s0 | cs_full_s1 | Trung bình ± SD |
|---|---|---|---|---|
| Val mAP50 | 0.819 | 0.822 | 0.827 | 0.823 ± 0.004 |
| Test mAP50 | 0.777 | 0.773 | 0.762 | 0.771 ± 0.008 |
| Test mAP50-95 | 0.437 | 0.428 | 0.424 | 0.430 ± 0.007 |
| Ngày | 0.782 | 0.779 | 0.769 | 0.776 ± 0.007 |
| Đêm | 0.821 | 0.816 | 0.784 | 0.807 ± 0.020 |
| cam_10 ngã tư | 0.788 | 0.783 | 0.779 | 0.783 ± 0.004 |
| Xe máy | 0.888 | 0.886 | 0.889 | 0.888 ± 0.001 |
| Ô tô | 0.855 | 0.854 | 0.846 | 0.852 ± 0.005 |
| Xe buýt | 0.585 | 0.600 | 0.601 | 0.595 ± 0.009 |
| Xe tải | 0.782 | 0.751 | 0.714 | 0.749 ± 0.034 |
| VN Aerial | 0.558 | 0.551 | 0.556 | 0.555 ± 0.004 |
| Ngã tư xe máy | 0.978 | 0.984 | 0.956 | 0.973 ± 0.014 |
| Ngã tư ô tô | 0.742 | 0.790 | 0.777 | 0.770 ± 0.025 |
| Ấn Độ ô tô | 0.713 | 0.708 | 0.732 | 0.717 ± 0.013 |
| Camera VN | 0.765 | 0.794 | 0.782 | 0.780 ± 0.014 |
| mAP tập ngoài | 0.494 | 0.480 | 0.492 | 0.488 ± 0.008 |

## Nhận xét (viết tay, 04/12)

Mọi số đo cùng `scripts/evaluation/eval_cuoi_ki.py`. Các cấu hình ablation chỉ có 1 seed (42); riêng cs_full có 3 seed.

### Ablation (test mAP50)
- cs_default 0,618 → cs_recipe 0,723: tăng lớn nhất (+10,5 điểm) trên cùng dữ liệu. RECIPE đổi đồng thời imgsz 960 và tăng cường nên không tách được.
- + L2-SP (cs_l2sp 0,722): test trong miền không đổi; camera VN (nhãn nháp) 0,505 → 0,706, VN Aerial 0,417 → 0,449.
- + 5.000 COCO (cs_coco 0,753): +3,1 điểm test; VN Aerial 0,449 → 0,554 (nhãn người gán), Ấn Độ ô tô 0,290 → 0,678.
- + nhân đôi ảnh xe tải (cs_tx2 0,735): KHÔNG thấy lợi (−1,8 điểm, AP xe tải 0,715 → 0,696); chênh này nằm trong dao động seed.
- + khung SOICT thêm (cs_full, 3 seed 0,771 ± 0,008): hơn cs_tx2 +3,6, hơn cs_coco +1,8 điểm — mức sau chỉ ~2 SD, chưa chắc (cs_coco/cs_tx2 mới 1 seed).

### 3 seed và model soup
- cs_full: val 0,823 ± 0,004, test 0,771 ± 0,008; xe tải dao động lớn nhất (0,749 ± 0,034), đêm 0,807 ± 0,020.
- Soup (trung bình trọng số 3 seed): val 0,819 THẤP hơn cả 3 seed → theo quy tắc đặt trước, không chọn soup (test 0,769).
- Checkpoint cuối chọn theo val: cs_full_s1 (val 0,827), dù test của nó thấp nhất trong 3 seed (0,762). Báo cáo nên ghi trung bình ± SD.

### Giới hạn khi diễn giải
- Val (1 khung cảnh S07) chọn mô hình kém: val 0,805–0,832 trong khi test 0,618–0,777. Xét riêng val, cs_recipe (0,832) cao hơn mọi cấu hình cs_full; việc dùng cs_full dựa thêm trên VN Aerial và camera ngoài, không phải riêng val.
- Test chỉ có 2 khung cảnh (S04, S10); một số lựa chọn thiết kế (nhân đôi xe tải, khung thêm) trước đây được quyết định khi nhìn test V6split có cam_10.
- Ngã tư, Ấn Độ, camera VN, mAP tập ngoài chấm theo mốc/nhãn nháp yolov8x (thiên về COCO).
- So với bài SSRC: trên cùng 1.196 ảnh, WiSE α=0,7 của bài đạt 0,740 (pycocotools) so với 0,771 (Ultralytics) ở đây — khác công cụ chấm và khác dữ liệu train, chỉ để tham khảo.
