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
