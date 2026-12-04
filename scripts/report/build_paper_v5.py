#!/usr/bin/env python3
"""Dung bai bao SSRC ban v5 (V5_scene) tu ban v4: giu dinh dang (style, bang mau, Hinh 1, cong thuc (1), chu thich chan trang),
viet lai noi dung; MOI con so lay tu outputs/v5_scene_eval/paper_numbers.json (scripts/evaluation/v5_scene_paper_numbers.py).
Chay: python scripts/report/build_paper_v5.py  -> docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v5.docx
"""
import copy
import json
import re
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Emu
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v4.docx"
DST = ROOT / "docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v5.docx"
N = json.loads((ROOT / "outputs/v5_scene_eval/paper_numbers.json").read_text())
MAN = json.loads((ROOT / "data/merged_v5_scene/manifest.json").read_text())
M = N["models"]
SEL = N["selected"]


# ---------------- dinh dang so kieu Viet Nam ----------------
def f4(x): return f"{x:.4f}".replace(".", ",")
def f3(x): return f"{x:.3f}".replace(".", ",")
def f2(x): return f"{x:.2f}".replace(".", ",")
def f1(x): return f"{x:.1f}".replace(".", ",")
def th(n): return f"{int(n):,}".replace(",", ".")
def pt(x, sign=True):
    v = 100 * x
    s = f"{abs(v):.2f}".replace(".", ",")
    return (("+" if v >= 0 else "−") if sign else ("" if v >= 0 else "−")) + s
def ci(c): return f"[{pt(c[0])}; {pt(c[1])}]"
def pte(x, sign=True): return pt(x, sign).replace(",", ".").replace("−", "-")
def cie(c): return f"[{pte(c[0])}, {pte(c[1])}]"
def pct(a, b): return f1(100 * a / b) + "%"


def m(name, s="test", k="mAP50"): return M[name][s][k]
def boot(s, key): return N["bootstrap"][s]["diffs"][key]


CC = N["clspw_control"]
EP = N["epochs"]
FR = EP["frcnn"]
CW = N["class_weights_clspw05"]
TC = N["train_box_counts"]
ERR = N["error_analysis"]
st = MAN["v5_scene"]
TEST_N, TEST_GT = M[SEL]["test"]["n_images"], M[SEL]["test"]["n_gt"]
AER_N = M[SEL]["aerial"]["n_images"]
bsel_fr = boot("test", f"{SEL} - frcnn"); asel_fr = boot("aerial", f"{SEL} - frcnn")
bsel_b = boot("test", f"{SEL} - v5sc_baseline"); asel_b = boot("aerial", f"{SEL} - v5sc_baseline")
bcw_b = boot("test", "v5sc_cw - v5sc_baseline"); acw_b = boot("aerial", "v5sc_cw - v5sc_baseline")
bcoco = boot("test", "v5sc_baseline_coco2k - v5sc_baseline"); acoco = boot("aerial", "v5sc_baseline_coco2k - v5sc_baseline")
bcw_fr = boot("test", "v5sc_cw - frcnn"); bb_fr = boot("test", "v5sc_baseline - frcnn"); ab_fr = boot("aerial", "v5sc_baseline - frcnn")
bwise_cw = boot("test", "wise_v5sc_cw_a0.7 - v5sc_cw")
b_ctrl = CC["boot_test"]; a_ctrl = CC["boot_aerial"]
cw0_t, cw05_t = CC["cw0_test_mAP50"], CC["cw05_test_mAP50"]
seed_d = CC["per_seed_test_diff_cw05_minus_cw0"]
assert SEL == "wise_v5sc_baseline_a0.7", SEL  # van ban duoi day viet cho mo hinh duoc chon nay
pc = ERR["per_class"]
ps = ERR["per_size"]
cm = ERR["confusion_matrix"]["matrix"]
def rec(sz, c): return ps[sz]["tp"][c] / max(ps[sz]["tp"][c] + ps[sz]["fn"][c], 1)
pairs = {"cb": cm[1][2] + cm[2][1], "ct": cm[1][3] + cm[3][1], "bt": cm[2][3] + cm[3][2],
         "mo": sum(cm[0][j] for j in (1, 2, 3)) + sum(cm[i][0] for i in (1, 2, 3))}
ctrl_sd_test = (cw0_t[1], cw05_t[1]); ctrl_sd_val = (CC["cw0_val_mAP50_95"][1], CC["cw05_val_mAP50_95"][1])
TRAIN_BOX = sum(TC.values())
seed_rng = max(cw0_t[2] + cw05_t[2]) - min(cw0_t[2] + cw05_t[2])   # chenh lech lon nhat giua 6 luot doi chung (test)
pair_sd = 2 ** 0.5 * max(ctrl_sd_test)                            # do lech chuan cua hieu so hai luot chay don le
FR_GPU = "15 epoch đầu" if False else None

# ---------------- noi dung ----------------
ABS_EN = (
    "Vietnamese traffic data come from many cameras, and frames from the same video or from the same camera scene are nearly "
    "identical, so the evaluation of vehicle detectors can easily be optimistic. This paper compares the one-stage detector YOLOv8s "
    "(11.1 million parameters) with the two-stage detector Faster R-CNN ResNet50-FPN (41.4 million parameters) on V5_scene, a set of "
    f"{(st['train']['images'] + st['val']['images'] + st['test']['images']):,} images with four classes built from three public "
    "sources and split by camera scene: day and night videos of the same scene are kept in one split, so the validation set and the "
    f"{TEST_N:,}-image test set (three scenes, day and night) share no scene with training. Two sources with an estimated missing-label "
    "rate above 15% were removed before training. All models are trained on the same training set, evaluated with the same tool "
    "(pycocotools, multi-label non-maximum suppression, up to 300 boxes per image), and the final YOLOv8s model is chosen on the "
    "validation set with a rule fixed before seeing test results. Because fine-tuning on Vietnamese camera data can erode knowledge "
    "learned from COCO, we also test two simple remedies: replaying 2,000 COCO images during training and WiSE-FT weight "
    "interpolation with the COCO weights, which needs no retraining. The selected model, YOLOv8s with WiSE-FT, reaches an mAP@0.5 "
    f"of {m(SEL):.4f} on the test set versus {m('frcnn'):.4f} for Faster R-CNN (difference {pte(bsel_fr['point'])} points, bootstrap 95% "
    f"CI {cie(bsel_fr['ci95'])}), with about 6.4 times lower latency. WiSE-FT adds {pte(bsel_b['point'], False)} points over the fine-tuned "
    f"baseline, and COCO replay adds {pte(acoco['point'], False)} points on the out-of-domain aerial-view set VN Aerial; neither method is "
    f"best on both. Class weighting gives a small but consistent gain ({pte(b_ctrl['cw05_mean - cw0_mean']['point'])} points over three "
    f"seeds), smaller than the variation between seeds (standard deviation up to {pte(max(ctrl_sd_test), False)} points). Most "
    f"configurations, including both detectors, were trained once, and runs differing only in seed vary by up to "
    f"{pte(seed_rng, False)} points on the test set, so the {pte(bsel_fr['point'], False)}-point lead is preliminary evidence rather "
    "than a confirmed ranking.")
TT_VI = (
    "Dữ liệu phương tiện giao thông Việt Nam đến từ nhiều camera, và các khung hình cùng video hoặc cùng khung cảnh camera gần như "
    "giống hệt nhau, nên việc đánh giá mô hình phát hiện dễ lạc quan. Bài báo so sánh bộ phát hiện một giai đoạn YOLOv8s (11,1 triệu "
    "tham số) với bộ phát hiện hai giai đoạn Faster R-CNN ResNet50-FPN (41,4 triệu tham số) trên bộ V5_scene gồm "
    f"{th(st['train']['images'] + st['val']['images'] + st['test']['images'])} ảnh bốn lớp từ ba nguồn công khai, chia tập theo khung "
    "cảnh camera: video ngày và đêm của cùng một khung cảnh luôn nằm trong cùng một tập, nên tập xác thực và tập kiểm thử "
    f"{th(TEST_N)} ảnh (ba khung cảnh, cả ngày lẫn đêm) không chung khung cảnh với tập huấn luyện. Hai nguồn có tỷ lệ xe thiếu nhãn "
    "ước tính trên 15% bị loại trước khi huấn luyện. Mọi mô hình được huấn luyện trên cùng tập huấn luyện, đánh giá bằng cùng công cụ "
    "(pycocotools, NMS đa nhãn, tối đa 300 hộp mỗi ảnh), và mô hình YOLOv8s cuối được chọn trên tập xác thực theo quy tắc đặt trước "
    "khi xem kết quả kiểm thử. Vì tinh chỉnh trên dữ liệu camera Việt Nam có thể làm mô hình quên kiến thức học từ COCO, chúng tôi thử "
    "thêm hai cách đơn giản: trộn lại 2.000 ảnh COCO khi huấn luyện và trộn trọng số WiSE-FT với trọng số COCO, không cần huấn luyện "
    f"lại. Mô hình được chọn, YOLOv8s với WiSE-FT, đạt mAP@0,5 là {f4(m(SEL))} trên tập kiểm thử, so với {f4(m('frcnn'))} của Faster "
    f"R-CNN (hiệu số {pt(bsel_fr['point'])} điểm, khoảng tin cậy 95% bootstrap {ci(bsel_fr['ci95'])}), với độ trễ thấp hơn khoảng "
    f"6,4 lần. WiSE-FT tăng {pt(bsel_b['point'], False)} điểm so với mô hình tinh chỉnh cơ sở, còn trộn lại ảnh COCO tăng "
    f"{pt(acoco['point'], False)} điểm trên bộ ảnh góc nhìn trên cao VN Aerial (ngoài miền); không cách nào tốt nhất ở cả hai. Trọng số lớp "
    f"cho mức tăng nhỏ nhưng nhất quán ({pt(b_ctrl['cw05_mean - cw0_mean']['point'])} điểm qua ba hạt giống), nhỏ hơn dao động giữa "
    f"các hạt giống (độ lệch chuẩn tới {pt(max(ctrl_sd_test), False)} điểm). Phần lớn cấu hình, kể cả hai bộ phát hiện, chỉ được "
    f"huấn luyện một lần, trong khi các lượt chỉ khác hạt giống chênh nhau tới {pt(seed_rng, False)} điểm trên tập kiểm thử, nên mức "
    f"hơn {pt(bsel_fr['point'], False)} điểm là bằng chứng sơ bộ chứ chưa phải thứ hạng đã được khẳng định.")
IDX_EN = ("Object detection, YOLOv8, Faster R-CNN, data leakage, vehicle detection, out-of-domain evaluation, catastrophic "
          "forgetting, class imbalance.")
IDX_VI = ("Phát hiện đối tượng; YOLOv8; Faster R-CNN; rò rỉ dữ liệu; phương tiện giao thông; đánh giá ngoài miền; quên kiến thức; "
          "mất cân bằng lớp.")

INTRO1 = ("Hệ thống camera giám sát giao thông tại các đô thị Việt Nam tạo ra lượng lớn hình ảnh có thể dùng để thống kê cơ cấu "
          "phương tiện, hỗ trợ quy hoạch và điều phối tín hiệu. Bài toán cốt lõi là phát hiện đối tượng đa lớp: xác định đồng thời vị trí "
          "và nhãn lớp của từng phương tiện trong khung hình. Các bộ phát hiện dựa trên mạng nơ-ron tích chập như YOLO [1] và Faster "
          "R-CNN [2] thực hiện được cả hai yêu cầu này.")
INTRO2 = ("Dữ liệu giao thông Việt Nam có bốn đặc điểm gây khó cho việc đánh giá. Thứ nhất, dữ liệu công khai (chủ yếu trên Roboflow "
          "Universe) đến từ nhiều camera với quy ước nhãn khác nhau, và một số bộ thiếu nhãn nhiều. Thứ hai, các khung hình lấy từ cùng "
          "một video gần như giống hệt nhau; chia theo video vẫn chưa đủ, vì video ngày và đêm của cùng một camera có cùng nền và góc "
          "quay. Thứ ba, phân bố lớp rất lệch: xe máy chiếm phần lớn số hộp giới hạn, nên độ chính xác trung bình trên các lớp (mean "
          "Average Precision, mAP) dễ che khuất chất lượng của các lớp thiểu số. Thứ tư, mô hình tinh chỉnh từ trọng số COCO trên dữ "
          "liệu camera Việt Nam có thể quên một phần kiến thức gốc và kém hơn trên ảnh khác kiểu dữ liệu huấn luyện.")
INTRO3 = ("Khoảng trống. Các công trình trên dữ liệu Việt Nam mà chúng tôi tiếp cận được tập trung vào xây dựng bộ dữ liệu hoặc ứng "
          "dụng đếm, theo vết. Trinh và Nguyen [3] xây dựng bộ UIT-VinaDeveS22 từ sáu video camera, tách tập kiểm thử theo video có "
          "khung cảnh khác hẳn tập huấn luyện nhưng lấy tập xác thực từ cùng video với tập huấn luyện, và so sánh các bộ phát hiện một "
          "giai đoạn (YOLOX, YOLOF, RetinaNet, YOLACT) trong miền. Dinh và cộng sự [4] xây dựng hệ thống đếm phương tiện trên thiết bị "
          "biên với bộ dữ liệu VDD của Việt Nam, còn Vuong và cộng sự [5] dùng YOLOv4 và SORT để theo vết và ước lượng tốc độ phương "
          "tiện từ camera cố định ở Hà Nội. Theo những gì chúng tôi đọc được, các công trình này chưa đồng thời: (i) chia tập theo "
          "khung cảnh camera và chọn mô hình bằng tập xác thực độc lập; (ii) so sánh bộ phát hiện một giai đoạn với hai giai đoạn bằng "
          "cùng công cụ đánh giá; (iii) đánh giá ngoài miền và thử các cách chống quên kiến thức khi tinh chỉnh; (iv) báo cáo cả các cải "
          "tiến không hiệu quả kèm đối chứng nhiều hạt giống. Chúng tôi không đề xuất một kiến trúc hay hàm mất mát mới; đóng góp của "
          "bài là một quy trình đánh giá có phương pháp và minh bạch về phạm vi.")
CONTRIB = [
    "Đóng góp. Bài báo có bốn đóng góp:",
    f"1) Bộ V5_scene gồm {th(st['train']['images'] + st['val']['images'] + st['test']['images'])} ảnh bốn lớp, chia tập theo khung "
    "cảnh camera (gộp video ngày và đêm cùng khung cảnh), loại nguồn thiếu nhãn theo ngưỡng đặt trước, kèm kiểm tra không trùng khung "
    "cảnh và không có ảnh gần trùng giữa các tập (Mục III).",
    "2) So sánh YOLOv8s với Faster R-CNN ResNet50-FPN huấn luyện trên cùng tập và đánh giá bằng cùng công cụ, về độ chính xác (kể cả "
    "theo lớp, theo khung cảnh ngày và đêm, kèm khoảng tin cậy bootstrap), số tham số và tốc độ, với mô hình YOLOv8s cuối được chọn "
    "trên tập xác thực theo quy tắc đặt trước.",
    "3) Đánh giá ngoài miền trên bộ ảnh góc nhìn trên cao VN Aerial và so sánh hai cách chống quên kiến thức COCO (trộn lại ảnh COCO và "
    "trộn trọng số WiSE-FT), cho thấy mỗi cách cải thiện một phía khác nhau.",
    "4) Thí nghiệm đối chứng trọng số lớp cls_pw với ba hạt giống và báo cáo các cải tiến không hiệu quả (đầu phát hiện P2, tăng độ phân "
    "giải, lộ trình độ phân giải), cho thấy dao động giữa các hạt giống trên tập kiểm thử lớn hơn phần lớn các chênh lệch giữa cấu hình.",
]
REL_FORGET_H = "Quên kiến thức khi tinh chỉnh"
REL_FORGET = ("Khi một mạng đã huấn luyện được tinh chỉnh trên dữ liệu mới, nó có thể mất dần năng lực trên dữ liệu cũ; hiện tượng này "
              "được gọi là quên thảm họa [20]. Các cách giảm quên gồm học lại một phần dữ liệu cũ (replay) và giữ trọng số gần điểm "
              "khởi đầu. WiSE-FT [21] nội suy tuyến tính giữa trọng số trước và sau tinh chỉnh, không cần huấn luyện thêm, và cải thiện độ "
              "bền ngoài phân phối cho mô hình phân loại. Chúng tôi áp dụng hai ý tưởng đơn giản này cho bộ phát hiện YOLOv8s.")

DATA_A = [
    ("Bộ V5_scene dùng ba nguồn công khai theo giấy phép CC BY 4.0 trên Roboflow Universe: SOICT 2024 (camera ban ngày, TP.HCM), "
     "SOICT Night (camera ban đêm, TP.HCM) và Vietnam Vehicles v10 (Bảng I). Nhãn được quy đổi về bốn lớp: xe máy (motorcycle, hộp bao "
     "cả người lái), ô tô con (car), xe buýt (bus) và xe tải (truck, gồm cả container). Lớp duy nhất nằm ngoài bốn lớp là xe ba gác của "
     "Vietnam Vehicles v10; lớp này bị loại bỏ thay vì gộp sang lớp gần nhất, và 420 ảnh không còn hộp nào sau bước này được bỏ khỏi bộ "
     "dữ liệu."),
    ("Trước khi huấn luyện, chúng tôi ước lượng tỷ lệ xe thiếu nhãn của từng nguồn: YOLOv8x (ảnh 1.280, ngưỡng tin cậy 0,4) đề xuất "
     "các xe không trùng hộp nhãn nào (IoU < 0,3), rồi chia số đề xuất cho số hộp có nhãn. Tỷ lệ này là 36,5% ở Vietnamese Vehicle v3 "
     "và 18,5% ở Vehicle Vietnam-CanTho, so với 9,4% ở SOICT 2024, 2,6% ở SOICT Night và khoảng 2,8% ở Vietnam Vehicles v10; kiểm tra "
     "trực quan các ảnh có nhiều đề xuất nhất cho thấy nhiều xe nhìn rõ nhưng không có nhãn. Chúng tôi đặt trước ngưỡng 15% và loại hai nguồn vượt "
     "ngưỡng (725 và 310 ảnh). Tỷ lệ của SOICT Night có thể thấp hơn thực tế vì YOLOv8x phát hiện kém ban đêm."),
    (f"V5_scene có {th(st['train']['images'] + st['val']['images'] + st['test']['images'])} ảnh và "
     f"{th(st['train']['boxes'] + st['val']['boxes'] + st['test']['boxes'])} hộp giới hạn. Kiểm tra toàn vẹn nhãn tìm thấy 11 hộp trùng "
     "lặp hoàn toàn (3 ở tập huấn luyện, 8 ở tập kiểm thử); Ultralytics tự loại các hộp này, còn pycocotools vẫn tính. Theo cách phân "
     "nhóm kích thước của COCO [19], 14,8% số hộp thuộc nhóm nhỏ, 67,4% nhóm vừa và 17,8% nhóm lớn, nhưng phân bố khác nhau giữa các "
     "tập: tập huấn luyện có 49,8% hộp lớn (chủ yếu từ ảnh chụp nhanh của Vietnam Vehicles v10) và 8,5% hộp nhỏ, còn tập kiểm thử có "
     f"7,5% hộp lớn và 15,9% hộp nhỏ. Tập huấn luyện có {th(TRAIN_BOX)} hộp: {th(TC['motorcycle'])} xe máy "
     f"({pct(TC['motorcycle'], TRAIN_BOX)}), {th(TC['car'])} ô tô ({pct(TC['car'], TRAIN_BOX)}), {th(TC['bus'])} xe buýt "
     f"({pct(TC['bus'], TRAIN_BOX)}) và {th(TC['truck'])} xe tải ({pct(TC['truck'], TRAIN_BOX)}); trọng số lớp ở Mục IV-B được tính "
     "từ các con số này.").replace(".", ".").replace("%)", "%)"),
]
DATA_B = [
    ("Như đã nêu ở Mục II, chia theo video chưa đủ vì hai video khác nhau có thể quay cùng một khung cảnh. So trực quan khung hình của từng camera SOICT "
     "cho thấy ba camera đêm quay cùng khung cảnh với camera ngày: cam_03 với cam_01 và cam_02, cam_05 với cam_04, cam_08 với cam_07. "
     "Chúng tôi gộp mọi camera cùng khung cảnh thành một nhóm (S01, S04, S06, S07, S09, S10) và gán cả nhóm vào đúng một tập: S01 và S06 "
     "cho huấn luyện, S07 cho xác thực, S04, S09 và S10 cho kiểm thử (Bảng I). Toàn bộ Vietnam Vehicles v10 nằm trong tập huấn luyện, vì "
     "ảnh trong cùng một điểm quay có cùng nền và cả cùng xe (178 biển số xuất hiện ở nhiều tập con gốc của bộ này)."),
    ("Như vậy tập xác thực không chung khung cảnh với tập huấn luyện và được dùng để chọn mô hình. Tập kiểm thử gồm ba khung cảnh mới, "
     "có cả ban ngày (S09, S10, S04) và ban đêm (S04); điều kiện ban đêm có trong tập huấn luyện qua camera cam_03 nhưng ở khung cảnh "
     "khác. Kiểm tra băm ảnh (dHash 256 bit) không tìm thấy cặp ảnh nào giữa các tập có khoảng cách Hamming ≤ 20; khoảng cách nhỏ nhất "
     "là 59 giữa xác thực và huấn luyện, 43 giữa kiểm thử và huấn luyện. Chúng tôi dùng các khung hình do bộ dữ liệu gốc cung cấp; theo "
     "số thứ tự khung trong tên tệp, cam_01, cam_02, cam_04 và cam_06 được lấy cứ 5 khung một khung, cam_07, cam_09 và cam_10 giữ mọi "
     "khung liên tiếp, còn các camera đêm phần lớn cách nhau 1–2 khung nhưng không đều."),
    (f"Để đo khả năng tổng quát hóa ngoài miền, chúng tôi dùng toàn bộ {th(AER_N)} ảnh của bộ VN Aerial chụp từ góc nhìn trên cao làm "
     "một tập kiểm thử; so khớp MD5 xác nhận không có ảnh nào trùng với V5_scene. VN Aerial gồm 8 đoạn video, 7 đoạn quay liên tiếp trong "
     "khoảng 30 phút cùng một buổi sáng, nên không chia được thành phần huấn luyện mà không trùng khung cảnh; bộ này chỉ dùng để đánh "
     "giá."),
]

def cfg_epoch(run, extra=""):
    e = EP[run]
    return f"{e['epochs_run']} (tốt nhất {e['best_epoch']}){extra}"

METH_BASE = [
    ("Mô hình cơ sở là YOLOv8s khởi tạo từ trọng số COCO [19], huấn luyện tối đa 40 epoch ở độ phân giải 960 × 960, batch 6, tốc độ "
     f"học ban đầu 0,005 với lịch cosine và mixup 0,1 [22]. Điểm lưu tốt nhất được chọn theo chỉ số fitness của Ultralytics trên tập xác "
     f"thực (chỉ dựa trên mAP@0,5:0,95) và đạt được ở epoch {EP['v5sc_baseline']['best_epoch']}. Đây là điểm xuất phát chung cho các cải "
     "tiến bên dưới."),
    ("Bảng II tóm tắt khởi tạo, số epoch thực chạy, kích thước ảnh, batch và tốc độ học của mọi cấu hình; siêu tham số giữ nguyên "
     "như bản trước của nghiên cứu, chỉ dữ liệu thay đổi. Mọi lượt chạy YOLO chỉ định tường minh bộ tối ưu SGD (động lượng "
     "0,937), nên tốc độ học trong Bảng II là giá trị thực được dùng. Các siêu tham số còn lại (hộp 7,5, phân loại 0,5, DFL 1,5, lật "
     "ngang 0,5, mosaic 1,0, ba epoch khởi động) giữ mặc định của Ultralytics và giống nhau ở mọi cấu hình YOLO."),
]
TAB2 = [
    ("Cơ sở", "COCO", cfg_epoch("v5sc_baseline"), "960", "6", "0,005"),
    ("Cơ sở + COCO", "COCO", cfg_epoch("v5sc_baseline_coco2k"), "960", "6", "0,005"),
    ("YOLOv8s-CW", "Cơ sở", cfg_epoch("v5sc_cw"), "960", "16", "0,001"),
    ("Đối chứng cls_pw (×6)", "Cơ sở", "10", "960", "16", "0,001"),
    ("p4_scale", "Cơ sở", cfg_epoch("v5sc_p4_scale"), "960", "6", "0,0005"),
    ("p4_imgsz1280", "Cơ sở", cfg_epoch("v5sc_p4_imgsz1280"), "1.280", "6", "0,0005"),
    ("r_p2", "COCO*", cfg_epoch("v5sc_r_p2"), "960", "16", "0,005"),
    ("r_progressive", "COCO", f"20 + 10 (tốt nhất {EP['v5sc_r_progressive_s1']['best_epoch']} / {EP['v5sc_r_progressive']['best_epoch']})",
     "960 → 1.280", "16 / 8", "0,005 / 0,002"),
    ("Faster R-CNN", "COCO", f"{FR['epochs_run']} (tốt nhất {FR['best_epoch']})", "800 / 1.333", "4 (×2)", "0,005"),
]
METH_CW1 = ("Ultralytics (phiên bản 8.4.126) tính trọng số cho từng lớp từ số thực thể của lớp đó trong tập huấn luyện [23]. Gọi nc "
            "là số thực thể của lớp c và γ là tham số cls_pw, trọng số được chuẩn hóa để trung bình bốn lớp bằng 1:")
METH_CW2 = ("Chỉ mất mát phân loại (BCE) được nhân trọng số; mất mát hộp và DFL không đổi. Với γ = 0,5, bốn trọng số lần lượt là "
            f"{f3(CW['motorcycle'])} (xe máy), {f3(CW['car'])} (ô tô), {f3(CW['bus'])} (xe buýt) và {f3(CW['truck'])} (xe tải). Mô hình có "
            "trọng số lớp, ký hiệu YOLOv8s-CW, được tinh chỉnh tối đa 15 epoch từ điểm lưu của mô hình cơ sở (khởi tạo ấm), tốc độ học "
            "0,001, hệ số tốc độ học cuối 0,1, batch 16, hạt giống 0, close_mosaic = 5 và dừng sớm sau 8 epoch không cải thiện; điểm lưu "
            f"tốt nhất theo tập xác thực đạt được ở epoch {EP['v5sc_cw']['best_epoch']}. Tham số copy_paste bằng 0,3 ở mô hình cơ sở và 0 ở "
            "YOLOv8s-CW; theo mã nguồn Ultralytics 8.4.126, phép tăng cường này trả nguyên nhãn khi ảnh không có nhãn đa giác, nên không "
            "có tác dụng với nhãn chỉ gồm hộp giới hạn.")
METH_CW3 = ("Đối chứng trọng số lớp. Để tách tác dụng của trọng số lớp khỏi tác dụng của việc tinh chỉnh thêm, chúng tôi chạy lại phép "
            "tinh chỉnh trên ở hai điều kiện cls_pw = 0 và cls_pw = 0,5, mỗi điều kiện với ba hạt giống (0, 1, 2), cùng điểm khởi đầu và "
            "siêu tham số như YOLOv8s-CW nhưng chạy cố định 10 epoch không dừng sớm; điểm lưu được chọn theo tập xác thực (rơi vào epoch "
            f"{EP['v5sc_ctrl_cw0_s0']['best_epoch']}, {EP['v5sc_ctrl_cw0_s1']['best_epoch']}, {EP['v5sc_ctrl_cw0_s2']['best_epoch']} ở "
            f"cls_pw = 0 và {EP['v5sc_ctrl_cw05_s0']['best_epoch']}, {EP['v5sc_ctrl_cw05_s1']['best_epoch']}, "
            f"{EP['v5sc_ctrl_cw05_s2']['best_epoch']} ở cls_pw = 0,5).")
METH_OTHERS = [
    ("Để đặt các kết quả trong bối cảnh, chúng tôi huấn luyện thêm bốn cấu hình YOLOv8s (Bảng II): (i) p4_scale, tăng cường không gian "
     "mạnh hơn (scale = 0,7, translate = 0,15), khởi tạo ấm từ mô hình cơ sở với tốc độ học 0,0005; (ii) p4_imgsz1280, tăng độ phân giải "
     "lên 1.280, khởi tạo ấm từ mô hình cơ sở; (iii) r_p2, thêm đầu phát hiện bước nhảy 4 (kiến trúc P2) cho vật nhỏ, khởi tạo từ phần "
     "trọng số COCO tương thích; (iv) r_progressive, lộ trình độ phân giải gồm 20 epoch ở 960 rồi 10 epoch ở 1.280 (giai đoạn 2 khởi tạo "
     "từ điểm lưu tốt nhất của giai đoạn 1), khởi tạo từ COCO."),
    ("Faster R-CNN ResNet50-FPN của TorchVision [24] được khởi tạo từ COCO và huấn luyện trên cùng tập huấn luyện làm mô hình đối chứng "
     "hai giai đoạn: 30 epoch, SGD (động lượng 0,9, Nesterov, weight decay 0,0005), batch 4 với tích lũy gradient hai bước, tốc độ học "
     "0,005 với hai epoch khởi động tuyến tính rồi lịch cosine về 0, độ chính xác hỗn hợp, cạnh ngắn của ảnh 800 và cạnh dài tối đa "
     "1.333, tăng cường lật ngang và màu sắc, hạt giống 42. Sau mỗi epoch, mô hình được đánh giá trên toàn bộ tập xác thực và điểm lưu có "
     f"mAP@0,5 cao nhất được giữ lại; điểm lưu này đạt được ở epoch {FR['best_epoch']}, sau đó mAP@0,5 trên tập xác thực giảm dần. Mô hình có "
     "41,4 triệu tham số, gấp khoảng 3,7 lần YOLOv8s (11,1 triệu). Khi suy luận để đánh giá, mô hình giữ tối đa 300 hộp mỗi ảnh với "
     "ngưỡng điểm 0,001 và NMS IoU 0,5."),
]
METH_FORGET_H = "Chống quên kiến thức COCO"
METH_FORGET = [
    ("Chúng tôi thử hai cách đơn giản, đều áp dụng cho YOLOv8s. (1) Trộn lại ảnh COCO: huấn luyện lại mô hình cơ sở với cùng công thức "
     "nhưng thêm 2.000 ảnh COCO train2017 có xe vào tập huấn luyện (chọn ngẫu nhiên với hạt giống 42 trong 5.000 ảnh có nhiều xe máy, ô "
     "tô và xe buýt), tức khoảng 26% số ảnh huấn luyện. Nhãn COCO được đổi theo quy ước của chúng tôi: hộp xe máy gộp với hộp người lái "
     "dùng nhãn người gốc của COCO; xe tải của COCO gộp cả xe bán tải nên không dùng làm nhãn mà tô xám vùng đó. Tập xác thực và kiểm thử "
     "giữ nguyên. (2) Trộn trọng số WiSE-FT [21]: không huấn luyện lại; thay trọng số backbone (lớp 0–9) bằng w = α·wtc + (1 − α)·wCOCO "
     "với α ∈ {0,3; 0,5; 0,7}, trong đó wtc là trọng số sau tinh chỉnh, giữ nguyên neck và đầu phát hiện bốn lớp, rồi tính lại thống kê "
     "BatchNorm của các lớp được trộn trên 256 ảnh huấn luyện. Cách này được áp dụng cho mô hình cơ sở và YOLOv8s-CW."),
    ("Quy tắc chọn mô hình được đặt trước khi xem kết quả: mô hình YOLOv8s cuối là cấu hình có mAP@0,5:0,95 cao nhất trên tập xác thực "
     "trong các ứng viên gồm mô hình cơ sở, YOLOv8s-CW, mô hình cơ sở có trộn ảnh COCO, sáu bản WiSE-FT và bốn cấu hình ở Mục IV-C; hệ số "
     "α cũng được chọn theo cách này. Các lượt đối chứng cls_pw chỉ dùng cho thí nghiệm trọng số lớp. Tập kiểm thử và VN Aerial chỉ dùng "
     "để báo cáo."),
]
METRIC = (f"Chúng tôi báo cáo Precision, Recall, mAP@0,5, mAP@0,5:0,95 và AP@0,5 theo từng lớp trên {th(TEST_N)} ảnh kiểm thử, "
          "tách thêm theo khung cảnh (S09 + S10 ban ngày; S04 ban ngày; S04 ban đêm), và trên VN Aerial. Mọi mô hình được chấm bằng "
          "pycocotools trên cùng tệp nhãn chuyển từ nhãn YOLO, ngưỡng điểm 0,001 và tối đa 300 hộp mỗi ảnh. Dự đoán của YOLO được sinh "
          "bằng model.val(save_json=True) của Ultralytics (FP16, NMS IoU 0,7), tức NMS đa nhãn (một vùng có thể giữ hộp của nhiều lớp), "
          "cùng kiểu với Faster R-CNN của TorchVision; p4_imgsz1280 và r_progressive được chấm ở ảnh 1.280 (kích thước của giai đoạn "
          "huấn luyện cuối), các cấu hình khác ở 960. Precision và Recall là giá trị tại ngưỡng tin cậy cho F1 trung bình các lớp cao "
          "nhất, tại IoU 0,5. Nhóm S04 ban đêm không có xe buýt nên mAP của nhóm này tính trên ba lớp. Số TP, FP và FN theo lớp được đếm "
          "bằng predict() (NMS một nhãn, như khi triển khai) ở ngưỡng tin cậy 0,25, NMS IoU 0,7 và ghép hộp với IoU ≥ 0,5. Kích thước hộp "
          "theo chuẩn COCO [19]: nhỏ (< 32² pixel), vừa (32²–96²) và lớn (> 96²).")
RES_ENV = ("Các lượt huấn luyện YOLO, mọi phép đánh giá và đo tốc độ chạy trên một GPU NVIDIA RTX 3500 Ada Laptop 12 GB với Python "
           "3.10, PyTorch 2.7.1, TorchVision 0.22.1 và Ultralytics 8.4.126. Faster R-CNN được huấn luyện 11 epoch đầu trên GPU NVIDIA "
           "Tesla T4 (Google Colab, Python 3.13) và các epoch còn lại trên GPU nói trên, cùng PyTorch 2.7.1 và cùng cấu hình; trạng thái bộ "
           "tối ưu, lịch tốc độ học và bộ sinh số ngẫu nhiên được nạp lại từ điểm lưu. Trừ thí nghiệm đối chứng trọng số lớp, mỗi cấu "
           f"hình chỉ được huấn luyện một lần. Để ước lượng độ bất định do chọn ảnh kiểm thử, chúng tôi lấy mẫu có hoàn lại {th(TEST_N)} "
           "ảnh kiểm thử 1.000 lần, tính mAP@0,5 của hai mô hình trên cùng mẫu và báo cáo khoảng tin cậy 95% của hiệu số theo phương pháp "
           "phân vị; khoảng này không phản ánh dao động giữa các lần huấn luyện, và vì các ảnh kiểm thử là khung hình liên tiếp nên khoảng "
           "thực tế có thể rộng hơn. Chênh lệch giữa hai giá trị mAP hoặc AP được tính bằng điểm phần trăm (gọi tắt là điểm).")

YOLO_ROWS = [("Cơ sở", "v5sc_baseline"), ("YOLOv8s-CW", "v5sc_cw"), ("Cơ sở + COCO", "v5sc_baseline_coco2k"),
             ("WiSE cơ sở, α = 0,3", "wise_v5sc_baseline_a0.3"), ("WiSE cơ sở, α = 0,5", "wise_v5sc_baseline_a0.5"),
             ("WiSE cơ sở, α = 0,7 *", "wise_v5sc_baseline_a0.7"), ("WiSE CW, α = 0,3", "wise_v5sc_cw_a0.3"),
             ("WiSE CW, α = 0,5", "wise_v5sc_cw_a0.5"), ("WiSE CW, α = 0,7", "wise_v5sc_cw_a0.7"),
             ("p4_scale", "v5sc_p4_scale"), ("p4_imgsz1280", "v5sc_p4_imgsz1280"), ("r_p2", "v5sc_r_p2"),
             ("r_progressive", "v5sc_r_progressive")]
TAB3 = [(lab, f4(M[k]["val_mAP50_95"]), f4(m(k)), f4(m(k, "test", "mAP50_95")), f4(m(k, "aerial"))) for lab, k in YOLO_ROWS]
TAB3.insert(3, ("cls_pw = 0 (TB 3 lần)", f4(CC["cw0_val_mAP50_95"][0]), f"{f4(cw0_t[0])} ± {f4(cw0_t[1])}",
                f4(CC["cw0_test_mAP50_95"][0]), f4(CC["cw0_aerial_mAP50"][0])))
TAB3.insert(4, ("cls_pw = 0,5 (TB 3 lần)", f4(CC["cw05_val_mAP50_95"][0]), f"{f4(cw05_t[0])} ± {f4(cw05_t[1])}",
                f4(CC["cw05_test_mAP50_95"][0]), f4(CC["cw05_aerial_mAP50"][0])))
MAIN_ROWS = [("YOLOv8s chọn (WiSE, α = 0,7)", SEL), ("Cơ sở", "v5sc_baseline"), ("YOLOv8s-CW", "v5sc_cw"),
             ("Cơ sở + COCO", "v5sc_baseline_coco2k"), ("Faster R-CNN R50-FPN", "frcnn")]
TAB4 = [(lab, f4(m(k)), f4(m(k, "test", "mAP50_95")), f4(m(k, "aerial")), f4(m(k, "aerial", "mAP50_95"))) for lab, k in MAIN_ROWS]
TAB5 = [(lab, f4(m(k, "test_s09s10_ngay")), f4(m(k, "test_s04_ngay")), f4(m(k, "test_s04_dem")), f"{f3(m(k, 'test', 'P'))} / {f3(m(k, 'test', 'R'))}")
        for lab, k in MAIN_ROWS]
CLS = ["motorcycle", "car", "bus", "truck"]
TAB6 = [(lab, *[f4(M[k]["test"]["AP50_per_class"][c]) for c in CLS]) for lab, k in MAIN_ROWS]
TAB6.append(("Trọng số wc của CW", *[f3(CW[c]) for c in CLS]))
CLS_VI = {"motorcycle": "Xe máy", "car": "Ô tô", "bus": "Xe buýt", "truck": "Xe tải"}
TAB7 = [(CLS_VI[c], th(pc[c]["tp"]), th(pc[c]["fp"]), th(pc[c]["fn"]), f4(pc[c]["precision"]), f4(pc[c]["recall"])) for c in CLS]

R_A1 = (f"Bảng III liệt kê mọi cấu hình YOLO. Theo quy tắc đặt trước, mô hình được chọn là WiSE-FT trên mô hình cơ sở với α = 0,7, "
        f"có mAP@0,5:0,95 trên tập xác thực cao nhất ({f4(M[SEL]['val_mAP50_95'])}); trên tập kiểm thử, mô hình này đạt mAP@0,5 là "
        f"{f4(m(SEL))}, hơn mô hình cơ sở {pt(bsel_b['point'], False)} điểm ({ci(bsel_b['ci95'])}). Các giá trị trên tập xác thực của mọi "
        f"cấu hình chỉ nằm trong khoảng {f4(min(M[k]['val_mAP50_95'] for _, k in YOLO_ROWS))}–"
        f"{f4(max(M[k]['val_mAP50_95'] for _, k in YOLO_ROWS))}, trong khi trên tập kiểm thử dao động rộng hơn nhiều. Ngay trong thí "
        "nghiệm đối chứng, sáu lượt chỉ khác hạt giống và cls_pw cho mAP@0,5 kiểm thử từ "
        f"{f4(min(cw0_t[2] + cw05_t[2]))} đến {f4(max(cw0_t[2] + cw05_t[2]))}, với độ lệch chuẩn {f4(cw0_t[1])} và {f4(cw05_t[1])} "
        f"giữa ba hạt giống, so với {f4(ctrl_sd_val[0])} và {f4(ctrl_sd_val[1])} trên tập xác thực. Vì vậy hiệu số giữa hai lượt chạy "
        f"đơn lẻ có thể dao động khoảng ±{pt(pair_sd, False)} điểm (một độ lệch chuẩn), và chênh lệch cỡ vài điểm giữa các cấu hình chỉ "
        "chạy một lần chưa đủ để xếp hạng.")
R_A2 = (f"Trọng số lớp. Trung bình ba hạt giống, cls_pw = 0,5 đạt {f4(cw05_t[0])} và cls_pw = 0 đạt {f4(cw0_t[0])} trên tập kiểm thử; "
        f"chênh lệch theo từng hạt giống đều dương ({', '.join(pt(x) for x in seed_d)} điểm), trung bình "
        f"{pt(b_ctrl['cw05_mean - cw0_mean']['point'])} điểm ({ci(b_ctrl['cw05_mean - cw0_mean']['ci95'])}), và "
        f"{pt(a_ctrl['cw05_mean - cw0_mean']['point'])} điểm trên VN Aerial. Mức tăng nhỏ nhưng nhất quán, nhỏ hơn độ lệch chuẩn giữa các "
        "hạt giống; trên tập xác thực, cls_pw = 0,5 lại thấp hơn một chút. Riêng việc tinh chỉnh thêm (cls_pw = 0) tăng "
        f"{pt(b_ctrl['cw0_mean - baseline']['point'], False)} điểm trên tập kiểm thử ({ci(b_ctrl['cw0_mean - baseline']['ci95'])}) nhưng giảm "
        f"{pt(-a_ctrl['cw0_mean - baseline']['point'], False)} điểm trên VN Aerial ({ci(a_ctrl['cw0_mean - baseline']['ci95'])}), phù hợp "
        "với hiện tượng quên kiến thức khi tinh chỉnh.")
R_A3 = (f"Chống quên. WiSE-FT tăng mạnh kết quả trong miền mà không cần huấn luyện: {pt(bsel_b['point'])} điểm với mô hình cơ sở và "
        f"{pt(bwise_cw['point'])} điểm ({ci(bwise_cw['ci95'])}) với YOLOv8s-CW ở α = 0,7, nhưng gần như không đổi trên VN Aerial "
        f"({pt(asel_b['point'])} điểm, {ci(asel_b['ci95'])}). Ngược lại, trộn lại 2.000 ảnh COCO tăng {pt(acoco['point'], False)} điểm trên VN "
        f"Aerial ({ci(acoco['ci95'])}) và {pt(bcoco['point'], False)} điểm trên tập kiểm thử ({ci(bcoco['ci95'])}). Hai cách cải thiện hai phía "
        "khác nhau, và không cấu hình nào tốt nhất ở cả hai tập.")
R_A4 = (f"Các cấu hình khác (p4_scale, p4_imgsz1280, r_p2, r_progressive) không có mAP@0,5:0,95 trên tập xác thực cao nhất nên "
        f"không được chọn. Trên tập kiểm thử, r_p2 ({f4(m('v5sc_r_p2'))}) và p4_imgsz1280 chấm ở 1.280 "
        f"({f4(m('v5sc_p4_imgsz1280'))}; {f4(m('v5sc_p4_imgsz1280@960'))} nếu chấm ở 960) thấp hơn mô hình cơ sở; p4_scale "
        f"({f4(m('v5sc_p4_scale'))}) và r_progressive ({f4(m('v5sc_r_progressive'))}; {f4(m('v5sc_r_progressive@960'))} ở 960) cao hơn "
        "mô hình cơ sở nhưng trong phạm vi dao động giữa các hạt giống.")
R_B1 = (f"Bảng IV so sánh các mô hình chính với Faster R-CNN. Trên tập kiểm thử, mô hình YOLOv8s được chọn đạt mAP@0,5 là {f4(m(SEL))} "
        f"và mAP@0,5:0,95 {f4(m(SEL, 'test', 'mAP50_95'))}, so với {f4(m('frcnn'))} và {f4(m('frcnn', 'test', 'mAP50_95'))} của Faster "
        f"R-CNN: hiệu số mAP@0,5 là {pt(bsel_fr['point'])} điểm ({ci(bsel_fr['ci95'])}), tương đương dao động giữa các hạt giống (Mục VI). "
        "Khi không dùng WiSE-FT, YOLOv8s-CW ngang Faster "
        f"R-CNN ({pt(bcw_fr['point'])} điểm, {ci(bcw_fr['ci95'])}) còn mô hình cơ sở thấp hơn {pt(-bb_fr['point'], False)} điểm "
        f"({ci(bb_fr['ci95'])}). Trên VN Aerial, mô hình được chọn và Faster R-CNN ngang nhau ({f4(m(SEL, 'aerial'))} so với "
        f"{f4(m('frcnn', 'aerial'))}; {pt(asel_fr['point'])} điểm, {ci(asel_fr['ci95'])}), còn mô hình trộn ảnh COCO cao nhất "
        f"({f4(m('v5sc_baseline_coco2k', 'aerial'))}). Bảng V tách kết quả theo khung cảnh: mô hình được chọn cao nhất trên S09 + S10 "
        f"({f4(m(SEL, 'test_s09s10_ngay'))} so với {f4(m('frcnn', 'test_s09s10_ngay'))} của Faster R-CNN), còn trên S04 "
        f"thứ hạng thay đổi: mô hình cơ sở cao nhất ở S04 ban ngày ({f4(m('v5sc_baseline', 'test_s04_ngay'))}) và Faster R-CNN cao nhất ở "
        f"S04 ban đêm ({f4(m('frcnn', 'test_s04_dem'))}, so với {f4(m(SEL, 'test_s04_dem'))} của mô hình được chọn). S04 có ít ảnh và ít "
        "xe hơn nên số liệu trên nhóm này dao động nhiều hơn.")
_a = lambda k, c: M[k]["test"]["AP50_per_class"][c]
R_C1 = ("Theo Bảng VI, xe máy và ô tô có AP@0,5 cao hơn xe buýt và xe tải ở mọi mô hình. Faster R-CNN cao hơn mô hình được chọn ở "
        f"xe máy ({f4(_a('frcnn', 'motorcycle'))} so với {f4(_a(SEL, 'motorcycle'))}) và ô tô ({f4(_a('frcnn', 'car'))} so với "
        f"{f4(_a(SEL, 'car'))}), nhưng thấp hơn ở xe buýt ({f4(_a('frcnn', 'bus'))} so với {f4(_a(SEL, 'bus'))}) và xe tải "
        f"({f4(_a('frcnn', 'truck'))} so với {f4(_a(SEL, 'truck'))}). Trộn lại ảnh COCO cho AP xe buýt cao nhất "
        f"({f4(_a('v5sc_baseline_coco2k', 'bus'))}) nhưng không cải thiện xe tải ({f4(_a('v5sc_baseline_coco2k', 'truck'))}), có thể vì xe "
        "tải của COCO không được dùng làm nhãn. So với mô hình cơ sở, mức tăng của mô hình được chọn lớn nhất ở xe buýt và xe tải.")
R_D1 = (f"Bảng VII liệt kê số TP, FP, FN của mô hình được chọn. Xe tải có precision thấp nhất ({f4(pc['truck']['precision'])}); xe "
        f"buýt có recall thấp nhất ({f4(pc['bus']['recall'])}). Xe máy có {th(pc['motorcycle']['fn'])} FN, phần lớn do vật nhỏ: recall "
        f"của xe máy là {pct(ps['small']['tp']['motorcycle'], ps['small']['tp']['motorcycle'] + ps['small']['fn']['motorcycle'])} ở nhóm "
        f"nhỏ, {pct(ps['medium']['tp']['motorcycle'], ps['medium']['tp']['motorcycle'] + ps['medium']['fn']['motorcycle'])} ở nhóm vừa và "
        f"{pct(ps['large']['tp']['motorcycle'], ps['large']['tp']['motorcycle'] + ps['large']['fn']['motorcycle'])} ở nhóm lớn; recall ô tô "
        f"nhóm nhỏ chỉ {pct(ps['small']['tp']['car'], ps['small']['tp']['car'] + ps['small']['fn']['car'])}. Điều này phù hợp với chênh "
        "lệch kích thước giữa tập huấn luyện (8,5% hộp nhỏ) và tập kiểm thử (15,9%). Nhầm lớp chủ yếu xảy ra giữa ô tô và xe buýt "
        f"({th(pairs['cb'])} trường hợp hai chiều), ô tô và xe tải ({th(pairs['ct'])}) và xe buýt và xe tải ({th(pairs['bt'])}); xe máy "
        f"ít bị nhầm lớp ({th(pairs['mo'])} trường hợp) (Hình 2). Mỗi hộp thật được tính đúng một lần, nên tổng các cột lớp thực tế "
        f"bằng {th(TEST_GT)} hộp của tập kiểm thử.")
R_E1 = ("Độ trễ được đo ở đúng chế độ dùng để tính độ chính xác, trên cùng GPU, trong cùng một phiên, với batch 1 trên 1.500 ảnh camera "
        "SOICT; vì YOLOv8s sau WiSE-FT và các điểm lưu khác có cùng kiến trúc, độ trễ không phụ thuộc trọng số. YOLOv8s chạy như "
        "model.val() (đầu vào 960, NMS đa nhãn, ngưỡng điểm 0,001, NMS IoU 0,7, tối đa 300 hộp); Faster R-CNN dùng ngưỡng điểm 0,001, NMS "
        "IoU 0,5, tối đa 300 hộp, cạnh ngắn 800 và cạnh dài tối đa 1.333. Hai phép đo gồm đổi kích thước ảnh, chuẩn hóa, suy luận và NMS, "
        "không gồm đọc ảnh từ đĩa. Ở FP32, YOLOv8s mất 6,66 ms mỗi ảnh (0,70 ms đổi kích thước, 0,66 ms tiền xử lý, 4,42 ms suy luận và "
        "0,88 ms NMS), còn Faster R-CNN mất 42,36 ms (trung vị 42,30 ms, phân vị 95 là 44,54 ms), tức YOLOv8s nhanh hơn khoảng 6,4 lần; ở "
        "FP16, YOLOv8s mất 7,06 ms. Giữa các phiên đo, độ trễ tuyệt đối dao động tới khoảng 20–30% theo trạng thái GPU, nên chúng tôi chỉ "
        "so sánh tỷ lệ đo trong cùng phiên. Khi ghép với ByteTrack và vạch đếm ảo, toàn bộ quy trình trên một video 178 khung hình (1764 × "
        "948 pixel) đạt 77,1 khung hình/giây khi không ghi video và 41,8 khung hình/giây khi ghi video đầu ra.")
DISC_OK = (f"Điều kết quả ủng hộ. Thứ nhất, khi huấn luyện trên cùng dữ liệu, đánh giá bằng cùng công cụ và cùng kiểu NMS đa nhãn, "
           f"mô hình YOLOv8s chọn theo tập xác thực cao hơn Faster R-CNN trong miền ở lượt huấn luyện này ({pt(bsel_fr['point'])} điểm "
           f"mAP@0,5, {ci(bsel_fr['ci95'])}), ngang Faster R-CNN ngoài miền, trong khi nhanh hơn khoảng 6,4 lần và nhỏ hơn khoảng 3,7 lần về số "
           "tham số; không có WiSE-FT, YOLOv8s-CW ngang Faster R-CNN còn mô hình cơ sở thấp hơn. Thứ hai, tinh chỉnh trên dữ liệu camera Việt Nam đánh đổi "
           "giữa trong miền và ngoài miền: tinh chỉnh thêm tăng kết quả kiểm thử nhưng giảm trên VN Aerial, và hai cách chống quên đơn giản "
           "đều có tác dụng đo được, mỗi cách ở một phía (WiSE-FT trong miền, trộn lại ảnh COCO ngoài miền). Thứ ba, trọng số lớp cho mức "
           "tăng nhỏ nhưng nhất quán qua ba hạt giống, phù hợp với quan sát của Crasto [17] rằng đặt lại trọng số mang lại ít hiệu quả cho "
           "bộ phát hiện một giai đoạn.")
DISC_NO_INTRO = "Điều kết quả chưa chứng minh. Chúng tôi lưu ý bảy điểm để người đọc không diễn giải quá mức."
DISC_NO = [
    ("1) Dao động giữa các lần huấn luyện. Sáu lượt đối chứng chỉ khác hạt giống và cls_pw có mAP@0,5 kiểm thử chênh nhau tới "
     f"{pt(seed_rng, False)} điểm (độ lệch chuẩn tới {pt(max(ctrl_sd_test), False)} điểm), dù gần như bằng nhau trên tập xác thực. "
     "Các cấu hình khác, kể cả mô hình được chọn và Faster R-CNN, chỉ chạy một lần; hiệu số giữa hai lượt đơn lẻ có độ lệch chuẩn "
     f"khoảng {pt(pair_sd, False)} điểm, nên mức hơn {pt(bsel_fr['point'], False)} điểm so với Faster R-CNN chưa đủ để xếp hạng chắc "
     "chắn; khoảng tin cậy bootstrap chỉ phản ánh việc chọn ảnh kiểm thử."),
    ("2) Đánh đổi của việc làm sạch dữ liệu. Loại hai nguồn thiếu nhãn và chuyển khung cảnh S04 sang tập kiểm thử làm tập huấn luyện "
     "chỉ còn 1.268 ảnh SOICT; trên cùng hai camera cam_09 và cam_10, mô hình cơ sở đạt "
     f"{f4(m('v5sc_baseline', 'test_s09s10_ngay'))}, thấp hơn 0,7895 khi huấn luyện cùng công thức trên cách chia trước đây (7.237 ảnh "
     "huấn luyện, tập xác thực chung khung cảnh với tập huấn luyện). Chúng tôi chưa tách được phần giảm do bớt dữ liệu và phần do đổi nguồn."),
    ("3) Phụ thuộc vào cách hậu xử lý. Cả hai bộ phát hiện được chấm với NMS đa nhãn; predict() mặc định của Ultralytics chỉ giữ một lớp "
     "cho mỗi hộp và cho độ chính xác thấp hơn, nên so sánh giữa bộ phát hiện cần nêu rõ cách hậu xử lý."),
    ("4) Hai mô hình khác cỡ và Faster R-CNN chỉ có một lượt. Faster R-CNN có 41,4 triệu tham số, được huấn luyện một lần trên hai loại "
     f"GPU, và đạt tốt nhất trên tập xác thực ở epoch {FR['best_epoch']}/{FR['epochs_run']} rồi giảm dần, cho thấy mô hình quá khớp sớm; nhánh "
     "YOLO được thử nhiều cấu hình hơn và có thêm WiSE-FT. So sánh cùng cỡ (Faster R-CNN với backbone nhỏ hơn hoặc YOLOv8 lớn hơn) và "
     "chống quên cho cả Faster R-CNN sẽ cho bức tranh đầy đủ hơn."),
    ("5) Lệch kích thước vật thể. Tập huấn luyện có 49,8% hộp lớn (chủ yếu từ ảnh chụp nhanh của Vietnam Vehicles v10) nhưng tập kiểm "
     "thử chỉ 7,5%, góp phần làm recall vật nhỏ thấp."),
    ("6) Nhãn có thể thiếu trong tập kiểm thử. Trên ảnh SOICT 2024 của tập huấn luyện, YOLOv8x đề xuất 753 xe không có nhãn (các đề "
     "xuất này chưa được duyệt bằng mắt), so với khoảng 8.000 hộp có nhãn; nhãn ban đêm cũng thưa hơn. Tập kiểm thử cùng nguồn nhưng chưa "
     "được rà soát, nên độ chính xác tuyệt đối có thể bị đánh giá thấp; các mô hình vẫn được so trên cùng tệp nhãn. Ngoài ra, bản "
     "SOICT Night trên Roboflow chỉ có ảnh đã tăng cường (độ sáng ±20%, xoay ±10° theo hộp nhãn); mỗi khung hình chỉ giữ một bản nên "
     "không trùng giữa các tập, nhưng ảnh đêm có thể là bản đã biến đổi, nên kết quả S04 ban đêm cần kiểm tra lại với ảnh gốc."),
    ("7) Phạm vi dữ liệu hẹp. Tập kiểm thử có ba khung cảnh ở TP.HCM, VN Aerial gồm 8 đoạn video một kiểu góc nhìn, và phép đếm chưa "
     "được đánh giá trên video Việt Nam có nhãn."),
]
DISC_NEG = ("Kết quả âm tính. Đầu phát hiện P2 và tăng độ phân giải lên 1.280 làm giảm kết quả kiểm thử; p4_scale và lộ trình độ phân "
            "giải không vượt mô hình cơ sở ngoài phạm vi dao động giữa các hạt giống. Trong một thí nghiệm phụ trên cách chia trước đây "
            "(tập xác thực chưa sạch), thêm 402 ảnh nhãn giả sinh tự động từ một video camera công khai vào 2.833 ảnh nhãn thật làm mAP@0,5 "
            "giảm 2,04 điểm. "
            "Chúng tôi báo cáo các kết quả âm tính vì chúng cho thấy các cải tiến tưởng như hiển nhiên không tự động mang lại hiệu quả trên dữ liệu này.")
CONC1 = (f"Chúng tôi trình bày một đánh giá bộ phát hiện phương tiện giao thông Việt Nam trên bộ V5_scene gồm "
         f"{th(st['train']['images'] + st['val']['images'] + st['test']['images'])} ảnh bốn lớp, chia tập theo khung cảnh camera để tập "
         "xác thực và tập kiểm thử không chung khung cảnh với tập huấn luyện, và chọn mô hình bằng tập xác thực theo quy tắc đặt trước. "
         "Khi huấn luyện trên cùng tập, đánh giá bằng cùng công cụ và cùng kiểu NMS đa nhãn, YOLOv8s với WiSE-FT đạt mAP@0,5 "
         f"là {f4(m(SEL))} trên tập kiểm thử, so với {f4(m('frcnn'))} của Faster R-CNN ResNet50-FPN ({ci(bsel_fr['ci95'])}; cần lặp "
         "lại nhiều hạt giống để khẳng định), ngang nhau trên VN Aerial, với độ trễ thấp hơn khoảng 6,4 lần và số tham số ít hơn khoảng 3,7 lần. Tinh chỉnh trên dữ liệu camera Việt Nam đánh "
         f"đổi giữa trong miền và ngoài miền; WiSE-FT tăng {pt(bsel_b['point'], False)} điểm trong miền mà không cần huấn luyện lại, còn trộn lại ảnh "
         f"COCO tăng {pt(acoco['point'], False)} điểm ngoài miền. Trọng số lớp chỉ cho mức tăng nhỏ "
         f"({pt(b_ctrl['cw05_mean - cw0_mean']['point'])} điểm) so với dao động giữa các hạt giống. Do phần lớn cấu hình chỉ được huấn luyện "
         "một lần, hai mô hình được so khác cỡ và tập kiểm thử chỉ có ba khung cảnh, các kết luận là bằng chứng sơ bộ.")
CONC2 = ("Hướng tiếp theo là: (i) lặp lại các cấu hình với nhiều hạt giống và kết hợp hai cách chống quên (trộn ảnh COCO rồi WiSE-FT); "
         "(ii) áp dụng chống quên cho cả Faster R-CNN và so sánh các mô hình cùng cỡ; (iii) bổ sung dữ liệu SOICT sạch nhãn để bù phần dữ "
         "liệu bị loại, và rà soát nhãn tập kiểm thử; (iv) gán nhãn đếm tay cho video camera Việt Nam để đánh giá phép đếm và bộ theo vết; "
         "(v) mở rộng đánh giá ngoài miền sang camera ngang và nhiều địa phương.")
ACK = ("Chúng tôi cảm ơn các nhóm tác giả đã phát hành công khai các bộ dữ liệu SOICT 2024, SOICT Night, Vietnam Vehicles v10, VN Aerial "
       "và COCO được sử dụng trong nghiên cứu, cùng Vehicle Vietnam-CanTho và Vietnamese Vehicle v3 được dùng trong bước kiểm tra nhãn. "
       "Phần Abstract tiếng Anh và một số đoạn trong các Mục I–VII được biên tập với sự hỗ trợ của công cụ trí tuệ nhân tạo; các tác giả "
       "đã kiểm tra và chịu trách nhiệm về toàn bộ nội dung.")
NEW_REFS = [
    "J. Kirkpatrick et al., “Overcoming catastrophic forgetting in neural networks,” Proc. Natl. Acad. Sci. USA, vol. 114, no. 13, "
    "pp. 3521–3526, 2017.",
    "M. Wortsman et al., “Robust fine-tuning of zero-shot models,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), "
    "2022, pp. 7959–7971.",
]

TAB1 = []
G = {k: v for sp in ("train", "val", "test") for k, v in MAN["v5_scene"][sp]["images_per_group"].items()}


# ---------------- cong cu dung van ban ----------------
doc = Document(SRC)
body = doc.element.body
E = list(body.iterchildren())
T = {"title": E[0], "authors": E[1], "abs": E[2], "idx": E[4], "h1": E[6], "fn_par": E[7], "text": E[8], "h2": E[16],
     "tt": E[29], "tbl7": E[31], "tbl6": E[44], "tbl5": E[68], "after_tbl": E[32], "eq": E[48], "fig1": E[56], "cap": E[57],
     "fig3": E[94], "ack_h": E[114], "ref_h": E[116], "ref": E[117]}
REUSE = {"rel_17": E[17], "rel_18": E[18], "rel_19": E[19], "rel_21": E[21], "rel_23": E[23], "rel_25": E[25],
         "track": E[55], "count_rule": E[58], "count_res": E[99]}
REFS = [E[i] for i in range(117, 140)]
SECT = E[140]
for el in E[2:140]:
    body.remove(el)
out = []


def para(tpl, text, keep_fn=False):
    p = copy.deepcopy(tpl)
    P = Paragraph(p, doc.part)
    runs = P.runs
    textruns = [r for r in runs if not r._r.findall(qn("w:footnoteReference"))]
    if not textruns:
        r = P.add_run(text)
    else:
        textruns[0].text = text
        for r in textruns[1:]:
            r._r.getparent().remove(r._r)
    out.append(p)
    return p


def table(tpl, header, rows):
    t = copy.deepcopy(tpl)
    trs = t.findall(qn("w:tr"))
    hdr, body_tpl = trs[0], trs[1]
    for tr in trs:
        t.remove(tr)
    def fill(tr_tpl, vals):
        tr = copy.deepcopy(tr_tpl)
        tcs = tr.findall(qn("w:tc"))
        assert len(tcs) == len(vals), (len(tcs), vals)
        for tc, v in zip(tcs, vals):
            ps_ = tc.findall(qn("w:p"))
            for extra in ps_[1:]:
                tc.remove(extra)
            P = Paragraph(ps_[0], doc.part)
            rs = P.runs
            if rs:
                rs[0].text = v
                for r in rs[1:]:
                    r._r.getparent().remove(r._r)
            else:
                P.add_run(v)
        t.append(tr)
    fill(hdr, header)
    for r in rows:
        fill(body_tpl, r)
    out.append(t)
    out.append(copy.deepcopy(T["after_tbl"]))


def tab(num, cap, tpl, header, rows):
    para(T["tt"], f"Bảng {num}")
    para(T["tt"], cap)
    table(tpl, header, rows)


def fix_refs(p):
    """Doi so trich dan [20]-[23] cua doan giu nguyen tu v4 sang [22]-[25] (chen 2 tai lieu moi sau [19])."""
    for t in p.iter(qn("w:t")):
        if t.text:
            t.text = re.sub(r"\[(2[0-3])\]", lambda mm: f"[{int(mm.group(1)) + 2}]", t.text)
    return p


# ---------------- dung bai ----------------
P0 = Paragraph(T["title"], doc.part)
P0.runs[0].text = ("Phát hiện phương tiện giao thông Việt Nam bằng YOLOv8s: so sánh với Faster R-CNN trong miền và ngoài miền trên dữ "
                   "liệu chia theo khung cảnh camera")
for r in P0.runs[1:]:
    r._r.getparent().remove(r._r)
para(T["abs"], "Abstract—" + ABS_EN)
para(T["abs"], "Tóm tắt—" + TT_VI)
para(T["idx"], "Index Terms—" + IDX_EN)
para(T["idx"], "Từ khóa—" + IDX_VI)
para(T["h1"], "Giới thiệu")
para(T["fn_par"], INTRO1)
for x in (INTRO2, INTRO3, *CONTRIB):
    para(T["text"], x)
para(T["h1"], "Công trình liên quan")
para(T["h2"], "Phát hiện đối tượng")
for k in ("rel_17", "rel_18", "rel_19"):
    out.append(copy.deepcopy(REUSE[k]))
para(T["h2"], "Mất cân bằng lớp trong phát hiện đối tượng")
out.append(copy.deepcopy(REUSE["rel_21"]))
para(T["h2"], "Dữ liệu giao thông")
out.append(copy.deepcopy(REUSE["rel_23"]))
para(T["h2"], "Rò rỉ dữ liệu khi chia tập theo khung hình")
out.append(copy.deepcopy(REUSE["rel_25"]))
para(T["h2"], REL_FORGET_H)
para(T["text"], REL_FORGET)

para(T["h1"], "Dữ liệu")
para(T["h2"], "Nguồn dữ liệu và lược đồ nhãn bốn lớp")
for x in DATA_A:
    para(T["text"], x)
S = MAN["v5_scene"]
def cls_counts(sp, grp):  # so hop theo lop cua mot nhom (lay tu bang da kiem trong docs/paper/v5_ban_nhap_muc_III_IV.md)
    return None
TAB1 = [
    ("Huấn luyện: SOICT 2024 cam_01, cam_02", th(G["soict_day:S01"]), "S01", "1.315", "1.252", "497", "1.349"),
    ("Huấn luyện: SOICT 2024 cam_06", th(G["soict_day:S06"]), "S06", "1.107", "214", "61", "463"),
    ("Huấn luyện: SOICT Night cam_03 (đêm)", th(G["soict_night:S01"]), "S01", "738", "2.140", "691", "708"),
    ("Huấn luyện: Vietnam Vehicles v10", th(G["v10"]), "44 điểm", "3.336", "265", "253", "1.859"),
    ("Tổng huấn luyện", th(S["train"]["images"]), "", *[th(S["train"]["boxes_per_class"][c]) for c in CLS]),
    ("Xác thực: cam_07 + cam_08 (đêm)", th(S["val"]["images"]), "S07", *[th(S["val"]["boxes_per_class"][c]) for c in CLS]),
    ("Kiểm thử: SOICT 2024 cam_09", th(G["soict_day:S09"]), "S09", "28.385", "5.873", "580", "17"),
    ("Kiểm thử: SOICT 2024 cam_10", th(G["soict_day:S10"]), "S10", "11.422", "2.158", "176", "835"),
    ("Kiểm thử: SOICT 2024 cam_04", th(G["soict_day:S04"]), "S04", "1.610", "109", "18", "28"),
    ("Kiểm thử: SOICT Night cam_05 (đêm)", th(G["soict_night:S04"]), "S04", "714", "52", "0", "57"),
    ("Tổng kiểm thử", th(S["test"]["images"]), "", *[th(S["test"]["boxes_per_class"][c]) for c in CLS]),
    ("Ngoài miền: VN Aerial (8 đoạn video)", th(AER_N), "", "2.422", "3.001", "177", "1.268"),
]
tab("I", "Thành phần bộ V5_scene theo camera (số ảnh, khung cảnh, số hộp theo lớp); camera cùng khung cảnh luôn ở cùng một tập",
    T["tbl7"], ("Tập và camera", "Ảnh", "Khung cảnh", "Xe máy", "Ô tô", "Xe buýt", "Xe tải"), TAB1)
para(T["h2"], "Chia tập theo khung cảnh camera")
for x in DATA_B:
    para(T["text"], x)

para(T["h1"], "Phương pháp")
para(T["h2"], "Mô hình cơ sở")
for x in METH_BASE:
    para(T["text"], x)
tab("II", "Cấu hình huấn luyện của các mô hình (epoch là số epoch thực chạy, tốt nhất theo tập xác thực; *phần trọng số COCO tương "
    "thích; ×2 là tích lũy gradient hai bước; giai đoạn 2 của r_progressive khởi tạo từ điểm lưu tốt nhất của giai đoạn 1)",
    T["tbl6"], ("Cấu hình", "Khởi tạo", "Epoch", "Ảnh", "Batch", "lr0"), TAB2)
para(T["h2"], "Trọng số lớp trong mất mát phân loại")
para(T["text"], METH_CW1)
out.append(copy.deepcopy(T["eq"]))
para(T["text"], METH_CW2)
para(T["text"], METH_CW3)
para(T["h2"], "Các cấu hình đối chứng và Faster R-CNN")
for x in METH_OTHERS:
    para(T["text"], x)
para(T["h2"], METH_FORGET_H)
for x in METH_FORGET:
    para(T["text"], x)
para(T["h2"], "Theo vết và đếm phương tiện")
out.append(fix_refs(copy.deepcopy(REUSE["track"])))
out.append(copy.deepcopy(T["fig1"]))
out.append(copy.deepcopy(T["cap"]))
out.append(copy.deepcopy(REUSE["count_rule"]))
para(T["h2"], "Chỉ số đánh giá")
para(T["text"], METRIC)

para(T["h1"], "Kết quả thực nghiệm")
para(T["text"], RES_ENV)
para(T["h2"], "So sánh các cấu hình YOLOv8s")
for x in (R_A1, R_A2, R_A3, R_A4):
    para(T["text"], x)
tab("III", f"Các cấu hình YOLOv8s: mAP@0,5:0,95 trên tập xác thực (dùng để chọn mô hình), mAP trên tập kiểm thử V5_scene "
    f"({th(TEST_N)} ảnh) và mAP@0,5 trên VN Aerial, chấm bằng pycocotools; ± là độ lệch chuẩn qua ba hạt giống; * là mô hình được chọn",
    T["tbl5"], ("Mô hình", "Xác thực mAP@0,5:0,95", "Kiểm thử mAP@0,5", "Kiểm thử mAP@0,5:0,95", "VN Aerial mAP@0,5"), TAB3)
para(T["h2"], "So sánh với Faster R-CNN")
para(T["text"], R_B1)
tab("IV", "So sánh các mô hình chính trên tập kiểm thử V5_scene và VN Aerial (pycocotools, NMS đa nhãn, tối đa 300 hộp mỗi ảnh)",
    T["tbl5"], ("Mô hình", "Kiểm thử mAP@0,5", "Kiểm thử mAP@0,5:0,95", "VN Aerial mAP@0,5", "VN Aerial mAP@0,5:0,95"), TAB4)
tab("V", "mAP@0,5 theo khung cảnh của tập kiểm thử và Precision / Recall trên toàn tập kiểm thử",
    T["tbl5"], ("Mô hình", "S09 + S10 (ngày)", "S04 ngày", "S04 đêm", "P / R"), TAB5)
para(T["h2"], "Phân tích theo lớp")
para(T["text"], R_C1)
tab("VI", "AP@0,5 theo lớp trên tập kiểm thử V5_scene (pycocotools) và trọng số lớp của YOLOv8s-CW",
    T["tbl5"], ("Mô hình", "Xe máy", "Ô tô", "Xe buýt", "Xe tải"), TAB6)
para(T["h2"], "Phân tích lỗi")
para(T["text"], R_D1)
tab("VII", "TP, FP, FN theo lớp của mô hình được chọn (ngưỡng tin cậy 0,25; IoU ghép 0,5)",
    T["tbl6"], ("Lớp", "TP", "FP", "FN", "P", "R"), TAB7)
# Hinh 2: ma tran nham lan moi (thay anh cua Hinh 3 cu)
fig = copy.deepcopy(T["fig3"])
blip = fig.find(".//" + qn("a:blip"))
img_part = doc.part.package.get_or_add_image_part(str(ROOT / "outputs/v5_scene_eval/fig_confusion_vi.png"))
rid = doc.part.relate_to(img_part, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
blip.set(qn("r:embed"), rid)
out.append(fig)
para(T["cap"], "Hình 2. Ma trận nhầm lẫn của mô hình được chọn trên tập kiểm thử V5_scene (ngưỡng tin cậy 0,25; IoU ghép 0,5); hàng là "
               "lớp dự đoán, cột là lớp thực tế; độ đậm theo log(1 + số trường hợp).")
para(T["h2"], "Tốc độ")
para(T["text"], R_E1)
para(T["h2"], "Kết quả đếm phương tiện")
out.append(copy.deepcopy(REUSE["count_res"]))

para(T["h1"], "Thảo luận")
para(T["text"], DISC_OK)
para(T["text"], DISC_NO_INTRO)
for x in DISC_NO:
    para(T["text"], x)
para(T["text"], DISC_NEG)
para(T["h1"], "Kết luận")
para(T["text"], CONC1)
para(T["text"], CONC2)
out.append(copy.deepcopy(T["ack_h"]))
para(T["text"], ACK)
out.append(copy.deepcopy(T["ref_h"]))
for i, r in enumerate(REFS):
    out.append(copy.deepcopy(r))
    if i == 18:  # sau [19] COCO: chen 2 tai lieu moi thanh [20], [21]
        for nr in NEW_REFS:
            para(T["ref"], nr)

for el in out:
    SECT.addprevious(el)
# chu thich chan trang: them ngay nop ban sua (chu bi tach run: "Ngày nộp bà" | "i: 22/11/2026" | ". ")
OLD_D, NEW_D = "i: 22/11/2026", "i: 22/11/2026; ngày nộp bản sửa: 02/12/2026"
_done = 0
for _rel in doc.part.rels.values():
    if _rel.reltype.endswith("/footnotes"):
        _fp = _rel.target_part
        if hasattr(_fp, "_element"):
            for _t in _fp._element.iter(qn("w:t")):
                if _t.text == OLD_D:
                    _t.text = NEW_D; _done += 1
        else:
            _x = _fp.blob.decode("utf-8")
            _done = _x.count(f">{OLD_D}</w:t>")
            _fp._blob = _x.replace(f">{OLD_D}</w:t>", f">{NEW_D}</w:t>").encode("utf-8")
assert _done == 1, f"khong sua duoc ngay nop trong footnotes ({_done})"
doc.save(DST)
print("saved", DST)
