#!/usr/bin/env python3
"""Tai lieu "Van de va ket qua": moi van de -> nguon (ai/cai gi neu ra), huong giai quyet, script va tep bang chung,
ket qua o bai truoc (v4) va bai nay (v5); them phan nguon du lieu va camera/video theo tung tap.
So v5 lay tu outputs/v5_scene_eval/paper_numbers.json; cac chuoi so cua v4/v5 duoc doi chieu voi van ban hai ban bai.
Ra: docs/paper/Nhom02_VanDe_KetQua_v4_v5.docx
"""
import html
import json
import re
import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
N = json.loads((ROOT / "outputs/v5_scene_eval/paper_numbers.json").read_text())
M = N["models"]; SEL = N["selected"]; B = N["bootstrap"]; CC = N["clspw_control"]
MAN = json.loads((ROOT / "data/merged_v5_scene/manifest.json").read_text())["v5_scene"]
OUT = ROOT / "docs/paper/Nhom02_VanDe_KetQua_v4_v5.docx"


def text_of(p):
    x = zipfile.ZipFile(p).read("word/document.xml").decode()
    return re.sub(r"\s+", " ", " ".join(html.unescape("".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", q)))
                                        for q in re.findall(r"<w:p[ >].*?</w:p>", x, re.S)))


T4 = text_of(ROOT / "docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v4.docx")
T5 = text_of(ROOT / "docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v5.docx")
f4 = lambda x: f"{x:.4f}".replace(".", ",")
def pt(x, sign=True):
    v = 100 * x; s = f"{abs(v):.2f}".replace(".", ",")
    return (("+" if v >= 0 else "−") if sign else ("" if v >= 0 else "−")) + s
ci = lambda c: f"[{pt(c[0])}; {pt(c[1])}]"
d = lambda s, k: B[s]["diffs"][k]
seeds = CC["cw0_test_mAP50"][2] + CC["cw05_test_mAP50"][2]

# (van de, nguon, huong giai quyet + script, bang chung, ket qua v4, ket qua v5, chuoi kiem tra v4, chuoi kiem tra v5)
ISSUES = [
    ("1. Tập xác thực rò rỉ khung cảnh",
     "Tự kiểm tra (so ảnh camera SOICT); Người đánh giá C: \"validation chưa sạch hoàn toàn\".",
     "Chia tập theo khung cảnh camera: gộp video ngày và đêm cùng khung cảnh vào một tập; kiểm tra băm ảnh giữa các tập. "
     "Script: scripts/data_prep/build_v5_scene.py.",
     "outputs/verify/cam_compare_*.jpg; data/merged_v5_scene/manifest.json",
     "Toàn bộ 1.466 ảnh xác thực chung khung cảnh với tập huấn luyện; chọn điểm lưu theo tập xác thực có thể lạc quan.",
     "Tập xác thực 1.300 ảnh (cam_07 + cam_08 đêm) không chung khung cảnh; dHash: không cặp nào ≤ 20 bit (nhỏ nhất 59/256).",
     ["1.466 ảnh xác thực"], ["dHash 256 bit"]),
    ("2. Chia lại dữ liệu cho kết luận thuyết phục hơn",
     "Người đánh giá B.",
     "Tập kiểm thử thêm khung cảnh S04 (cam_04 ngày + cam_05 đêm), tách kết quả theo khung cảnh. Script: build_v5_scene.py, "
     "scripts/evaluation/v5_scene_eval.py (bước coco).",
     "outputs/v5_scene_eval/pycocotools.json (khóa test_s09s10_ngay, test_s04_ngay, test_s04_dem)",
     "Kiểm thử 1.500 ảnh, chỉ 2 camera ban ngày.",
     f"Kiểm thử {M[SEL]['test']['n_images']:,} ảnh".replace(",", ".") + ", 3 khung cảnh, có ban đêm; Bảng V tách theo khung cảnh.",
     ["1.500 ảnh"], ["S04 ban đêm"]),
    ("3. Tính mới thấp",
     "Người đánh giá B.",
     "Thêm câu hỏi chống quên kiến thức COCO: (1) WiSE-FT trộn backbone với COCO, không huấn luyện lại "
     "(scripts/training/v5_scene_wise.py); (2) trộn lại 2.000 ảnh COCO khi huấn luyện (data/data_v5_scene_coco2k.yaml).",
     "outputs/v5_scene_eval/bootstrap.json; weights/wise_v5sc/manifest.json",
     "Không có.",
     f"WiSE-FT {pt(d('test', SEL + ' - v5sc_baseline')['point'])} điểm trong miền {ci(d('test', SEL + ' - v5sc_baseline')['ci95'])}; "
     f"trộn COCO {pt(d('aerial', 'v5sc_baseline_coco2k - v5sc_baseline')['point'])} điểm ngoài miền "
     f"{ci(d('aerial', 'v5sc_baseline_coco2k - v5sc_baseline')['ci95'])}.",
     [], ["WiSE-FT"]),
    ("4. Chọn mô hình sau khi đã xem tập kiểm thử",
     "Bài v4 tự nêu (Mục VI, điểm 4).",
     "Quy tắc đặt trước khi có kết quả: chọn cấu hình có mAP@0,5:0,95 cao nhất trên tập xác thực sạch. Script: v5_scene_eval.py (bước select).",
     "outputs/v5_scene_eval/selection.json",
     "Chọn YOLOv8s-CW hậu nghiệm, có tham khảo kết quả kiểm thử và VN Aerial.",
     f"Chọn {SEL} (WiSE-FT trên cơ sở, α = 0,7), mAP@0,5:0,95 xác thực {f4(M[SEL]['val_mAP50_95'])}.",
     ["Chọn cấu hình đã tham khảo tập kiểm thử"], ["Quy tắc chọn mô hình được đặt trước"]),
    ("5. Phần lớn cấu hình chỉ huấn luyện một lần",
     "Người đánh giá C; bài v4 tự nêu.",
     "Giữ 6 lượt đối chứng ba hạt giống; báo cáo dao động giữa hạt giống; ghi rõ mức hơn 2,95 điểm so với Faster R-CNN cũng nằm "
     "trong dao động này (độ lệch chuẩn của hiệu số hai lượt đơn lẻ khoảng 2,38 điểm) nên là bằng chứng sơ bộ.",
     "outputs/v5_scene_eval/paper_numbers.json (clspw_control)",
     "Độ lệch giữa hạt giống 0,3–0,4 điểm (đo bằng Ultralytics).",
     f"mAP@0,5 kiểm thử của 6 lượt từ {f4(min(seeds))} đến {f4(max(seeds))} (chênh {pt(max(seeds) - min(seeds), False)} điểm); "
     f"độ lệch chuẩn {f4(CC['cw0_test_mAP50'][1])} và {f4(CC['cw05_test_mAP50'][1])}.",
     ["0,3–0,4 điểm"], ["3,84 điểm"]),
    ("6. Nguồn dữ liệu thiếu nhãn",
     "Rà soát nhãn bằng YOLOv8x (outputs/review_missing_labels); project cuối kì cũng bỏ Cần Thơ.",
     "Ngưỡng đặt trước: bỏ nguồn có tỉ lệ xe thiếu nhãn ước tính trên 15% (Vietnamese Vehicle v3 36,5%, Vehicle Vietnam-CanTho 18,5%).",
     "outputs/review_missing_labels/README.txt; outputs/cantho_sample/",
     "Dùng cả 5 nguồn; chỉ nêu nhãn thiếu trong phần hạn chế.",
     "Dùng 3 nguồn (SOICT 2024, SOICT Night, Vietnam Vehicles v10).",
     ["Vietnamese Vehicle v3"], ["ngưỡng 15%"]),
    ("7. Faster R-CNN huấn luyện ngắn",
     "Bài v4 tự nêu: điểm lưu tốt nhất rơi vào epoch cuối (8/8).",
     "Huấn luyện 30 epoch, cùng công thức; 11 epoch đầu trên T4 (Colab), phần còn lại trên máy (nạp lại bộ tối ưu và lịch học). "
     "Notebook: notebooks/colab_frcnn_v5_scene.ipynb, notebooks/frcnn_v5_scene_local.ipynb.",
     "outputs/v5_scene_eval/frcnn/train_log.csv, resume_history.txt",
     "8 epoch, tốt nhất ở epoch 8; mAP@0,5 kiểm thử 0,7916.",
     f"30 epoch, tốt nhất ở epoch {N['epochs']['frcnn']['best_epoch']} rồi giảm dần (khớp quá sớm); mAP@0,5 kiểm thử {f4(M['frcnn']['test']['mAP50'])}.",
     ["0,7916"], ["30 (tốt nhất 5)"]),
    ("8. So sánh chính YOLOv8s với Faster R-CNN",
     "Câu hỏi nghiên cứu chính của bài.",
     "Cùng tập huấn luyện, cùng pycocotools, NMS đa nhãn, tối đa 300 hộp; bootstrap 1.000 lần.",
     "outputs/v5_scene_eval/pycocotools.json, bootstrap.json",
     "YOLOv8s-CW 0,7950 so với 0,7916: +0,34 điểm [−0,46; +1,29], ngang nhau.",
     f"Mô hình chọn {f4(M[SEL]['test']['mAP50'])} so với {f4(M['frcnn']['test']['mAP50'])}: "
     f"{pt(d('test', SEL + ' - frcnn')['point'])} điểm {ci(d('test', SEL + ' - frcnn')['ci95'])}; YOLOv8s-CW ngang Faster R-CNN "
     f"({pt(d('test', 'v5sc_cw - frcnn')['point'])} điểm).",
     ["[−0,46; +1,29]"], ["[+2,10; +3,91]"]),
    ("9. Ngoài miền (VN Aerial)",
     "Câu hỏi nghiên cứu; tập kiểm thử 149 ảnh cho khoảng tin cậy rất rộng.",
     "Gộp 486 + 149 ảnh thành một tập kiểm thử 635 ảnh (data/data_vn_aerial_all.yaml).",
     "outputs/v5_scene_eval/pycocotools.json (khóa aerial/...)",
     "YOLOv8s-CW cao hơn rõ: 0,6007 so với 0,5242 trên 149 ảnh, khoảng [+2,69; +13,40].",
     f"Mô hình chọn {f4(M[SEL]['aerial']['mAP50'])} so với {f4(M['frcnn']['aerial']['mAP50'])}: ngang nhau "
     f"{ci(d('aerial', SEL + ' - frcnn')['ci95'])}; trộn COCO cao nhất {f4(M['v5sc_baseline_coco2k']['aerial']['mAP50'])}.",
     ["[+2,69; +13,40]"], ["0,4355"]),
    ("10. Tác dụng của trọng số lớp",
     "Đóng góp 4 của bài.",
     "Đối chứng cls_pw = 0 và 0,5, ba hạt giống, cùng điểm khởi đầu; bootstrap trung bình ba hạt giống.",
     "outputs/v5_scene_eval/paper_numbers.json (clspw_control)",
     "Dưới 0,2 điểm, trong sai số đo.",
     f"{pt(CC['boot_test']['cw05_mean - cw0_mean']['point'])} điểm {ci(CC['boot_test']['cw05_mean - cw0_mean']['ci95'])}, dương ở cả "
     "3 hạt giống nhưng nhỏ hơn dao động giữa hạt giống; tinh chỉnh thêm giảm 2,92 điểm ngoài miền.",
     ["dưới 0,2 điểm"], ["+0,89 điểm"]),
    ("11. Hai công cụ chấm khác nhau",
     "Phản biện vòng 2 (lệch 4,7 điểm giữa hai công cụ).",
     "Chấm mọi mô hình bằng một công cụ (pycocotools trên dự đoán NMS đa nhãn); đối chiếu lại: chấm điểm lưu cũ trên cam_09 + cam_10 "
     "ra đúng 0,7895 như bài v4.",
     "scripts/evaluation/v5_scene_eval.py",
     "Hai cách (Ultralytics cho Bảng III, V, VI; pycocotools cho Bảng IV).",
     "Một cách cho mọi bảng.",
     ["bằng hai cách"], ["pycocotools trên cùng tệp nhãn"]),
    ("12. Vấn đề còn mở: ảnh đêm có thể là bản đã tăng cường",
     "Phát hiện khi lập tài liệu này (README của bộ SOICT Night trên Roboflow).",
     "Đã nêu trong bài v5 (Mục VI, điểm 6), chưa kiểm tra lại với ảnh gốc. Bộ gốc chỉ có split train, 13.834 file từ khoảng 2.322 khung hình, sinh bằng tăng cường (độ sáng ±20%, xoay ±10° cả "
     "hộp nhãn); bộ của nhóm giữ mỗi khung một bản, có thể là bản đã xoay. Cần tải lại bản không tăng cường để kiểm tra.",
     "data/raw_soict_night/README.roboflow.txt",
     "Không biết.",
     "Chưa đo được; ảnh hưởng S04 ban đêm (tập kiểm thử), cam_03 (huấn luyện), cam_08 (xác thực). Đã ghi là hạn chế trong bài.",
     [], []),
]

SOURCES = [
    ("SOICT 2024 (ngày, TP.HCM)", "https://universe.roboflow.com/soict-dg20o/soict2024/dataset/2", "CC BY 4.0",
     "Huấn luyện: cam_01, cam_02, cam_06. Xác thực: cam_07. Kiểm thử: cam_04, cam_09, cam_10.", "cam_01–02, 04, 06, 07, 09–10"),
    ("SOICT Night (đêm, TP.HCM)", "https://universe.roboflow.com/soict-yfpw8/soict-night-pxvjf/dataset/1", "CC BY 4.0",
     "Huấn luyện: cam_03 (cùng khung cảnh cam_01/02). Xác thực: cam_08 (cùng khung cảnh cam_07). Kiểm thử: cam_05 (cùng khung cảnh cam_04).",
     "cam_03, 05, 08"),
    ("Vietnam Vehicles v10", "https://universe.roboflow.com/visionvn/vietnam_vehicles/dataset/10", "CC BY 4.0",
     "Toàn bộ 4.404 ảnh chụp nhanh (44 điểm quay) ở tập huấn luyện.", "44 điểm quay"),
    ("VN Aerial", "Bộ ảnh góc nhìn trên cao (data/vn_vehicles_aerial, tải từ Ultralytics Platform)", "—",
     "635 ảnh từ 8 đoạn video, chỉ dùng để kiểm thử ngoài miền.", "8 đoạn video"),
    ("COCO train2017", "https://cocodataset.org", "CC BY 4.0 (nhãn)",
     "2.000 ảnh có xe, chỉ trong lượt trộn lại ảnh COCO.", "—"),
    ("Vehicle Vietnam-CanTho (bị loại)", "https://universe.roboflow.com/vehicle/vehicle-vietnam-cantho-2gxc8/dataset/19", "CC BY 4.0",
     "Không dùng huấn luyện; 4 video của cùng một camera; thiếu nhãn ước tính 18,5%.", "1 camera"),
    ("Vietnamese Vehicle v3 (bị loại)", "https://universe.roboflow.com/car-classification/vietnamese-vehicle/dataset/3", "CC BY 4.0",
     "Không dùng huấn luyện; thiếu nhãn ước tính 36,5%.", "—"),
]

bad = [(i[0], s, "v4") for i in ISSUES for s in i[6] if s not in T4] + [(i[0], s, "v5") for i in ISSUES for s in i[7] if s not in T5]
if bad:
    print("KHONG THAY:", bad); sys.exit(1)

doc = Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width
for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, m, Cm(1.4))
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), color); tcPr.append(s)


def table(header, rows, widths, colors=None):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; c.paragraphs[0].add_run(h).bold = True; shade(c, "D9D9D9")
    tr = t.rows[0]._tr.get_or_add_trPr(); th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); tr.append(th)
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(v)
            if colors and colors.get(i):
                run.font.color.rgb = colors[i]
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = w
    return t


doc.add_heading("Vấn đề và kết quả: bài báo SSRC bản trước (v4) và bản này (v5)", level=1)
doc.add_paragraph(
    "Tài liệu tóm tắt những gì nhóm đã làm lại so với yêu cầu của hai người đánh giá và các hạn chế bài v4 tự nêu. Mỗi vấn đề ghi: "
    "nguồn (ai hoặc cái gì nêu ra), hướng giải quyết kèm script, tệp bằng chứng trong repo, kết quả ở bài v4 và bài v5. Số liệu v5 lấy "
    "từ outputs/v5_scene_eval/paper_numbers.json; các số trích từ hai bản bài đã được máy đối chiếu với văn bản bài. Mô hình tải tại "
    "GitHub Release paper-ssrc-v5-weights (danh sách trong docs/paper/CHECKPOINTS_v5.md).")
doc.add_heading("1. Yêu cầu của người đánh giá", level=2)
table(["Người đánh giá", "Nội dung", "Đã làm"], [
    ("B (chấp nhận)", "Tinh thần khoa học tốt nhưng tính mới thấp; có thể chia lại dữ liệu để kết luận thuyết phục hơn.",
     "Chia lại theo khung cảnh camera và huấn luyện lại toàn bộ (vấn đề 1, 2); thêm phần chống quên kiến thức COCO làm đóng góp mới (vấn đề 3)."),
    ("C (chấp nhận)", "Giới hạn chính: phần lớn cấu hình chỉ train một lần, tập xác thực chưa sạch hoàn toàn. Góp ý không bắt buộc.",
     "Tập xác thực sạch và dùng để chọn mô hình (vấn đề 1, 4); báo cáo dao động giữa hạt giống (vấn đề 5)."),
], [Cm(3.2), Cm(10.5), Cm(12.8)])
doc.add_heading("2. Từng vấn đề: nguồn, hướng giải quyết, kết quả", level=2)
table(["Vấn đề", "Nguồn", "Hướng giải quyết và script", "Bằng chứng (tệp)", "Bài v4", "Bài v5"],
      [i[:6] for i in ISSUES], [Cm(3.0), Cm(3.4), Cm(6.6), Cm(4.0), Cm(4.4), Cm(5.2)],
      colors={4: RGBColor(0xC0, 0, 0), 5: RGBColor(0, 0x60, 0)})
doc.add_heading("3. Nguồn dữ liệu và camera, video theo tập (bộ V5_scene)", level=2)
table(["Nguồn", "Link gốc", "Giấy phép", "Thuộc tập nào", "Camera / video"], SOURCES,
      [Cm(4.2), Cm(7.4), Cm(2.4), Cm(9.0), Cm(3.4)])
doc.add_paragraph(
    f"Số lượng: huấn luyện {MAN['train']['images']:,} ảnh, xác thực {MAN['val']['images']:,}, kiểm thử {MAN['test']['images']:,} "
    f"(thêm 2.000 ảnh COCO ở lượt trộn COCO và 635 ảnh VN Aerial). Chi tiết số hộp theo camera: Bảng I của bài v5.".replace(",", "."))
doc.add_heading("4. Script chính để tái lập", level=2)
for s in ["scripts/data_prep/build_v5_scene.py: dựng bộ V5_scene, bản trộn COCO và VN Aerial gộp.",
          "scripts/training/v5_scene_train.py: train tuần tự 14 lượt YOLOv8s theo đúng args.yaml của bài cũ.",
          "notebooks/colab_frcnn_v5_scene.ipynb, notebooks/frcnn_v5_scene_local.ipynb: Faster R-CNN 30 epoch (Colab / máy).",
          "scripts/training/v5_scene_wise.py: WiSE-FT.",
          "scripts/evaluation/v5_scene_eval.py: chấm điểm, chọn mô hình theo tập xác thực, bootstrap.",
          "scripts/evaluation/v5_scene_error_analysis.py, v5_scene_paper_numbers.py: phân tích lỗi, gom số liệu.",
          "scripts/report/build_paper_v5.py, build_reply_v5.py: dựng bài v5 và thư phản hồi từ số liệu."]:
    doc.add_paragraph(s, style="List Bullet")
doc.save(OUT)
print("OK", len(ISSUES), "van de ->", OUT)
