#!/usr/bin/env python3
"""Gom bo nop co (bai SSRC v5) vao mot thu muc rieng + thu gui co + tap thuyet minh truoc hoi dong.

Ra: docs/NopCo_v5_0212/
      01_BaiBao_v5.pdf / .docx                 bai ban sach
      02_BaiBao_v5_DanhDau.pdf                 to vang phan moi/sua so voi v4
      03_PhanHoi_PhanBien_v5.pdf / .docx       thu tra loi nguoi danh gia
      04_BangSoSanh_v4_v5.pdf                  bang 38 cho sua (co phan bi xoa cua v4)
      05_ThuGuiCo.docx / .txt                  thu ke co da cai thien the nao (.txt de dan vao email)
      ThuyetTrinh_HoiDong/ThuyetMinh_HoiDong.docx   kich ban trinh bay + cau hoi hoi dong + so lieu can nho
      DOC_TRUOC.txt                            danh sach tep
So lieu lay tu outputs/v5_scene_eval/paper_numbers.json va data/merged_v5_scene/manifest.json.
Chay sau khi da dung lai bai v5 va cac tep di kem: python scripts/report/build_bo_nop_v5.py
"""
import csv
import json
import shutil
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "docs/paper"
OUT = ROOT / "docs/NopCo_v5_0212"
TT = OUT / "ThuyetTrinh_HoiDong"
N = json.loads((ROOT / "outputs/v5_scene_eval/paper_numbers.json").read_text())
MANF = json.loads((ROOT / "data/merged_v5_scene/manifest.json").read_text())
M, SEL, B, CC, EP = N["models"], N["selected"], N["bootstrap"], N["clspw_control"], N["epochs"]
ST = MANF["v5_scene"]
FR_LOG = list(csv.DictReader(open(ROOT / "weights/trained/frcnn_v5_scene/train_log.csv")))
GREY = RGBColor(0x59, 0x59, 0x59)


def f4(x):
    return f"{x:.4f}".replace(".", ",")


def pt(x, sign=True):
    v = 100 * x
    s = f"{abs(v):.2f}".replace(".", ",")
    return (("+" if v >= 0 else "−") if sign else ("" if v >= 0 else "−")) + s


def ci(c):
    return f"[{pt(c[0])}; {pt(c[1])}]"


def th(n):
    return f"{n:,}".replace(",", ".")


N_IMG = sum(ST[s]["images"] for s in ("train", "val", "test"))
N_BOX = sum(ST[s]["boxes"] for s in ("train", "val", "test"))
G_TR = ST["train"]["images_per_group"]


def _pc(a, b):
    return f"{100 * a / b:.1f}%".replace(".", ",")


def d(s, k):
    return B[s]["diffs"][k]


def m(k, s="test", key="mAP50"):
    return M[k][s][key]


# ---- cac con so dung nhieu lan
N_ALL = sum(ST[s]["images"] for s in ST)
SEL_FR, SEL_FR_A = d("test", f"{SEL} - frcnn"), d("aerial", f"{SEL} - frcnn")
WISE, COCO_A, COCO_T = d("test", f"{SEL} - v5sc_baseline"), d("aerial", "v5sc_baseline_coco2k - v5sc_baseline"), \
    d("test", "v5sc_baseline_coco2k - v5sc_baseline")
CW_FR, B_FR = d("test", "v5sc_cw - frcnn"), d("test", "v5sc_baseline - frcnn")
CWC = CC["boot_test"]["cw05_mean - cw0_mean"]
FT_T, FT_A = CC["boot_test"]["cw0_mean - baseline"], CC["boot_aerial"]["cw0_mean - baseline"]
SEEDS = CC["cw0_test_mAP50"][2] + CC["cw05_test_mAP50"][2]
SEED_RNG = max(SEEDS) - min(SEEDS)
SD = max(CC["cw0_test_mAP50"][1], CC["cw05_test_mAP50"][1])
PAIR_SD = 2 ** 0.5 * SD
FR_BEST = EP["frcnn"]["best_epoch"]
FR_VAL = float(FR_LOG[FR_BEST - 1]["val_mAP50"])
DROP = MANF["dropped_images"]
# gio GPU (tu log): YOLO = cot time cua results.csv; Faster R-CNN = train_sec + eval_sec, Colab epoch 1-11, may epoch 12-30
YOLO_H = 0.0
for f in sorted((ROOT / "runs/detect").glob("v5sc_*/results.csv")):
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(f))]
    YOLO_H += float(rows[-1]["time"]) / 3600
FR_T4_H = sum(float(r["train_sec"]) + float(r["eval_sec"]) for r in FR_LOG[:11]) / 3600
FR_LOC_H = sum(float(r["train_sec"]) + float(r["eval_sec"]) for r in FR_LOG[11:]) / 3600
GPU_H = YOLO_H + FR_T4_H + FR_LOC_H


def h1(x):
    return f"{x:.1f}".replace(".", ",")


# ------------------------------------------------------------------ tien ich Word
def new_doc(size=12):
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"; st.font.size = Pt(size)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.2); s.top_margin = s.bottom_margin = Cm(2)
    return doc


def para(doc, text, bold=False, italic=False, color=None, after=6, size=None):
    p = doc.add_paragraph()
    r = p.add_run(text); r.bold, r.italic = bold, italic
    if color: r.font.color.rgb = color
    if size: r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(after)
    return p


def rich(doc, parts, style=None, after=3):
    p = doc.add_paragraph(style=style)
    for t, b in parts:
        p.add_run(t).bold = b
    p.paragraph_format.space_after = Pt(after)
    return p


def bullet(doc, text, prefix=None):
    return rich(doc, ([(prefix, True)] if prefix else []) + [(text, False)], style="List Bullet", after=2)


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), color); tcPr.append(s)


def table(doc, header, rows, widths, size=10):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size); shade(c, "D9D9D9")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            cells[i].paragraphs[0].add_run(str(v)).font.size = Pt(size)
    for row in t.rows:
        cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true"); row._tr.get_or_add_trPr().append(cs)
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


# ------------------------------------------------------------------ 1. thu gui co
LETTER = [
    "Kính gửi cô,",
    "Em là Đặng Xuân Đức, thay mặt nhóm 02 gửi cô bản sửa v5 của bài báo SSRC theo góp ý của hai người đánh giá. Em xin tóm tắt "
    "những gì nhóm đã làm lại so với bản nộp ngày 22/11 để cô tiện xem.",
    ("1. Chia lại dữ liệu theo khung cảnh camera (Người đánh giá B, C). ",
     f"Bản trước chia theo video nên tập xác thực vẫn chung khung cảnh với tập huấn luyện. Bản này gộp video ngày và đêm của cùng "
     f"khung cảnh vào một tập, nên tập xác thực và tập kiểm thử không còn chung khung cảnh nào với tập huấn luyện; kiểm tra băm ảnh "
     f"không tìm thấy ảnh gần trùng giữa các tập. Tập kiểm thử mở rộng từ 2 camera ban ngày (1.500 ảnh) lên 3 khung cảnh có cả ban "
     f"đêm ({th(ST['test']['images'])} ảnh). Nhóm cũng loại hai nguồn thiếu nhãn theo ngưỡng 15% đặt trước (Cần Thơ "
     f"{DROP['cantho']} ảnh, Vietnamese Vehicle v3 {DROP['vnv3']} ảnh)."),
    ("2. Chọn mô hình bằng tập xác thực sạch. ",
     "Bản trước chọn mô hình cuối sau khi xem kết quả kiểm thử. Bản này ghi quy tắc chọn trước (mAP@0,5:0,95 cao nhất trên tập xác "
     "thực) và chỉ dùng tập kiểm thử để báo cáo."),
    ("3. Huấn luyện lại toàn bộ. ",
     f"14 lượt YOLOv8s (gồm 6 lượt đối chứng ba hạt giống) và Faster R-CNN {EP['frcnn']['epochs_run']} epoch thay vì 8 epoch, "
     f"tổng khoảng {h1(GPU_H)} giờ GPU."),
    ("4. Bổ sung tính mới (Người đánh giá B). ",
     f"Nhóm thêm câu hỏi về việc mô hình quên kiến thức COCO khi tinh chỉnh trên dữ liệu Việt Nam và so sánh hai cách chống quên: "
     f"trộn trọng số WiSE-FT tăng {pt(WISE['point'], False)} điểm mAP@0,5 trên tập kiểm thử, còn trộn lại 2.000 ảnh COCO tăng "
     f"{pt(COCO_A['point'], False)} điểm trên bộ ảnh ngoài miền VN Aerial."),
    ("5. Kết quả chính thay đổi. ",
     f"Mô hình được chọn đạt mAP@0,5 là {f4(m(SEL))} so với {f4(m('frcnn'))} của Faster R-CNN ({pt(SEL_FR['point'])} điểm, khoảng tin "
     f"cậy {ci(SEL_FR['ci95'])}) và ngang nhau ngoài miền. Vì dao động giữa các hạt giống trên tập kiểm thử lên tới "
     f"{pt(SEED_RNG, False)} điểm, bài trình bày mức hơn này là bằng chứng sơ bộ. Trọng số lớp tăng {pt(CWC['point'], False)} điểm, "
     "dương ở cả ba hạt giống."),
    ("6. Hạn chế nhóm tự nêu. ",
     "Điểm tuyệt đối thấp hơn bản trước vì tập huấn luyện mất khoảng 55% ảnh camera sau khi làm sạch; ngoài ra nhóm phát hiện bản "
     "SOICT Night trên Roboflow chỉ có ảnh đã tăng cường và đã ghi điểm này trong phần Thảo luận."),
    "Em gửi kèm: bài v5 (bản sạch), bản đánh dấu phần sửa, thư trả lời người đánh giá và bảng so sánh v4–v5. Bài vẫn 8 trang. "
    "Em mong cô xem và góp ý thêm để nhóm hoàn thiện trước khi nộp.",
    "Em cảm ơn cô ạ.",
    "Đặng Xuân Đức (thay mặt nhóm 02)",
]


def build_letter():
    doc = new_doc()
    para(doc, "Thư gửi cô – Bản sửa v5 bài báo SSRC (02/12/2026)", bold=True, size=14, after=10)
    txt = []
    for x in LETTER:
        if isinstance(x, tuple):
            rich(doc, [(x[0], True), (x[1], False)], after=6); txt.append(x[0] + x[1])
        else:
            para(doc, x); txt.append(x)
    doc.save(OUT / "05_ThuGuiCo.docx")
    (OUT / "05_ThuGuiCo.txt").write_text("Tiêu đề: [SSRC] Nhóm 02 gửi cô bản sửa v5 theo phản biện\n\n" + "\n\n".join(txt) + "\n",
                                          encoding="utf-8")


# ------------------------------------------------------------------ 2. thuyet minh truoc hoi dong
SLIDES = [
    ("Tiêu đề", "Tên bài, nhóm, giảng viên hướng dẫn.",
     "Chào hội đồng. Nhóm em trình bày bài so sánh YOLOv8s và Faster R-CNN cho phát hiện phương tiện giao thông Việt Nam, "
     "với trọng tâm là đánh giá trung thực: dữ liệu chia theo khung cảnh camera và chọn mô hình bằng tập xác thực sạch.", "0:30"),
    ("Bài toán và động lực", "Ảnh camera giao thông; 4 lớp: xe máy, ô tô, xe buýt, xe tải.",
     "Camera giao thông tạo nhiều dữ liệu để thống kê phương tiện. Khó khăn: dữ liệu công khai đến từ nhiều camera, khung hình gần "
     "giống nhau, xe máy chiếm phần lớn số hộp, và mô hình tinh chỉnh có thể quên kiến thức COCO.", "1:00"),
    ("Bản trước bị góp ý gì", "Hai ý của người đánh giá B, C; hạn chế bản v4 tự nêu.",
     "Bản trước chia theo video: tập kiểm thử sạch, nhưng tập xác thực chung khung cảnh với tập huấn luyện nên phải chọn mô hình sau "
     "khi xem kết quả kiểm thử. Phần lớn cấu hình chỉ chạy một lần, Faster R-CNN chỉ 8 epoch, và tính mới chưa rõ.", "1:00"),
    ("Bộ dữ liệu V5_scene", f"Sơ đồ khung cảnh S01–S10 → train / val / test; số ảnh {th(ST['train']['images'])} / "
                            f"{th(ST['val']['images'])} / {th(ST['test']['images'])}.",
     "Nhóm gộp video ngày và đêm của cùng một khung cảnh vào một tập. Tập xác thực là cam_07 và cam_08 đêm; tập kiểm thử là 3 khung "
     "cảnh có cả ban đêm. Hai nguồn thiếu nhãn trên 15% bị loại theo ngưỡng đặt trước. Băm ảnh không thấy cặp gần trùng giữa các tập.",
     "1:30"),
    ("Quy trình đánh giá công bằng", "Cùng tập huấn luyện, cùng pycocotools, NMS đa nhãn, 300 hộp; quy tắc chọn đặt trước.",
     "Mọi mô hình chấm bằng một công cụ. Mô hình YOLO cuối là mô hình có mAP@0,5:0,95 cao nhất trên tập xác thực; tập kiểm thử và VN "
     "Aerial chỉ để báo cáo. Khoảng tin cậy tính bằng bootstrap 1.000 lần.", "1:00"),
    ("Mô hình và huấn luyện", f"YOLOv8s 14 lượt; Faster R-CNN {EP['frcnn']['epochs_run']} epoch; WiSE-FT; trộn COCO 2k.",
     f"YOLOv8s 11,1 triệu tham số, Faster R-CNN 41,4 triệu. Faster R-CNN train {EP['frcnn']['epochs_run']} epoch, tốt nhất ở epoch "
     f"{FR_BEST} rồi giảm, nên không còn bị chê là train quá ngắn. Hai cách chống quên: WiSE-FT trộn backbone với trọng số COCO, và "
     "trộn 2.000 ảnh COCO khi train.", "1:00"),
    ("Kết quả chính", "Bảng: mô hình chọn / YOLOv8s-CW / cơ sở / trộn COCO / Faster R-CNN; test và VN Aerial.",
     f"Mô hình chọn đạt {f4(m(SEL))} so với {f4(m('frcnn'))} của Faster R-CNN, hơn {pt(SEL_FR['point'], False)} điểm; ngoài miền "
     f"ngang nhau. Không có WiSE-FT thì YOLOv8s-CW chỉ ngang Faster R-CNN và mô hình cơ sở thua {pt(-B_FR['point'], False)} điểm, "
     "nên lợi thế đến từ chống quên chứ không từ kiến trúc.", "1:30"),
    ("Chống quên: mỗi cách một phía", "Hai cột: WiSE-FT (test) và trộn COCO (VN Aerial).",
     f"WiSE-FT tăng {pt(WISE['point'], False)} điểm trên tập kiểm thử nhưng gần như không đổi ngoài miền. Trộn ảnh COCO tăng "
     f"{pt(COCO_A['point'], False)} điểm ngoài miền. Tinh chỉnh thêm đơn thuần tăng {pt(FT_T['point'], False)} điểm trong miền nhưng giảm "
     f"{pt(-FT_A['point'], False)} điểm ngoài miền, đúng dấu hiệu của quên kiến thức.", "1:00"),
    ("Độ tin cậy của kết luận", f"6 lượt đối chứng: {f4(min(SEEDS))}–{f4(max(SEEDS))}.",
     f"Chỉ đổi hạt giống mà test lệch tới {pt(SEED_RNG, False)} điểm. Hiệu số giữa hai lượt chạy đơn lẻ có độ lệch chuẩn khoảng "
     f"{pt(PAIR_SD, False)} điểm, nên mức hơn {pt(SEL_FR['point'], False)} điểm là bằng chứng sơ bộ. Trọng số lớp tăng nhỏ "
     f"({pt(CWC['point'], False)} điểm) nhưng dương ở cả ba hạt giống.", "1:00"),
    ("Phân tích lỗi", "Ma trận nhầm lẫn; recall theo kích thước.",
     "Lỗi chủ yếu là bỏ sót vật nhỏ: recall xe máy nhỏ chỉ 36,4%, ô tô nhỏ 8,3%, vì tập huấn luyện ít hộp nhỏ hơn tập kiểm thử. Nhầm "
     "lớp chủ yếu giữa ô tô, xe buýt và xe tải.", "0:45"),
    ("Hạn chế", "Bớt dữ liệu; khác cỡ mô hình; chạy một lần; SOICT Night đã tăng cường.",
     "Điểm tuyệt đối thấp hơn bản trước vì tập huấn luyện mất phần lớn ảnh camera; hai mô hình khác cỡ; phần lớn cấu hình chạy một lần; "
     "và bản SOICT Night trên Roboflow chỉ có ảnh đã tăng cường.", "0:45"),
    ("Kết luận và hướng tiếp", "3 ý kết luận; 3 hướng tiếp.",
     "Chia theo khung cảnh và chọn bằng tập xác thực sạch cho đánh giá đáng tin hơn; chống quên COCO là yếu tố chính; cần lặp lại "
     "nhiều hạt giống, kết hợp hai cách chống quên và so sánh mô hình cùng cỡ. Nhóm em xin cảm ơn hội đồng.", "0:45"),
]

QA = [
    ("Vì sao điểm bản này thấp hơn bản trước?",
     f"Do dữ liệu huấn luyện, không phải do mô hình. Trên đúng 1.500 ảnh cam_09 + cam_10 của bản trước, cùng công thức, YOLOv8s cơ sở "
     f"giảm từ 0,7895 xuống {f4(m('v5sc_baseline', 'test_s09s10_ngay'))} và Faster R-CNN từ 0,7916 xuống {f4(m('frcnn', 'test_s09s10_ngay'))}. "
     "Tập huấn luyện mất khoảng 55% ảnh camera (2.833 → 1.268 ảnh; bỏ Cần Thơ, VNv3 và chuyển cam_04/05/08 sang val/test) để có tập xác thực sạch và tập "
     "kiểm thử có ban đêm. Bản trước không bị thổi phồng do rò rỉ ở tập kiểm thử."),
    ("Bản trước tập kiểm thử đã sạch, vậy rò rỉ nằm ở đâu?",
     "Ở tập xác thực: toàn bộ 1.466 ảnh xác thực cũ chung khung cảnh với tập huấn luyện. Tập xác thực dùng để chọn điểm lưu và chọn mô "
     "hình, nên nó rò rỉ thì việc chọn không tin được; vì vậy bản trước phải chọn mô hình sau khi xem tập kiểm thử."),
    (f"Mức hơn {pt(SEL_FR['point'], False)} điểm có ý nghĩa không?",
     f"Khoảng tin cậy bootstrap {ci(SEL_FR['ci95'])} không chứa 0, nhưng nó chỉ tính việc chọn ảnh kiểm thử. Dao động giữa các hạt "
     f"giống lớn hơn: hiệu số giữa hai lượt đơn lẻ có độ lệch chuẩn khoảng {pt(PAIR_SD, False)} điểm. Vì vậy nhóm chỉ coi đây là bằng "
     "chứng sơ bộ, cần lặp lại nhiều hạt giống cho cả hai mô hình."),
    ("YOLO thắng vì kiến trúc tốt hơn à?",
     f"Không. Không có WiSE-FT, YOLOv8s-CW chỉ ngang Faster R-CNN ({pt(CW_FR['point'])} điểm) và mô hình cơ sở thua "
     f"({pt(B_FR['point'])} điểm). Lợi thế đến từ WiSE-FT, tức chống quên kiến thức COCO. Nhóm cũng chưa áp dụng chống quên cho Faster "
     "R-CNN, nên đây chưa phải so sánh kiến trúc."),
    ("WiSE-FT là gì, sao chỉ trộn backbone?",
     "WiSE-FT nội suy tuyến tính trọng số trước và sau tinh chỉnh, không cần train lại. Nhóm trộn backbone (lớp 0–9) với α = 0,3/0,5/0,7, "
     "giữ neck và đầu phát hiện 4 lớp, rồi tính lại BatchNorm trên 256 ảnh huấn luyện. Ở thử nghiệm trước, trộn cả neck làm hỏng mô hình (mAP gần 0 khi "
     "α ≤ 0,5) vì đầu phát hiện đã đổi sang 4 lớp."),
    ("α = 0,7 có phải chọn sau khi xem test không?",
     f"Không. α được chọn cùng quy tắc với mọi mô hình: mAP@0,5:0,95 trên tập xác thực. Mô hình WiSE-FT trên YOLOv8s-CW có test cao "
     f"hơn ({f4(m('wise_v5sc_cw_a0.7'))}) nhưng val thấp hơn nên không được chọn."),
    ("Vì sao Faster R-CNN tốt nhất ở epoch 5 mà vẫn train 30 epoch?",
     f"Để trả lời góp ý bản trước (8 epoch, tốt nhất ở epoch cuối). Với 30 epoch, mAP@0,5 trên tập xác thực đạt cao nhất ở epoch "
     f"{FR_BEST} ({f4(FR_VAL)}) rồi giảm dần, nên điểm lưu epoch {FR_BEST} được dùng. Như vậy ngân sách train không còn là lý do "
     "Faster R-CNN thua."),
    ("Vì sao loại Cần Thơ và VNv3?",
     "Nhóm ước lượng tỷ lệ xe thiếu nhãn bằng YOLOv8x: VNv3 36,5%, Cần Thơ 18,5%, so với 2,6–9,4% ở các nguồn giữ lại. Ngưỡng 15% đặt "
     "trước khi xem kết quả; xem trực quan cũng xác nhận nhiều xe rõ nhưng không có nhãn."),
    ("Có rò rỉ giữa các tập không, kiểm tra thế nào?",
     "Ba lớp kiểm tra: không khung cảnh nào và không tên tệp nào ở hai tập; băm ảnh dHash 256 bit không có cặp nào khoảng cách Hamming "
     "≤ 20 (nhỏ nhất 59 giữa val và train, 43 giữa test và train); VN Aerial so MD5 không trùng ảnh nào."),
    ("Ảnh SOICT Night đã tăng cường thì ảnh hưởng gì?",
     "Bản trên Roboflow chỉ có ảnh đã tăng cường (độ sáng ±20%, xoay ±10° theo hộp nhãn). Mỗi khung hình chỉ giữ một bản nên không gây "
     "trùng giữa các tập, nhưng ảnh đêm có thể là bản đã biến đổi; kết quả S04 ban đêm cần kiểm tra lại với ảnh gốc. Nhóm đã ghi trong bài."),
    ("Trọng số lớp có tác dụng không?",
     f"Có nhưng nhỏ: trung bình {pt(CWC['point'])} điểm {ci(CWC['ci95'])}, dương ở cả ba hạt giống "
     f"({', '.join(pt(x) for x in CC['per_seed_test_diff_cw05_minus_cw0'])}). Phần lớn mức tăng của YOLOv8s-CW so với cơ sở đến từ việc "
     f"tinh chỉnh thêm ({pt(FT_T['point'])} điểm), nên mới cần lượt đối chứng."),
    ("Tốc độ đo trên mô hình nào?",
     "Đo ở đúng chế độ chấm độ chính xác, batch 1, cùng GPU, cùng phiên, trên 1.500 ảnh camera SOICT: YOLOv8s 6,66 ms/ảnh, Faster R-CNN 42,36 ms, nhanh hơn khoảng "
     "6,4 lần. Mọi điểm lưu YOLOv8s (kể cả sau WiSE-FT) có cùng kiến trúc và kích thước ảnh nên độ trễ không phụ thuộc trọng số."),
    ("Sao không dùng YOLOv8 lớn hơn hoặc mô hình mới hơn?",
     "Giới hạn GPU 12 GB và thời gian; trọng tâm bài là quy trình đánh giá và chống quên, không phải tìm mô hình mạnh nhất. So sánh cùng "
     "cỡ (YOLOv8 lớn hơn hoặc Faster R-CNN backbone nhỏ) là hướng tiếp theo đã nêu trong bài."),
    ("Tái lập kết quả thế nào?",
     "Code dựng dữ liệu, huấn luyện, chấm điểm và sinh số liệu bài báo nằm trong kho mã của nhóm; 21 điểm lưu có mã SHA-256 trên GitHub "
     "Release (docs/paper/CHECKPOINTS_v5.md). Các số kết quả trong bài được sinh tự động từ tệp kết quả; số mô tả dữ liệu và tốc độ đã được đối chiếu lại với tệp gốc."),
    ("Nhóm có dùng AI không?",
     "Có, để biên tập phần Abstract tiếng Anh và một số đoạn văn, như đã ghi trong Lời cảm ơn. Thí nghiệm, số liệu và kết luận do nhóm "
     "chạy, kiểm tra và chịu trách nhiệm."),
    ("Tỷ lệ chia train / val / test là bao nhiêu, sao tập kiểm thử lớn vậy?",
     f"Theo số ảnh: {th(ST['train']['images'])} / {th(ST['val']['images'])} / {th(ST['test']['images'])}, khoảng "
     f"{_pc(ST['train']['images'], N_IMG)} / {_pc(ST['val']['images'], N_IMG)} / {_pc(ST['test']['images'], N_IMG)}. Tỷ lệ này do ràng buộc "
     "chia theo khung cảnh: cả khung cảnh phải nằm trọn trong một tập, và muốn tập kiểm thử có ban đêm thì phải đưa S04, khung cảnh đêm "
     f"duy nhất còn lại, vào kiểm thử. Theo số hộp, kiểm thử chiếm {_pc(ST['test']['boxes'], N_BOX)} vì cam_09 và cam_10 là ngã tư đông "
     f"xe (khoảng {round(ST['test']['boxes'] / ST['test']['images'])} hộp mỗi ảnh), còn tập huấn luyện có {th(G_TR['v10'])} ảnh v10 chỉ "
     "1–2 xe mỗi ảnh. Khoảng 95% số hộp kiểm thử vẫn là 1.500 ảnh kiểm thử của bản trước."),
    ("Sao không đưa cam_10 về tập huấn luyện cho tập huấn luyện lớn hơn?",
     "Làm được và không rò rỉ, vì S10 là khung cảnh riêng; chỉ không được tách một phần cam_10, vì các khung hình liên tiếp gần như "
     "trùng nhau. Nhóm không làm vì ba lý do: giữ nguyên 1.500 ảnh kiểm thử cũ để so với bản trước trên cùng ảnh; tập kiểm thử sẽ chỉ "
     "còn hai khung cảnh, trong đó cam_09 chiếm khoảng 93% số hộp; và đổi cách chia sau khi đã thấy điểm thấp là chỉnh theo tập kiểm thử. "
     "Đây là thí nghiệm phụ hợp lý để kiểm chứng giả thuyết thiếu dữ liệu camera."),
    ("Nhãn của tập kiểm thử có bị thiếu không?",
     "Có thể. Trên ảnh SOICT 2024 ban ngày, YOLOv8x đề xuất khoảng 9% xe không có nhãn (chưa duyệt bằng mắt); tập kiểm thử cùng nguồn "
     "nhưng chưa được kiểm tra riêng. Nếu thiếu nhãn, dự đoán đúng bị tính là sai, nên điểm tuyệt đối của mọi mô hình thấp hơn thực tế; "
     "so sánh giữa các mô hình trên cùng tập ít bị ảnh hưởng hơn nhưng không loại trừ hẳn. Nhóm đã nêu trong mục hạn chế."),
    ("Tính mới của bài là gì?",
     "Bài không đề xuất kiến trúc mới. Đóng góp gồm: quy trình đánh giá trên dữ liệu camera Việt Nam chia theo khung cảnh, chọn mô hình "
     "bằng tập xác thực sạch theo quy tắc đặt trước; chỉ ra lợi thế của YOLOv8s so với Faster R-CNN đến từ chống quên kiến thức COCO "
     "chứ không từ kiến trúc; cho thấy hai cách chống quên tác động hai phía (WiSE-FT giúp trong miền, trộn ảnh COCO giúp ngoài miền); "
     "và định lượng dao động theo hạt giống, cho thấy mức chênh 2–3 điểm chưa đủ để xếp hạng mô hình."),
    ("Mất bao nhiêu tài nguyên?",
     f"Khoảng {h1(GPU_H)} giờ GPU cho huấn luyện: YOLOv8s {h1(YOLO_H)} giờ trên RTX 3500 Ada Laptop; Faster R-CNN {h1(FR_T4_H)} giờ trên "
     f"Colab T4 (epoch 1–11) và {h1(FR_LOC_H)} giờ trên máy (epoch 12–{EP['frcnn']['epochs_run']})."),
]


def build_talk():
    doc = new_doc(11)
    para(doc, "Tập thuyết minh trước hội đồng – Bài báo SSRC v5, Nhóm 02", bold=True, size=15, after=4)
    para(doc, "Kịch bản trình bày theo từng slide, câu hỏi hội đồng có thể hỏi kèm gợi ý trả lời, và số liệu cần nhớ. Thời lượng "
              "gợi ý khoảng 12 phút; chỉnh theo quy định của hội đồng.", italic=True, color=GREY, after=10)

    doc.add_heading("1. Thông điệp chính (nói được trong 30 giây)", 1)
    for t in [
        "Bài đánh giá YOLOv8s và Faster R-CNN trên dữ liệu camera Việt Nam chia theo khung cảnh, chọn mô hình bằng tập xác thực sạch.",
        f"YOLOv8s sau WiSE-FT cao hơn Faster R-CNN {pt(SEL_FR['point'], False)} điểm mAP@0,5 trong miền, ngang ngoài miền, nhanh hơn "
        "khoảng 6,4 lần; lợi thế đến từ chống quên COCO chứ không từ kiến trúc.",
        f"Mức hơn này còn sơ bộ vì dao động giữa các hạt giống tới {pt(SEED_RNG, False)} điểm; bài nói rõ điều đó.",
    ]:
        bullet(doc, t)

    doc.add_heading("2. Kịch bản theo slide", 1)
    tot = 0
    for i, (title, show, say, tm) in enumerate(SLIDES, 1):
        mm, ss = map(int, tm.split(":")); tot += mm * 60 + ss
        doc.add_heading(f"Slide {i}. {title}  ({tm})", 2)
        rich(doc, [("Trên slide: ", True), (show, False)])
        rich(doc, [("Lời thuyết minh: ", True), (say, False)], after=6)
    para(doc, f"Tổng thời lượng gợi ý: {tot // 60} phút {tot % 60:02d} giây.", italic=True, color=GREY)

    doc.add_heading("3. Câu hỏi hội đồng có thể hỏi", 1)
    for i, (q, a) in enumerate(QA, 1):
        rich(doc, [(f"H{i}. {q}", True)], after=1)
        rich(doc, [("Trả lời: ", True), (a, False)], after=7)

    doc.add_heading("4. Số liệu cần nhớ", 1)
    table(doc, ["Nội dung", "Giá trị"], [
        ["Bộ V5_scene", f"{th(N_ALL)} ảnh: train {th(ST['train']['images'])}, val {th(ST['val']['images'])}, "
                        f"test {th(ST['test']['images'])} ({th(ST['test']['boxes'])} hộp)"],
        ["Nguồn bị loại", f"Cần Thơ {DROP['cantho']} ảnh (18,5% thiếu nhãn), VNv3 {DROP['vnv3']} ảnh (36,5%)"],
        ["Mô hình được chọn", f"WiSE-FT trên cơ sở, α = 0,7; val mAP@0,5:0,95 {f4(M[SEL]['val_mAP50_95'])}"],
        ["Test mAP@0,5", f"{f4(m(SEL))} so với Faster R-CNN {f4(m('frcnn'))}: {pt(SEL_FR['point'])} {ci(SEL_FR['ci95'])}"],
        ["VN Aerial mAP@0,5", f"{f4(m(SEL, 'aerial'))} so với {f4(m('frcnn', 'aerial'))}: {pt(SEL_FR_A['point'])} "
                              f"{ci(SEL_FR_A['ci95'])} – ngang"],
        ["Không có WiSE-FT", f"YOLOv8s-CW {pt(CW_FR['point'])} (ngang); cơ sở {pt(B_FR['point'])} (thua)"],
        ["WiSE-FT", f"{pt(WISE['point'])} điểm test {ci(WISE['ci95'])}"],
        ["Trộn 2.000 ảnh COCO", f"{pt(COCO_A['point'])} điểm VN Aerial {ci(COCO_A['ci95'])}; {pt(COCO_T['point'])} điểm test"],
        ["Tinh chỉnh thêm", f"{pt(FT_T['point'])} điểm test, {pt(FT_A['point'])} điểm VN Aerial"],
        ["Trọng số lớp", f"{pt(CWC['point'])} {ci(CWC['ci95'])}, dương cả 3 hạt giống"],
        ["Dao động hạt giống (test)", f"{f4(min(SEEDS))}–{f4(max(SEEDS))}, chênh {pt(SEED_RNG, False)} điểm; độ lệch chuẩn hiệu số "
                                      f"khoảng {pt(PAIR_SD, False)}"],
        ["Faster R-CNN", f"{EP['frcnn']['epochs_run']} epoch, tốt nhất epoch {FR_BEST} (val mAP@0,5 {f4(FR_VAL)})"],
        ["So với bản trước (cam_09 + cam_10)", f"cơ sở 0,7895 → {f4(m('v5sc_baseline', 'test_s09s10_ngay'))}; Faster R-CNN 0,7916 → "
                                               f"{f4(m('frcnn', 'test_s09s10_ngay'))}"],
        ["Tốc độ, kích thước", "6,66 ms so với 42,36 ms (6,4 lần); 11,1 so với 41,4 triệu tham số"],
        ["Tài nguyên", f"khoảng {h1(GPU_H)} giờ GPU huấn luyện"],
    ], [5.5, 11.5])
    TT.mkdir(parents=True, exist_ok=True)
    doc.save(TT / "ThuyetMinh_HoiDong.docx")


# ------------------------------------------------------------------ 3. gom thu muc
FILES = {
    "01_BaiBao_v5.pdf": "Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v5.pdf",
    "01_BaiBao_v5.docx": "Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v5.docx",
    "02_BaiBao_v5_DanhDau.pdf": "Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v5_danhdau.pdf",
    "03_PhanHoi_PhanBien_v5.pdf": "PhanHoi_PhanBien_v5.pdf",
    "03_PhanHoi_PhanBien_v5.docx": "PhanHoi_PhanBien_v5.docx",
    "04_BangSoSanh_v4_v5.pdf": "Nhom02_BangSoSanh_v4_v5.pdf",
}


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for dst, src in FILES.items():
        shutil.copy2(P / src, OUT / dst)
    build_letter()
    build_talk()
    (OUT / "DOC_TRUOC.txt").write_text(
        "Bộ nộp cô – bài báo SSRC v5, Nhóm 02 (02/12/2026)\n\n"
        "GỬI CÔ:\n"
        "  01_BaiBao_v5.pdf / .docx        bài báo bản sạch (8 trang)\n"
        "  02_BaiBao_v5_DanhDau.pdf        tô vàng phần mới hoặc đã sửa so với bản nộp 22/11\n"
        "  03_PhanHoi_PhanBien_v5.pdf      thư trả lời hai người đánh giá\n"
        "  04_BangSoSanh_v4_v5.pdf         bảng từng chỗ sửa, có cả phần bị xóa của bản cũ\n"
        "  05_ThuGuiCo.docx / .txt         thư tóm tắt đã cải thiện gì (.txt để dán vào email)\n\n"
        "CHUẨN BỊ THUYẾT TRÌNH:\n"
        "  ThuyetTrinh_HoiDong/ThuyetMinh_HoiDong.docx   kịch bản theo slide, câu hỏi hội đồng, số liệu cần nhớ\n\n"
        "Tài liệu nội bộ của nhóm (không cần gửi cô) vẫn ở docs/paper/: Nhom02_VanDe_KetQua_v4_v5.docx, "
        "Nhom02_PhuongPhap_ThongSo_v5.docx, CHECKPOINTS_v5.md.\n"
        "Thư mục này được sinh lại bằng: python scripts/report/build_bo_nop_v5.py\n", encoding="utf-8")
    print("OK ->", OUT)
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(" ", f.relative_to(OUT), f"{f.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
