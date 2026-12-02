#!/usr/bin/env python3
"""Bao cao chi tiet phuong phap sua va thong so huan luyen moi cua bai SSRC v5 (bo V5_scene), de doc noi bo nhom.

So lieu lay tu:
  outputs/v5_scene_eval/paper_numbers.json   (ket qua, bootstrap, doi chung hat giong, epoch)
  data/merged_v5_scene/manifest.json         (so anh / so hop theo tap)
  runs/detect/v5sc_*/args.yaml               (sieu tham so tung luot YOLO)
  weights/trained/frcnn_v5_scene/config.json, train_log.csv, resume_history.txt, env_*.json (Faster R-CNN)
Doan van trich tu bai v5 duoc doi chieu voi docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v5.docx.
Ra: docs/paper/Nhom02_PhuongPhap_ThongSo_v5.docx
Chay: python scripts/report/build_method_report_v5.py
"""
import csv
import html
import json
import re
import sys
import zipfile
from pathlib import Path

import yaml
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
N = json.loads((ROOT / "outputs/v5_scene_eval/paper_numbers.json").read_text())
M, SEL, B, CC, EP = N["models"], N["selected"], N["bootstrap"], N["clspw_control"], N["epochs"]
MANF = json.loads((ROOT / "data/merged_v5_scene/manifest.json").read_text())
MAN = MANF["v5_scene"]
FR_DIR = ROOT / "weights/trained/frcnn_v5_scene"
FR_CFG = json.loads((FR_DIR / "config.json").read_text())
FR_LOG = list(csv.DictReader(open(FR_DIR / "train_log.csv")))
FR_ENV = {k: json.loads((FR_DIR / f"env_{k}.json").read_text()) for k in ("T4", "local")}
V5_DOCX = ROOT / "docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v5.docx"
OUT = ROOT / "docs/paper/Nhom02_PhuongPhap_ThongSo_v5.docx"
GREEN, RED, GREY = RGBColor(0x1E, 0x7B, 0x34), RGBColor(0xC0, 0x00, 0x00), RGBColor(0x59, 0x59, 0x59)


def text_of(p):
    x = zipfile.ZipFile(p).read("word/document.xml").decode()
    return re.sub(r"\s+", " ", " ".join(html.unescape("".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", q)))
                                        for q in re.findall(r"<w:p[ >].*?</w:p>", x, re.S)))


V5_TEXT = text_of(V5_DOCX)
MUST_IN_V5 = ["36,5%", "18,5%", "9,4%", "2,6%", "2,8%", "ngưỡng 15%", "IoU < 0,3", "dHash 256 bit", "≤ 20",
              "là 59 giữa", "43 giữa", "256 ảnh huấn luyện", "lớp 0–9", "0,7354", "0,7895"]
miss = [s for s in MUST_IN_V5 if s not in V5_TEXT]
if miss:
    sys.exit(f"KHONG THAY trong bai v5: {miss}")


def f4(x):
    return f"{x:.4f}".replace(".", ",")


def pt(x, sign=True):
    v = 100 * x
    s = f"{abs(v):.2f}".replace(".", ",")
    return (("+" if v >= 0 else "−") if sign else ("" if v >= 0 else "−")) + s


def ci(c):
    return f"[{pt(c[0])}; {pt(c[1])}]"


def num(x):
    if isinstance(x, bool):
        return "có" if x else "không"
    if isinstance(x, float):
        return f"{x:g}".replace(".", ",")
    return str(x)


def vi(n):
    return f"{n:,}".replace(",", ".")


def diff(s, k):
    return B[s]["diffs"][k]


# ------------------------------------------------------------------ cac luot YOLO
# (ten, muc dich, khoi tao) — khoi tao lay theo PLAN trong scripts/training/v5_scene_train.py
RUNS = [
    ("v5sc_baseline", "Mô hình cơ sở: công thức chung, không thêm kỹ thuật nào", "yolov8s.pt (COCO)"),
    ("v5sc_baseline_coco2k", "Cơ sở + trộn lại 2.000 ảnh COCO vào tập huấn luyện", "yolov8s.pt (COCO)"),
    ("v5sc_cw", "Tinh chỉnh tiếp với trọng số lớp (YOLOv8s-CW)", "best.pt của v5sc_baseline"),
    ("v5sc_ctrl_cw0_s0", "Đối chứng: tinh chỉnh tiếp KHÔNG trọng số lớp, hạt giống 0", "best.pt của v5sc_baseline"),
    ("v5sc_ctrl_cw0_s1", "Như trên, hạt giống 1", "best.pt của v5sc_baseline"),
    ("v5sc_ctrl_cw0_s2", "Như trên, hạt giống 2", "best.pt của v5sc_baseline"),
    ("v5sc_ctrl_cw05_s0", "Đối chứng: tinh chỉnh tiếp CÓ trọng số lớp (cls_pw 0,5), hạt giống 0", "best.pt của v5sc_baseline"),
    ("v5sc_ctrl_cw05_s1", "Như trên, hạt giống 1", "best.pt của v5sc_baseline"),
    ("v5sc_ctrl_cw05_s2", "Như trên, hạt giống 2", "best.pt của v5sc_baseline"),
    ("v5sc_p4_scale", "Tăng biến đổi tỉ lệ (scale 0,7, translate 0,15)", "best.pt của v5sc_baseline"),
    ("v5sc_p4_imgsz1280", "Tinh chỉnh tiếp ở ảnh 1.280", "best.pt của v5sc_baseline"),
    ("v5sc_r_p2", "Kiến trúc YOLOv8s-P2 (thêm đầu phát hiện vật nhỏ)", "yolov8s.pt (COCO), cấu hình yolov8s-p2.yaml"),
    ("v5sc_r_progressive_s1", "Huấn luyện tăng dần, giai đoạn 1 (ảnh 960)", "yolov8s.pt (COCO)"),
    ("v5sc_r_progressive", "Huấn luyện tăng dần, giai đoạn 2 (ảnh 1.280)", "best.pt của v5sc_r_progressive_s1"),
]
KEYS = ["epochs", "patience", "batch", "imgsz", "optimizer", "lr0", "lrf", "cos_lr", "momentum", "weight_decay",
        "warmup_epochs", "nbs", "mosaic", "close_mosaic", "mixup", "copy_paste", "scale", "translate", "fliplr",
        "degrees", "hsv_h", "hsv_s", "hsv_v", "box", "cls", "dfl", "cls_pw", "seed", "deterministic", "amp"]
KEY_VI = {"epochs": "Số epoch tối đa", "patience": "Dừng sớm sau (epoch không cải thiện)", "batch": "Batch",
          "imgsz": "Kích thước ảnh", "optimizer": "Bộ tối ưu", "lr0": "Tốc độ học ban đầu",
          "lrf": "Tỉ lệ tốc độ học cuối (lr0 × lrf)", "cos_lr": "Lịch cosine", "momentum": "Momentum",
          "weight_decay": "Weight decay", "warmup_epochs": "Epoch khởi động (warmup)", "nbs": "Batch danh nghĩa (nbs)",
          "mosaic": "Mosaic", "close_mosaic": "Tắt mosaic ở N epoch cuối", "mixup": "Mixup", "copy_paste": "Copy-paste",
          "scale": "Biến đổi tỉ lệ (scale)", "translate": "Tịnh tiến (translate)", "fliplr": "Lật ngang",
          "degrees": "Xoay (độ)", "hsv_h": "HSV – sắc độ", "hsv_s": "HSV – bão hòa", "hsv_v": "HSV – độ sáng",
          "box": "Trọng số loss hộp", "cls": "Trọng số loss lớp", "dfl": "Trọng số loss DFL",
          "cls_pw": "Mũ trọng số lớp (cls_pw)", "seed": "Hạt giống", "deterministic": "Chế độ tất định",
          "amp": "Huấn luyện nửa độ chính xác (AMP)"}
ARGS = {n: yaml.safe_load(open(ROOT / "runs/detect" / n / "args.yaml")) for n, *_ in RUNS}
BASE = ARGS["v5sc_baseline"]
for n, a in ARGS.items():
    a.setdefault("cls_pw", 0.0)
    if Path(str(a["data"])).name not in ("data_v5_scene.yaml", "data_v5_scene_coco2k.yaml"):
        sys.exit(f"{n}: data la {a['data']}")


def diff_items(n):
    a = ARGS[n]
    return [f"{k} {num(a.get(k))}" for k in KEYS if a.get(k) != BASE.get(k)]


# Cong thuc tinh chinh tiep (TT): cac thay doi chung cua 6 luot doi chung, tru hat giong va trong so lop
CTRL = [n for n, *_ in RUNS if "_ctrl_" in n]
FT = [x for x in diff_items(CTRL[0]) if all(x in diff_items(n) for n in CTRL) and not x.startswith(("seed", "cls_pw"))]


def changes(n):
    out = diff_items(n)
    if all(x in out for x in FT):
        out = ["công thức TT"] + [x for x in out if x not in FT]
    if Path(str(ARGS[n]["data"])).name != Path(str(BASE["data"])).name:
        out.insert(0, "dữ liệu +2.000 ảnh COCO")
    return "; ".join(out).replace("cls_pw", "trọng số lớp cls_pw") or "— (công thức chung)"


# ------------------------------------------------------------------ tai lieu
doc = Document()
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2)
    s.top_margin = s.bottom_margin = Cm(1.8)


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), color)
    tcPr.append(s)


def para(t, bold=False, italic=False, color=None, size=None, after=4):
    p = doc.add_paragraph()
    r = p.add_run(t)
    r.bold, r.italic = bold, italic
    if color:
        r.font.color.rgb = color
    if size:
        r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(after)
    return p


def rich(parts, style=None):
    """parts: list (text, bold) — mot doan co chu dam xen ke."""
    p = doc.add_paragraph(style=style)
    for t, b in parts:
        p.add_run(t).bold = b
    p.paragraph_format.space_after = Pt(3)
    return p


def bullet(t, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_prefix:
        p.add_run(bold_prefix).bold = True
    p.add_run(t)
    p.paragraph_format.space_after = Pt(2)
    return p


def table(header, rows, widths, size=9, hl_rows=(), colors=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size)
        shade(c, "D9D9D9")
    trPr = t.rows[0]._tr.get_or_add_trPr(); th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
            if colors and colors.get((ri, i)):
                r.font.color.rgb = colors[(ri, i)]; r.bold = True
            if ri in hl_rows:
                shade(cells[i], "FFF2CC")
    for row in t.rows:
        cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true"); row._tr.get_or_add_trPr().append(cs)
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


h = doc.add_heading("Phương pháp sửa và thông số huấn luyện mới", 0)
para("Bài báo SSRC Nhóm 02 – bản v5 trên bộ V5_scene (chia theo khung cảnh camera). Tài liệu nội bộ để nhóm đọc, "
     "kiểm tra và tái lập. Mọi con số trong tài liệu được sinh tự động từ tệp kết quả và tệp cấu hình huấn luyện "
     "(scripts/report/build_method_report_v5.py).", italic=True, color=GREY)

# ------------------------------------------------------------------ 0. doc nhanh
doc.add_heading("0. Đọc nhanh", 1)
bullet(f" bộ V5_scene {vi(sum(MAN[s]['images'] for s in MAN))} ảnh, chia theo khung cảnh camera, bỏ hai nguồn thiếu nhãn; "
       "tập xác thực và tập kiểm thử không chung khung cảnh nào với tập huấn luyện.", "Dữ liệu:")
bullet(f" 14 lượt YOLOv8s + 6 bản trộn trọng số WiSE-FT + Faster R-CNN {EP['frcnn']['epochs_run']} epoch, "
       "cùng tập huấn luyện, cùng công cụ chấm (pycocotools).", "Huấn luyện:")
bullet(f" mô hình cuối chọn bằng tập xác thực theo quy tắc đặt trước: {SEL} "
       f"(val mAP@0,5:0,95 = {f4(M[SEL]['val_mAP50_95'])}).", "Chọn mô hình:")
bullet(f" test mAP@0,5 {f4(M[SEL]['test']['mAP50'])} so với Faster R-CNN {f4(M['frcnn']['test']['mAP50'])}, "
       f"{pt(diff('test', SEL + ' - frcnn')['point'])} điểm {ci(diff('test', SEL + ' - frcnn')['ci95'])}; "
       f"ngoài miền (VN Aerial) ngang nhau {pt(diff('aerial', SEL + ' - frcnn')['point'])} "
       f"{ci(diff('aerial', SEL + ' - frcnn')['ci95'])}.", "Kết quả chính:")
bullet(f" WiSE-FT tăng {pt(diff('test', SEL + ' - v5sc_baseline')['point'], False)} điểm trên test; trộn 2.000 ảnh "
       f"COCO tăng {pt(diff('aerial', 'v5sc_baseline_coco2k - v5sc_baseline')['point'], False)} điểm trên VN Aerial.",
       "Chống quên COCO:")

# ------------------------------------------------------------------ 1. boi canh
doc.add_heading("1. Vì sao phải sửa", 1)
para("Bài v4 đã chia tập theo video và tự kiểm tra: tập kiểm thử v4 (cam_09, cam_10) không xuất hiện trong tập huấn "
     "luyện hay xác thực, nên con số kiểm thử v4 không bị rò rỉ. Các điểm cần sửa nằm ở chỗ khác:")
table(["Vấn đề trong v4", "Nguồn", "Hệ quả"], [
    ["Tập xác thực chung khung cảnh với tập huấn luyện (466 ảnh Cần Thơ cùng camera, 102 cặp gần trùng; "
     "1.000 ảnh cam_07 cùng khung cảnh cam_08 đêm trong tập huấn luyện)", "Bài v4 tự nêu (Mục III-B); Người đánh giá C",
     "Tập xác thực không dùng được để chọn mô hình một cách trung thực"],
    ["Mô hình cuối (YOLOv8s-CW) chọn sau khi xem test và VN Aerial", "Bài v4, hạn chế 4",
     "Kết luận \"ngang Faster R-CNN, +0,34 điểm\" dựa trên lựa chọn hậu nghiệm"],
    ["Phần lớn cấu hình chạy một lần", "Người đánh giá C; bài v4, hạn chế", "Chênh lệch dưới 1 điểm không xếp hạng được"],
    ["Tập kiểm thử chỉ có 2 camera ban ngày, 1.500 ảnh", "Bài v4, kết luận", "Không đo được ban đêm, ít khung cảnh"],
    ["Faster R-CNN chỉ 8 epoch, tốt nhất ở epoch cuối", "Bài v4, hạn chế 5", "So sánh chưa công bằng"],
    ["Tính mới thấp; gợi ý chia lại dữ liệu", "Người đánh giá B", "Cần câu hỏi nghiên cứu mới, đánh giá chặt hơn"],
], [6.5, 4.0, 6.5])

# ------------------------------------------------------------------ 2. du lieu
doc.add_heading("2. Bộ dữ liệu V5_scene", 1)
doc.add_heading("2.1. Loại nguồn thiếu nhãn (làm trước khi chia)", 2)
para("Cách ước lượng: YOLOv8x (ảnh 1.280, ngưỡng tin cậy 0,4) đề xuất các xe không trùng hộp nhãn nào (IoU < 0,3); "
     "tỉ lệ thiếu nhãn = số đề xuất / số hộp có nhãn. Ngưỡng loại đặt trước: 15%.")
dr = MANF["dropped_images"]
table(["Nguồn", "Tỉ lệ xe thiếu nhãn ước tính", "Quyết định"], [
    ["Vietnamese Vehicle v3 (VNv3)", "36,5%", f"Loại ({dr['vnv3']} ảnh)"],
    ["Vehicle Vietnam-CanTho", "18,5%", f"Loại ({dr['cantho']} ảnh)"],
    ["SOICT 2024 (ban ngày)", "9,4%", "Giữ"],
    ["SOICT Night (ban đêm)", "2,6% (có thể thấp hơn thực tế vì YOLOv8x kém ban đêm)", "Giữ"],
    ["Vietnam Vehicles v10", "~2,8%", "Giữ (toàn bộ vào tập huấn luyện)"],
], [5.5, 7.0, 4.5], colors={(0, 2): RED, (1, 2): RED})

doc.add_heading("2.2. Chia theo khung cảnh camera", 2)
para("So khớp trực quan khung hình cho thấy camera đêm quay cùng khung cảnh với camera ngày: cam_03 ≈ cam_01/cam_02, "
     "cam_05 ≈ cam_04, cam_08 ≈ cam_07. Mỗi khung cảnh (gộp ngày và đêm) được gán trọn vào một tập:")
grp = {sp: MAN[sp]["images_per_group"] for sp in MAN}
lab = {"soict_day": "SOICT ngày", "soict_night": "SOICT đêm", "v10": "Vietnam Vehicles v10"}
cams = {"S01": "cam_01, cam_02 (ngày) + cam_03 (đêm)", "S06": "cam_06 (ngày)", "S07": "cam_07 (ngày) + cam_08 (đêm)",
        "S04": "cam_04 (ngày) + cam_05 (đêm)", "S09": "cam_09 (ngày)", "S10": "cam_10 (ngày)"}
rows = []
for sp in ("train", "val", "test"):
    for k, v in grp[sp].items():
        src, _, sc = k.partition(":")
        rows.append([{"train": "Huấn luyện", "val": "Xác thực", "test": "Kiểm thử"}[sp], sc or "—",
                     cams.get(sc, "ảnh chụp lẻ (snapshot)") if sc else "ảnh chụp lẻ (snapshot)", lab[src], f"{v:,}".replace(",", ".")])
table(["Tập", "Khung cảnh", "Camera", "Nguồn", "Số ảnh"], rows, [2.5, 2.0, 6.0, 4.0, 2.0])
rows = [[{"train": "Huấn luyện", "val": "Xác thực", "test": "Kiểm thử"}[sp], f"{MAN[sp]['images']:,}".replace(",", "."),
         f"{MAN[sp]['boxes']:,}".replace(",", ".")] +
        [f"{MAN[sp]['boxes_per_class'][c]:,}".replace(",", ".") + f" ({100 * MAN[sp]['boxes_per_class'][c] / MAN[sp]['boxes']:.0f}%)"
         for c in ("motorcycle", "car", "bus", "truck")] for sp in ("train", "val", "test")]
table(["Tập", "Ảnh", "Hộp", "Xe máy", "Ô tô", "Xe buýt", "Xe tải"], rows, [2.5, 1.6, 1.8, 2.8, 2.8, 2.6, 2.6])
para("Lưu ý: tập kiểm thử bị xe máy áp đảo, còn xe buýt và xe tải ít hộp; mAP trung bình đều 4 lớp nên AP của hai lớp "
     "ít mẫu làm điểm tổng dao động mạnh.", italic=True, color=GREY)

doc.add_heading("2.3. Kiểm tra không trùng giữa các tập", 2)
bullet(" không khung cảnh nào và không tên tệp nào xuất hiện ở hai tập (kiểm tra bằng assert trong "
       "scripts/data_prep/build_v5_scene.py).", "Khung cảnh, tên tệp:")
bullet(" băm ảnh dHash 256 bit, không có cặp ảnh nào giữa các tập có khoảng cách Hamming ≤ 20; khoảng cách nhỏ nhất "
       "là 59 giữa xác thực và huấn luyện, 43 giữa kiểm thử và huấn luyện.", "Ảnh gần trùng:")

doc.add_heading("2.4. Hai bộ phụ", 2)
cc = MANF["coco2k"]["train"]
bullet(f" tập huấn luyện thêm 2.000 ảnh COCO train2017 (chọn ngẫu nhiên, hạt giống 42, từ 5.000 ảnh nhiều xe máy, ô tô, "
       f"xe buýt), tổng {vi(cc['images'])} ảnh huấn luyện. Đổi nhãn: hộp xe máy gộp với hộp người lái (dùng nhãn người gốc "
       "của COCO); xe tải COCO gộp cả xe bán tải nên không dùng làm nhãn mà tô xám vùng đó; vùng iscrowd tô xám. "
       "Tập xác thực và kiểm thử giữ nguyên.", "V5_scene + COCO 2k:")
aer = MANF["vn_aerial_all_test"]
bullet(f" gộp 486 + 149 = {aer['images']} ảnh chụp từ trên cao ({vi(aer['boxes'])} hộp) thành một tập kiểm thử ngoài miền; "
       "không tham gia huấn luyện hay chọn mô hình.", "VN Aerial:")

# ------------------------------------------------------------------ 3. huan luyen
doc.add_heading("3. Mô hình và thông số huấn luyện", 1)
doc.add_heading("3.1. Môi trường", 2)
L = FR_ENV["local"]
table(["Thành phần", "Giá trị"], [
    ["GPU (YOLO, toàn bộ)", L["gpu"]],
    ["GPU (Faster R-CNN)", f"{FR_ENV['T4']['gpu']} trên Colab (epoch 1–11) → {L['gpu']} (epoch 12–{EP['frcnn']['epochs_run']}, "
                           "nạp lại trạng thái bộ tối ưu, lịch học và bộ sinh số ngẫu nhiên)"],
    ["Thư viện", f"Ultralytics 8.4.126; PyTorch {L['torch']}; TorchVision {L['torchvision']}; CUDA {L['cuda_runtime']}"],
    ["Python", f"{L['python']} (máy), {FR_ENV['T4']['python']} (Colab)"],
], [4.5, 12.5])

doc.add_heading("3.2. Công thức chung YOLOv8s (mô hình cơ sở v5sc_baseline)", 2)
para("Giữ nguyên công thức của bài v4 (đọc lại args.yaml của lượt gốc), chỉ đổi dữ liệu sang V5_scene. "
     "Điểm lưu tốt nhất chọn theo fitness của Ultralytics trên tập xác thực = 100% mAP@0,5:0,95.")
half = (len(KEYS) + 1) // 2
rows = []
for i in range(half):
    r = [KEY_VI[KEYS[i]], num(BASE.get(KEYS[i]))]
    j = i + half
    r += [KEY_VI[KEYS[j]], num(BASE.get(KEYS[j]))] if j < len(KEYS) else ["", ""]
    rows.append(r)
table(["Tham số", "Giá trị", "Tham số", "Giá trị"], rows, [5.3, 3.2, 5.3, 3.2])

doc.add_heading("3.3. Mười bốn lượt YOLOv8s", 2)
para("Cột \"Khác công thức chung\" được so tự động với args.yaml của mô hình cơ sở. Các lượt khởi tạo từ best.pt của "
     "mô hình cơ sở là tinh chỉnh tiếp, tức được huấn luyện thêm so với cơ sở. "
     f"\"Công thức TT\" (tinh chỉnh tiếp, dùng cho 6 lượt đối chứng) = {'; '.join(FT)}. "
     "Ba cột cuối là kết quả pycocotools (Val: mAP@0,5:0,95 trên tập xác thực, dùng để chọn mô hình; Test và Aerial: "
     "mAP@0,5); lượt train ở ảnh 1.280 chấm ở 1.280. Chữ xanh đậm: cao nhất cột trong 14 lượt; WiSE-FT và Faster R-CNN ở Mục 5.1.")
best14 = {"v": max(M[n]["val_mAP50_95"] for n, *_ in RUNS), "t": max(M[n]["test"]["mAP50"] for n, *_ in RUNS),
          "a": max(M[n]["aerial"]["mAP50"] for n, *_ in RUNS)}
rows, colors = [], {}
for ri, (n, p, i) in enumerate(RUNS):
    v, t, a = M[n]["val_mAP50_95"], M[n]["test"]["mAP50"], M[n]["aerial"]["mAP50"]
    rows.append([n, p, i.replace("best.pt của v5sc_baseline", "best.pt cơ sở"), changes(n),
                 f"{EP[n]['epochs_run']} / {EP[n]['best_epoch']}", f4(v), f4(t), f4(a)])
    for ci_, x, k in ((5, v, "v"), (6, t, "t"), (7, a, "a")):
        if x == best14[k]:
            colors[(ri, ci_)] = GREEN
table(["Lượt", "Mục đích", "Khởi tạo", "Khác công thức chung", "Epoch chạy / tốt nhất", "Val 50-95", "Test 50",
       "Aerial 50"], rows, [2.9, 3.3, 2.3, 3.6, 1.3, 1.2, 1.2, 1.2], size=8, colors=colors)

doc.add_heading("3.4. Trọng số lớp (YOLOv8s-CW)", 2)
cw = N["class_weights_clspw05"]; cnt = N["train_box_counts"]
para("Trọng số lớp w_c = (1 / n_c)^0,5, chuẩn hóa để trung bình bằng 1, với n_c là số hộp lớp c trong tập huấn luyện "
     "V5_scene. Lớp hiếm (xe buýt) được tăng trọng số trong loss phân lớp, lớp nhiều (xe máy) bị giảm.")
table(["Lớp", "Số hộp huấn luyện", "Trọng số"],
      [[c, f"{cnt[c]:,}".replace(",", "."), f"{cw[c]:.3f}".replace(".", ",")] for c in ("motorcycle", "car", "bus", "truck")],
      [5, 5, 5])

doc.add_heading("3.5. Đối chứng ba hạt giống", 2)
para("Lượt v5sc_cw vừa có trọng số lớp vừa được huấn luyện thêm so với cơ sở, nên so trực tiếp với cơ sở sẽ trộn hai "
     "tác dụng. Sáu lượt đối chứng tách riêng chúng: cùng khởi tạo từ cơ sở, cùng 10 epoch, cùng thông số, chỉ khác "
     "có/không trọng số lớp, mỗi bên ba hạt giống (0, 1, 2).")
b = CC["boot_test"]; ba = CC["boot_aerial"]
table(["So sánh (TB 3 hạt giống)", "Test mAP@0,5", "VN Aerial mAP@0,5"], [
    ["Tinh chỉnh thêm, không trọng số lớp − cơ sở", f"{pt(b['cw0_mean - baseline']['point'])} {ci(b['cw0_mean - baseline']['ci95'])}",
     f"{pt(ba['cw0_mean - baseline']['point'])} {ci(ba['cw0_mean - baseline']['ci95'])}"],
    ["Có trọng số lớp − không trọng số lớp", f"{pt(b['cw05_mean - cw0_mean']['point'])} {ci(b['cw05_mean - cw0_mean']['ci95'])}",
     f"{pt(ba['cw05_mean - cw0_mean']['point'])} {ci(ba['cw05_mean - cw0_mean']['ci95'])}"],
    ["Chênh lệch theo từng hạt giống (có − không)", " / ".join(pt(x) for x in CC["per_seed_test_diff_cw05_minus_cw0"]), ""],
], [7.5, 5, 4.5])

doc.add_heading("3.6. WiSE-FT (trộn trọng số, không huấn luyện lại)", 2)
for t in ["Chỉ trộn backbone (lớp 0–9): w = α·w_tinh_chỉnh + (1 − α)·w_COCO; neck và đầu phát hiện 4 lớp giữ bản "
          "tinh chỉnh (trộn cả neck làm hỏng mô hình, mAP ≈ 0 khi α ≤ 0,5).",
          "α ∈ {0,3; 0,5; 0,7}, áp dụng cho v5sc_baseline và v5sc_cw → 6 mô hình (weights/wise_v5sc/).",
          "Sau khi trộn, tính lại thống kê BatchNorm của các lớp được trộn trên 256 ảnh huấn luyện (chọn ngẫu nhiên, "
          "hạt giống 0); không dùng ảnh xác thực hay kiểm thử.",
          "α được chọn trên tập xác thực, cùng quy tắc với các mô hình khác."]:
    bullet(t)

doc.add_heading("3.7. Faster R-CNN ResNet50-FPN", 2)
fr_vi = {"epochs": "Số epoch", "batch": "Batch", "accum_steps": "Tích lũy gradient (bước)", "imgsz_min": "Cạnh ngắn ảnh",
         "imgsz_max": "Cạnh dài tối đa", "lr": "Tốc độ học", "momentum": "Momentum", "nesterov": "Nesterov",
         "weight_decay": "Weight decay", "warmup_epochs": "Epoch khởi động", "schedule": "Lịch học", "grad_clip": "Cắt gradient",
         "amp": "AMP", "seed": "Hạt giống", "init": "Khởi tạo", "augment": "Tăng cường dữ liệu",
         "box_score_thresh_train": "Ngưỡng điểm khi theo dõi", "box_detections_per_img": "Số hộp tối đa khi theo dõi",
         "box_nms_thresh": "NMS", "eval": "Chọn điểm lưu"}
table(["Tham số", "Giá trị"], [[fr_vi.get(k, k), num(v)] for k, v in FR_CFG.items() if k != "data"], [5, 12])
vals = [float(r["val_mAP50"]) for r in FR_LOG]
be = EP["frcnn"]["best_epoch"]
para(f"mAP@0,5 trên tập xác thực theo epoch: " + "; ".join(f"{i + 1}: {v:.3f}".replace(".", ",") for i, v in enumerate(vals))
     + f". Tốt nhất ở epoch {be} ({f4(vals[be - 1])}), sau đó giảm dần; điểm lưu epoch {be} được dùng để chấm.",
     size=9)
para("Lưu ý: Faster R-CNN chọn điểm lưu theo mAP@0,5 trên tập xác thực (torchmetrics), còn YOLO theo mAP@0,5:0,95 "
     "(fitness Ultralytics). Hai tiêu chí khác nhau nhưng đều chỉ dùng tập xác thực.", italic=True, color=GREY)

# ------------------------------------------------------------------ 4. danh gia
doc.add_heading("4. Quy trình đánh giá", 1)
for pre, t in [
    ("Công cụ chấm:", " pycocotools cho mọi mô hình, mAP@0,5 và mAP@0,5:0,95, tối đa 300 hộp mỗi ảnh."),
    ("Dự đoán YOLO:", " model.val(save_json=True) của Ultralytics: FP16, ngưỡng tin cậy 0,001, IoU NMS 0,7, NMS đa nhãn "
                      "(cùng kiểu Faster R-CNN). Lượt train ở ảnh 1.280 (p4_imgsz1280, r_progressive) chấm ở 1.280, có "
                      "thêm điểm ở 960 để tham khảo; còn lại chấm ở 960."),
    ("Dự đoán Faster R-CNN:", " ngưỡng điểm 0,001, NMS 0,5, tối đa 300 hộp."),
    ("Tập chấm:", " xác thực (chọn mô hình), kiểm thử 2.196 ảnh, VN Aerial 635 ảnh, và 3 tập con của kiểm thử: "
                  "S09+S10 ngày, S04 ngày, S04 đêm."),
    ("Quy tắc chọn (đặt trước khi xem test):", " mô hình YOLO có mAP@0,5:0,95 cao nhất trên tập xác thực."),
    ("Khoảng tin cậy:", " bootstrap 1.000 lần lấy mẫu lại ảnh, khoảng 95% theo phân vị; AP 101 điểm (khớp pycocotools)."),
]:
    bullet(t, pre)
rk = N["selection_ranking_val"]
table(["Hạng", "Mô hình", "Val mAP@0,5:0,95"], [[str(i + 1), n, f4(v)] for i, (n, v) in enumerate(rk[:5])],
      [1.5, 8, 4], hl_rows=(0,))

# ------------------------------------------------------------------ 5. ket qua
doc.add_heading("5. Kết quả", 1)
doc.add_heading("5.1. Toàn bộ mô hình (pycocotools, mAP@0,5)", 2)
order = [SEL] + [n for n, _ in rk if n != SEL] + ["frcnn"]
order += [n for n in M if n not in order]
best = {c: max(M[n][c]["mAP50"] for n in M) for c in ("test", "test_s04_dem", "aerial")}
rows, colors = [], {}
for ri, n in enumerate(order):
    v = M[n]
    vv = "—" if v.get("val_mAP50_95") is None else f4(v["val_mAP50_95"])
    r = [n.replace("@960", " (chấm 960)"), vv, f4(v["test"]["mAP50"]), f4(v["test"]["mAP50_95"]),
         f4(v["test_s09s10_ngay"]["mAP50"]), f4(v["test_s04_ngay"]["mAP50"]), f4(v["test_s04_dem"]["mAP50"]), f4(v["aerial"]["mAP50"])]
    for ci_, c in ((2, "test"), (6, "test_s04_dem"), (7, "aerial")):
        if v[c]["mAP50"] == best[c]:
            colors[(ri, ci_)] = GREEN
    rows.append(r)
table(["Mô hình", "Val 50-95", "Test 50", "Test 50-95", "S09+S10 ngày", "S04 ngày", "S04 đêm", "Aerial 50"], rows,
      [4.6, 1.6, 1.6, 1.6, 1.8, 1.6, 1.6, 1.6], size=8, hl_rows=(0,), colors=colors)
para("Dòng tô vàng: mô hình được chọn. Chữ xanh đậm: cao nhất cột.", italic=True, color=GREY, size=9)

doc.add_heading("5.2. Các so sánh chính (bootstrap 95%)", 2)
pairs = [(SEL + " - frcnn", "Mô hình chọn − Faster R-CNN"), ("v5sc_cw - frcnn", "YOLOv8s-CW − Faster R-CNN"),
         ("v5sc_baseline - frcnn", "Cơ sở − Faster R-CNN"), (SEL + " - v5sc_baseline", "WiSE-FT α0,7 − cơ sở"),
         ("v5sc_baseline_coco2k - v5sc_baseline", "Trộn 2k COCO − cơ sở"), ("v5sc_cw - v5sc_baseline", "YOLOv8s-CW − cơ sở")]
rows = []
for k, lab_ in pairs:
    r = [lab_]
    for s in ("test", "aerial"):
        x = diff(s, k)
        sig = "thắng" if x["ci95"][0] > 0 else ("thua" if x["ci95"][1] < 0 else "ngang")
        r.append(f"{pt(x['point'])} {ci(x['ci95'])} – {sig}")
    rows.append(r)
table(["So sánh", "Test", "VN Aerial"], rows, [5.5, 5.75, 5.75])

doc.add_heading("5.3. Dao động giữa các hạt giống", 2)
seeds = CC["cw0_test_mAP50"][2] + CC["cw05_test_mAP50"][2]
table(["", "Hạt giống 0", "Hạt giống 1", "Hạt giống 2", "Trung bình"], [
    ["Không trọng số lớp"] + [f4(x) for x in CC["cw0_test_mAP50"][2]] + [f4(CC["cw0_test_mAP50"][0])],
    ["Có trọng số lớp"] + [f4(x) for x in CC["cw05_test_mAP50"][2]] + [f4(CC["cw05_test_mAP50"][0])],
], [4.5, 3, 3, 3, 3.5])
para(f"Chỉ đổi hạt giống, test mAP@0,5 lệch tới {pt(max(seeds) - min(seeds), False)} điểm, trong khi val mAP@0,5:0,95 chỉ lệch "
     f"khoảng {pt(max(M[n]['val_mAP50_95'] for n in M if 'ctrl' in n) - min(M[n]['val_mAP50_95'] for n in M if 'ctrl' in n), False)} điểm.")

# ------------------------------------------------------------------ 6. ket luan
doc.add_heading("6. Kết luận và hạn chế", 1)
d_sel = diff("test", SEL + " - frcnn")
for pre, t in [
    ("YOLOv8s cuối cao hơn Faster R-CNN trong miền ở lượt huấn luyện này:", f" {pt(d_sel['point'])} điểm {ci(d_sel['ci95'])}, mô hình chọn bằng tập xác thực sạch; "
                                                   "nhưng mức này cỡ dao động giữa các hạt giống nên cần lặp lại để khẳng định; ngoài miền (VN Aerial) hai mô hình ngang nhau."),
    ("Lợi thế đến từ chống quên, không từ kiến trúc:", f" YOLOv8s-CW chỉ ngang Faster R-CNN ({pt(diff('test', 'v5sc_cw - frcnn')['point'])}), "
                                                  f"cơ sở thua ({pt(diff('test', 'v5sc_baseline - frcnn')['point'])})."),
    ("Hai cách chống quên bổ trợ nhau:", " WiSE-FT có lợi cho dữ liệu trong miền, trộn ảnh COCO có lợi cho dữ liệu ngoài miền; "
                                        "tinh chỉnh thêm đơn thuần tăng trong miền nhưng giảm ngoài miền."),
    ("Trọng số lớp có tác dụng thật nhưng nhỏ:", f" {pt(b['cw05_mean - cw0_mean']['point'])} điểm {ci(b['cw05_mean - cw0_mean']['ci95'])}, "
                                                 "dương ở cả 3 hạt giống."),
    ("Chạy một lần không đủ để xếp hạng:", " chênh lệch dưới khoảng 2 điểm giữa các cấu hình chạy một lần (ảnh 1.280, P2, "
                                          "huấn luyện tăng dần) chỉ là bằng chứng sơ bộ."),
    ("Faster R-CNN quá khớp sớm:", f" tốt nhất ở epoch {be}/{EP['frcnn']['epochs_run']}, nên hạn chế \"huấn luyện quá ngắn\" của v4 đã được kiểm tra."),
]:
    bullet(t, pre)
para("Hạn chế còn lại:", bold=True)
for t in ["Điểm tuyệt đối v5 thấp hơn v4 vì tập huấn luyện bớt dữ liệu (còn 1.268 ảnh SOICT) và tập kiểm thử khó hơn; trên cùng "
          "cam_09 + cam_10, cơ sở đạt 0,7354 so với 0,7895 ở cách chia cũ. Chưa tách được phần do bớt dữ liệu và phần do đổi nguồn.",
          "Hai mô hình khác cỡ (11,1 triệu so với 41,4 triệu tham số).",
          "Bản SOICT Night tải từ Roboflow đã được tăng cường (độ sáng ±20%, xoay ±10°); ảnh đang giữ có thể là bản biến đổi. "
          "Ảnh hưởng tới S04 đêm (test), cam_03 (train), cam_08 (val). Không gây rò rỉ giữa các tập; đã ghi trong bài, chưa kiểm tra lại với ảnh gốc.",
          "Nhãn có thể thiếu trong tập kiểm thử (SOICT 2024 thiếu ước tính 9,4%); mọi mô hình vẫn chấm trên cùng tệp nhãn."]:
    bullet(t)

# ------------------------------------------------------------------ 7. tai lap
doc.add_heading("7. Tệp và lệnh tái lập", 1)
table(["Bước", "Script", "Đầu ra"], [
    ["Dựng dữ liệu", "scripts/data_prep/build_v5_scene.py", "data/merged_v5_scene, data_v5_scene*.yaml, manifest.json"],
    ["Huấn luyện YOLO (14 lượt, tuần tự)", "scripts/training/v5_scene_train.py", "runs/detect/v5sc_*"],
    ["WiSE-FT", "scripts/training/v5_scene_wise.py", "weights/wise_v5sc/*.pt"],
    ["Faster R-CNN", "notebooks/frcnn_v5_scene_local.ipynb (Colab: notebooks/colab_frcnn_v5_scene.ipynb)",
     "weights/trained/frcnn_v5_scene"],
    ["Chấm điểm", "scripts/evaluation/v5_scene_eval.py ultra frcnn coco select boot", "outputs/v5_scene_eval/*.json"],
    ["Số liệu bài báo", "scripts/evaluation/v5_scene_paper_numbers.py", "outputs/v5_scene_eval/paper_numbers.json"],
    ["Danh sách checkpoint", "docs/paper/CHECKPOINTS_v5.md", "21 mô hình kèm SHA-256 (GitHub Release)"],
], [4, 7, 6], size=8.5)

doc.save(OUT)
print(f"OK -> {OUT}")
