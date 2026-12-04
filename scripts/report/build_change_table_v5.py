#!/usr/bin/env python3
"""Bang so sanh ban v4 -> v5 cua bai bao SSRC, theo tung muc, de nhom review.
Moi dong co danh sach chuoi phai co trong v4 (cot cu) va trong v5 (cot moi); script dung lai neu khong khop.
Ra: docs/paper/Nhom02_BangSoSanh_v4_v5.docx
"""
import html
import re
import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v4.docx"
V5 = ROOT / "docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v5.docx"
OUT = ROOT / "docs/paper/Nhom02_BangSoSanh_v4_v5.docx"


def text_of(p):
    x = zipfile.ZipFile(p).read("word/document.xml").decode()
    t = " ".join(html.unescape("".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", par)))
                 for par in re.findall(r"<w:p[ >].*?</w:p>", x, re.S))
    return re.sub(r"\s+", " ", t)


T4, T5 = text_of(V4), text_of(V5)

G = lambda t: ("group", t)
# (muc, ban v4, ban v5, ly do, chuoi phai co trong v4, chuoi phai co trong v5)
ROWS = [
    G("A. Tiêu đề, tóm tắt, từ khóa"),
    ("Tiêu đề", "…trên dữ liệu chia theo video",
     "…trên dữ liệu chia theo khung cảnh camera",
     "Cách chia tập mới là theo khung cảnh camera (gộp video ngày và đêm cùng khung cảnh).",
     ["dữ liệu chia theo video"], ["dữ liệu chia theo khung cảnh camera"]),
    ("Abstract / Tóm tắt: dữ liệu",
     "Bộ V5+ 10.203 ảnh, 5 nguồn; tập xác thực chung khung cảnh với tập huấn luyện; tập kiểm thử 1.500 ảnh, 2 camera ban ngày.",
     "Bộ V5_scene 9.168 ảnh, 3 nguồn; tập xác thực và kiểm thử không chung khung cảnh với tập huấn luyện; tập kiểm thử 2.196 ảnh, "
     "3 khung cảnh, có ban đêm; loại 2 nguồn thiếu nhãn > 15%.",
     "Theo gợi ý chia lại dữ liệu (người đánh giá B) và nhận xét tập xác thực chưa sạch (người đánh giá C).",
     ["10.203 ảnh", "1.500 ảnh"], ["9.168 ảnh", "2.196 ảnh"]),
    ("Abstract / Tóm tắt: so sánh chính",
     "YOLOv8s-CW 0,7950 so với Faster R-CNN 0,7916, hiệu số +0,34 điểm [−0,46; +1,29]: ngang nhau.",
     "YOLOv8s chọn theo tập xác thực (WiSE-FT) 0,7721 so với Faster R-CNN 0,7426, hiệu số +2,95 điểm [+2,10; +3,91].",
     "Kết quả của lần huấn luyện lại; mô hình cuối chọn trên tập xác thực theo quy tắc đặt trước.",
     ["0,7950", "0,7916", "[−0,46; +1,29]"], ["0,7721", "0,7426", "[+2,10; +3,91]"]),
    ("Abstract / Tóm tắt: ngoài miền",
     "VN Aerial: YOLOv8s-CW cao hơn rõ (0,6354 và 0,6007 so với 0,5640 và 0,5242).",
     "VN Aerial (gộp 635 ảnh): mô hình chọn và Faster R-CNN ngang nhau (0,4355 so với 0,4312); trộn ảnh COCO tăng 11,08 điểm.",
     "Gộp hai phần VN Aerial thành một tập kiểm thử; thêm phần chống quên.",
     ["0,6354", "0,5640"], ["0,4355", "0,4312", "11,08 điểm"]),
    ("Abstract / Tóm tắt: trọng số lớp",
     "Khác biệt do trọng số lớp dưới 0,2 điểm, nằm trong sai số đo.",
     "Trọng số lớp tăng nhỏ nhưng nhất quán: +0,89 điểm, dương ở cả 3 hạt giống; nhỏ hơn dao động giữa các hạt giống.",
     "Kết quả đối chứng mới trên bộ chia sạch.",
     ["dưới 0,2 điểm"], ["+0,89 điểm"]),
    ("Từ khóa", "…đánh giá ngoài miền; mất cân bằng lớp.", "…đánh giá ngoài miền; quên kiến thức; mất cân bằng lớp.",
     "Thêm chủ đề chống quên.", ["đánh giá ngoài miền; mất cân bằng lớp"], ["quên kiến thức; mất cân bằng lớp"]),

    G("B. Giới thiệu và công trình liên quan"),
    ("Mục I: đặc điểm dữ liệu", "Ba đặc điểm gây khó (nhãn khác nhau, khung hình giống nhau, lớp lệch).",
     "Bốn đặc điểm: thêm (1) bộ dữ liệu thiếu nhãn nhiều, (2) chia theo video vẫn chưa đủ, (4) mô hình tinh chỉnh quên kiến thức COCO.",
     "Nêu rõ vấn đề mà bản mới giải quyết.", ["ba đặc điểm"], ["bốn đặc điểm"]),
    ("Mục I: đóng góp",
     "1) V5+ 5 nguồn; 2) so sánh YOLO và Faster R-CNN; 3) ngoài miền và kết quả âm tính; 4) khảo sát cls_pw.",
     "1) V5_scene chia theo khung cảnh, loại nguồn thiếu nhãn theo ngưỡng đặt trước; 2) so sánh với mô hình cuối chọn trên tập xác "
     "thực; 3) ngoài miền và hai cách chống quên (trộn ảnh COCO, WiSE-FT); 4) đối chứng cls_pw ba hạt giống, dao động giữa hạt giống.",
     "Trả lời nhận xét \"tính mới thấp\" (người đánh giá B).", ["Hợp nhất năm nguồn"], ["trộn trọng số WiSE-FT"]),
    ("Mục II (mới): Quên kiến thức khi tinh chỉnh", "(không có)",
     "Thêm mục II-E: quên thảm họa [20], WiSE-FT [21], học lại dữ liệu cũ.",
     "Nền tảng cho phần chống quên.", [], ["Quên kiến thức khi tinh chỉnh", "quên thảm họa [20]", "WiSE-FT [21]"]),

    G("C. Dữ liệu"),
    ("Mục III-A: nguồn dữ liệu",
     "5 nguồn (SOICT 2024, SOICT Night, Cần Thơ, Vietnamese Vehicle v3, Vietnam Vehicles v10), 10.203 ảnh, 87.460 hộp.",
     "3 nguồn (SOICT 2024, SOICT Night, Vietnam Vehicles v10), 9.168 ảnh, 81.969 hộp; bỏ Cần Thơ (thiếu nhãn 18,5%) và VNv3 (36,5%) "
     "theo ngưỡng 15% đặt trước khi huấn luyện.",
     "Nhãn thiếu nhiều dạy mô hình coi xe là nền.", ["87.460 hộp"], ["81.969 hộp", "36,5%", "18,5%", "ngưỡng 15%"]),
    ("Mục III-A: phân bố kích thước",
     "16% nhỏ, 67% vừa, 17% lớn (toàn bộ).",
     "Toàn bộ 14,8% / 67,4% / 17,8%; nêu thêm lệch giữa các tập: huấn luyện 49,8% hộp lớn, kiểm thử chỉ 7,5%.",
     "Giải thích recall vật nhỏ thấp.", ["16% số hộp"], ["49,8% hộp lớn"]),
    ("Bảng I", "Theo nguồn (ảnh, số camera, số hộp theo lớp).",
     "Theo camera và khung cảnh: tập nào, camera nào, khung cảnh nào (S01, S04, S06, S07, S09, S10), số hộp theo lớp.",
     "Cho thấy trực tiếp không có khung cảnh nào nằm ở hai tập.", ["Tổng V5+"], ["Tổng huấn luyện", "Tổng kiểm thử"]),
    ("Mục III-B: cách chia tập",
     "Chia theo video; huấn luyện 7.237 / xác thực 1.466 / kiểm thử 1.500; tập xác thực toàn bộ chung khung cảnh với huấn luyện.",
     "Chia theo khung cảnh camera; huấn luyện 5.672 / xác thực 1.300 / kiểm thử 2.196 (thêm cam_04 ngày và cam_05 đêm); kiểm tra dHash "
     "không có ảnh gần trùng giữa các tập.",
     "Hết rò rỉ ở tập xác thực, nên chọn mô hình được bằng tập xác thực.", ["7.237 ảnh", "1.466 ảnh"], ["dHash 256 bit", "S04"]),
    ("VN Aerial", "Tách 486 ảnh \"xác thực\" và 149 ảnh \"kiểm thử\".",
     "Gộp 635 ảnh thành một tập kiểm thử; giải thích 8 đoạn video quay liên tiếp nên không chia vào huấn luyện được.",
     "Mẫu lớn hơn, khoảng tin cậy hẹp hơn.", ["486 ảnh xác thực và 149 ảnh kiểm thử"], ["8 đoạn video"]),

    G("D. Phương pháp"),
    ("Bảng II: số epoch", "Faster R-CNN 8 epoch (tốt nhất 8); YOLOv8s-CW 10 (tốt nhất 2).",
     "Faster R-CNN 30 epoch (tốt nhất 5); YOLOv8s-CW 15 (tốt nhất 3); thêm dòng Cơ sở + COCO; ghi epoch tốt nhất mọi cấu hình.",
     "Train Faster R-CNN đủ dài để chắc hội tụ (bản cũ dừng đúng ở epoch cuối).", ["8 (tốt nhất 8)"], ["30 (tốt nhất 5)"]),
    ("Mục IV-B: trọng số lớp", "0,571 / 0,860 / 1,629 / 0,940 (xe máy / ô tô / xe buýt / xe tải).",
     "0,715 / 0,926 / 1,487 / 0,871, tính lại từ tập huấn luyện mới.", "Tập huấn luyện thay đổi.",
     ["0,571 (xe máy)"], ["0,715 (xe máy)"]),
    ("Mục IV-B: đối chứng cls_pw", "Điểm lưu của cả 6 lượt đối chứng ở epoch 1.",
     "Điểm lưu ở epoch 3, 9, 9 (cls_pw = 0) và 3, 9, 9 (cls_pw = 0,5).", "Kết quả của lần huấn luyện lại.",
     ["điểm lưu tốt nhất rơi vào epoch 1"], ["rơi vào epoch 3, 9, 9"]),
    ("Mục IV-D (mới): Chống quên kiến thức COCO", "(không có)",
     "(1) Trộn lại 2.000 ảnh COCO (khoảng 26% ảnh huấn luyện, hộp xe máy gộp người lái, xe tải COCO tô xám); (2) WiSE-FT trộn backbone "
     "với COCO, α ∈ {0,3; 0,5; 0,7}, không huấn luyện lại.",
     "Đóng góp mới, đo trên dữ liệu nhãn người gán.", [], ["2.000 ảnh COCO", "α ∈ {0,3; 0,5; 0,7}"]),
    ("Quy tắc chọn mô hình (mới)", "Chọn YOLOv8s-CW sau khi đã xem kết quả kiểm thử (hạn chế 4 của bản cũ).",
     "Đặt trước: chọn cấu hình có mAP@0,5:0,95 cao nhất trên tập xác thực; tập kiểm thử và VN Aerial chỉ để báo cáo.",
     "Bỏ được hạn chế chọn hậu nghiệm.", ["Chọn cấu hình đã tham khảo tập kiểm thử"], ["Quy tắc chọn mô hình được đặt trước"]),
    ("Mục IV: chỉ số đánh giá", "Hai cách: Ultralytics (so YOLO với nhau) và pycocotools (so với Faster R-CNN).",
     "Một cách cho mọi mô hình: pycocotools, NMS đa nhãn; tách thêm 3 nhóm con của tập kiểm thử (S09 + S10, S04 ngày, S04 đêm).",
     "Thống nhất công cụ, dễ đối chiếu.", ["bằng hai cách"], ["S04 ban đêm"]),

    G("E. Kết quả"),
    ("Môi trường huấn luyện", "Cơ sở và các cấu hình phụ train bằng Ultralytics 8.4.142; Faster R-CNN train trên T4.",
     "Mọi lượt YOLO train và chấm bằng Ultralytics 8.4.126; Faster R-CNN 11 epoch đầu trên T4 (Colab), phần còn lại trên RTX 3500 Ada.",
     "Một môi trường cho toàn bộ YOLO; ghi trung thực việc đổi GPU giữa chừng.", ["Ultralytics 8.4.142"], ["11 epoch đầu trên GPU NVIDIA Tesla T4"]),
    ("Bảng III", "Các cấu hình YOLO theo Ultralytics: cơ sở 0,7930, YOLOv8s-CW 0,7984.",
     "Thêm cột mAP@0,5:0,95 tập xác thực (dùng để chọn), 6 bản WiSE-FT, bản trộn COCO; chấm bằng pycocotools; mô hình chọn đánh dấu *.",
     "Cho thấy quy trình chọn mô hình.", ["0,7930", "0,7984"], ["WiSE cơ sở, α = 0,7 *"]),
    ("Bảng IV: so với Faster R-CNN", "YOLOv8s-CW 0,7950 so với Faster R-CNN 0,7916 (ngang nhau).",
     "Mô hình chọn 0,7721 so với 0,7426 (+2,95 điểm); YOLOv8s-CW ngang Faster R-CNN (+0,05 điểm); cơ sở thấp hơn 3,12 điểm.",
     "Số mới; tách vai trò của WiSE-FT.", ["0,7950"], ["+0,05 điểm", "3,12 điểm"]),
    ("Bảng V (mới): theo khung cảnh", "(không có)",
     "mAP@0,5 theo S09 + S10, S04 ngày, S04 đêm và Precision / Recall.", "Đánh giá cả ban đêm và khung cảnh mới.",
     [], ["S09 + S10 (ngày)"]),
    ("Bảng VI: theo lớp", "Hình 2 (cột AP theo lớp cơ sở và CW) và bảng AP theo Ultralytics.",
     "Bỏ Hình 2 cũ; bảng AP theo lớp (pycocotools) của 5 mô hình chính kèm trọng số lớp.",
     "Gọn hơn, cùng một công cụ.", ["Hình 2. AP@0,5 theo lớp"], ["Trọng số wc của CW"]),
    ("Trọng số lớp (kết luận)", "Chênh lệch theo hạt giống −0,04 / +0,17 / +0,01 điểm, trong sai số đo.",
     "Chênh lệch theo hạt giống +0,48 / +0,76 / +1,42 điểm, trung bình +0,89 [+0,69; +1,03]; tinh chỉnh thêm tăng 1,38 điểm trong miền "
     "nhưng giảm 2,92 điểm trên VN Aerial.",
     "Kết quả mới; phần giảm ngoài miền khớp với hiện tượng quên kiến thức.", ["−0,04, +0,17 và +0,01 điểm"], ["+0,48, +0,76, +1,42", "2,92 điểm"]),
    ("Chống quên (mới)", "(không có)",
     "WiSE-FT +6,07 điểm trong miền không cần huấn luyện; trộn ảnh COCO +11,08 điểm ngoài miền; không cách nào tốt nhất ở cả hai.",
     "Đóng góp mới.", [], ["+6,07 điểm", "11,08 điểm"]),
    ("Bảng VII và ma trận nhầm lẫn", "Của YOLOv8s-CW trên 1.500 ảnh (Hình 3).",
     "Của mô hình được chọn trên 2.196 ảnh (nay là Hình 2); recall xe máy nhóm nhỏ 36,4%, ô tô nhóm nhỏ 8,3%.",
     "Mô hình cuối và tập kiểm thử mới.", ["Hình 3"], ["36,4%", "8,3%", "Hình 2. Ma trận nhầm lẫn"]),
    ("Tốc độ", "6,66 ms so với 42,36 ms (nhanh hơn khoảng 6,4 lần).",
     "Giữ nguyên số đo, ghi rõ: cùng kiến trúc nên độ trễ không phụ thuộc trọng số.", "Kiến trúc không đổi.",
     ["6,66 ms", "42,36 ms"], ["độ trễ không phụ thuộc trọng số"]),

    G("F. Thảo luận, kết luận, tài liệu"),
    ("Mục VI: điều kết quả chưa chứng minh",
     "7 điểm: số lần huấn luyện, khác điểm lưu, hậu xử lý, chọn hậu nghiệm, khác cỡ, ngân sách không đều, phạm vi hẹp.",
     "7 điểm mới: dao động giữa hạt giống (tới 3,84 điểm), đánh đổi khi làm sạch dữ liệu (cơ sở 0,7354 so với 0,7895 trên cùng cam_09 + "
     "cam_10), hậu xử lý, Faster R-CNN khớp quá sớm, lệch kích thước, nhãn có thể thiếu, phạm vi hẹp.",
     "Nêu trung thực điểm yếu của bản mới.", ["Chọn cấu hình đã tham khảo tập kiểm thử"], ["3,84 điểm", "0,7354", "0,7895"]),
    ("Mục VI, điểm 1: dao động giữa hạt giống (sửa 02/12)",
     "Chênh lệch theo từng hạt giống dưới 0,2 điểm, nhỏ hơn dao động giữa các hạt giống.",
     "Hiệu số giữa hai lượt đơn lẻ có độ lệch chuẩn khoảng 2,38 điểm, nên mức hơn 2,95 điểm so với Faster R-CNN chưa đủ để xếp hạng "
     "chắc chắn; Tóm tắt, Bảng IV và Kết luận cũng ghi đây là bằng chứng sơ bộ, cần lặp lại nhiều hạt giống.",
     "Bản v5 đầu dùng ngưỡng \"hai điểm\", mâu thuẫn với dao động 3,84 điểm đo được.", ["dưới 0,2 điểm"],
     ["2,38 điểm", "chưa phải thứ hạng đã được khẳng định", "cần lặp lại nhiều hạt giống để khẳng định"]),
    ("Mục VI, điểm 6: ảnh SOICT Night (sửa 02/12)", "(không có)",
     "Nêu bản SOICT Night trên Roboflow chỉ có ảnh đã tăng cường (độ sáng ±20%, xoay ±10° theo hộp nhãn); mỗi khung giữ một bản nên "
     "không trùng giữa các tập, nhưng kết quả S04 ban đêm cần kiểm tra lại với ảnh gốc.",
     "Phát hiện khi soát dữ liệu sau bản v5 đầu.", [], ["chỉ có ảnh đã tăng cường"]),
    ("Kết quả âm tính", "P2 giảm AP xe tải 12,27 điểm; tăng độ phân giải giảm 1,89 điểm …",
     "P2 và tăng độ phân giải giảm kết quả; p4_scale và lộ trình độ phân giải trong phạm vi dao động; giữ thí nghiệm nhãn giả, ghi rõ trên "
     "cách chia cũ.", "Số mới; thí nghiệm nhãn giả không chạy lại.", ["12,27 điểm"], ["thí nghiệm phụ trên cách chia trước đây"]),
    ("Kết luận và hướng tiếp theo", "Hướng (i): chia lại dữ liệu theo khung cảnh camera.",
     "Đã làm hướng (i); hướng mới: kết hợp hai cách chống quên, chống quên cho Faster R-CNN, bổ sung dữ liệu SOICT sạch nhãn.",
     "Cập nhật theo kết quả mới.", ["chia lại dữ liệu theo khung cảnh camera"], ["kết hợp hai cách chống quên"]),
    ("Tài liệu tham khảo", "23 tài liệu.",
     "25 tài liệu: thêm Kirkpatrick và cộng sự (2017) và Wortsman và cộng sự (2022) làm [20], [21]; các số [20]–[23] cũ thành [22]–[25].",
     "Trích dẫn cho phần chống quên, đánh số theo thứ tự xuất hiện.", [], ["Overcoming catastrophic forgetting", "Robust fine-tuning of zero-shot models"]),
    ("Lời cảm ơn", "Cảm ơn 6 bộ dữ liệu.", "Thêm COCO; ghi rõ Cần Thơ và VNv3 chỉ dùng trong bước kiểm tra nhãn.", "Phản ánh đúng dữ liệu đã dùng.",
     [], ["dùng trong bước kiểm tra nhãn"]),
    ("Chú thích chân trang", "Ngày nộp bài: 22/11/2026.", "Ngày nộp bài: 22/11/2026; ngày nộp bản sửa: 02/12/2026.", "Ghi ngày nộp bản sửa.",
     [], []),
    ("Độ dài", "9 trang.", "8 trang.", "", [], []),
]

bad = []
for r in ROWS:
    if r[0] == "group":
        continue
    for s in r[4]:
        if s not in T4:
            bad.append(("v4", r[0], s))
    for s in r[5]:
        if s not in T5:
            bad.append(("v5", r[0], s))
if bad:
    for b in bad:
        print("KHONG THAY", b)
    sys.exit(1)

doc = Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width
for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, m, Cm(1.5))
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), color); tcPr.append(s)


doc.add_heading("Bảng so sánh bài báo SSRC: bản v4 → bản v5", level=1)
p = doc.add_paragraph()
p.add_run("Cách đọc: ")
r = p.add_run("chữ đỏ gạch ngang"); r.font.color.rgb = RGBColor(0xC0, 0, 0); r.font.strike = True
p.add_run(" là nội dung bản v4 (đã nộp 22/11); ")
r = p.add_run("chữ xanh tô vàng"); r.font.color.rgb = RGBColor(0, 0x60, 0); r.font.highlight_color = WD_COLOR_INDEX.YELLOW
p.add_run(" là nội dung bản v5. Bản v5 viết lại gần như toàn bộ nên bảng tóm tắt theo từng mục; mọi con số trong bảng đã được máy "
          "đối chiếu là có trong đúng bản tương ứng. Số liệu v5 lấy từ outputs/v5_scene_eval/paper_numbers.json.")
t = doc.add_table(rows=1, cols=4); t.style = "Table Grid"
W = [Cm(3.6), Cm(7.6), Cm(9.0), Cm(6.4)]
for i, h in enumerate(["Mục", "Bản v4", "Bản v5", "Lý do"]):
    c = t.rows[0].cells[i]; c.text = ""; c.paragraphs[0].add_run(h).bold = True; shade(c, "D9D9D9")
hdr = t.rows[0]._tr.get_or_add_trPr(); th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); hdr.append(th)
n = 0
for r in ROWS:
    cells = t.add_row().cells
    if r[0] == "group":
        g = cells[0].merge(cells[3]); g.text = ""; g.paragraphs[0].add_run(r[1]).bold = True; shade(g, "DEEAF6")
        continue
    n += 1
    cells[0].text = r[0]
    old = cells[1].paragraphs[0].add_run(r[1])
    if r[1] != "(không có)":
        old.font.color.rgb = RGBColor(0xC0, 0, 0); old.font.strike = True
    else:
        old.italic = True
    new = cells[2].paragraphs[0].add_run(r[2]); new.font.color.rgb = RGBColor(0, 0x60, 0)
    new.font.highlight_color = WD_COLOR_INDEX.YELLOW
    cells[3].text = r[3]
for row in t.rows:
    for i, w in enumerate(W):
        row.cells[i].width = w
doc.save(OUT)
print("OK", n, "dong ->", OUT)
