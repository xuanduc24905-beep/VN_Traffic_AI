#!/usr/bin/env python3
"""Ban danh dau cua bai SSRC v5: to vang moi doan chu moi hoac da sua so voi ban v4 (22/11/2026).

Cach lam (tu dong, khong sua noi dung bai):
  - Lay moi doan van (than bai + o bang) cua v4 va v5.
  - Doan v5 trung khop hoan toan mot doan v4 -> giu trang.
  - Nguoc lai tim doan v4 giong nhat (difflib); neu do giong >= 0,4 thi so tung tu va chi to vang phan them/sua,
    neu thap hon thi coi la doan moi va to vang ca doan.
  - Phan bi xoa cua v4 khong hien trong ban nay; chu thich dat o cuoi bai (xem Nhom02_BangSoSanh_v4_v5.docx).
Ra: docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v5_danhdau.docx
Chay: python scripts/report/build_paper_v5_marked.py
"""
import copy
import difflib
import re
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v4.docx"
V5 = ROOT / "docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v5.docx"
OUT = ROOT / "docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v5_danhdau.docx"
TOK = re.compile(r"\d+(?:[.,]\d+)*|\w+|\s+|[^\w\s]")
W_R, W_T = qn("w:r"), qn("w:t")


def all_paras(doc):
    out = list(doc.paragraphs)
    for t in doc.tables:
        for row in t.rows:
            seen = set()
            for c in row.cells:
                if id(c._tc) in seen:   # o gop
                    continue
                seen.add(id(c._tc))
                out += c.paragraphs
    return out


def runs_of(p):
    """Moi w:r trong doan (ke ca trong hyperlink), theo thu tu; tra ve (r, text)."""
    res = []
    for r in p._p.iter(W_R):
        res.append((r, "".join(t.text or "" for t in r.iter(W_T))))
    return res


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def mark_mask(new, old):
    """Mang bool theo ky tu cua new: True = them/sua so voi old."""
    tn = [(m.start(), m.group()) for m in TOK.finditer(new)]
    to = [m.group() for m in TOK.finditer(old)]
    sm = difflib.SequenceMatcher(None, [t for _, t in tn], to, autojunk=False)
    tmark = [True] * len(tn)
    for tag, i1, i2, _, _ in sm.get_opcodes():
        if tag == "equal":
            for i in range(i1, i2):
                tmark[i] = False
    # khoang trang: to neu hai ben deu to (de vet to lien mach), khong to neu dung rieng
    for i, (_, t) in enumerate(tn):
        if t.isspace():
            tmark[i] = (0 < i < len(tn) - 1) and tmark[i - 1] and tmark[i + 1]
    mask = [False] * len(new)
    for (s, t), m in zip(tn, tmark):
        if m:
            for k in range(s, s + len(t)):
                mask[k] = True
    return mask


def set_highlight(r):
    rPr = r.find(qn("w:rPr"))
    if rPr is None:
        rPr = OxmlElement("w:rPr")
        r.insert(0, rPr)
    for h in rPr.findall(qn("w:highlight")):
        rPr.remove(h)
    h = OxmlElement("w:highlight")
    h.set(qn("w:val"), "yellow")
    rPr.append(h)


def apply_mask(p, mask):
    pos = 0
    for r, txt in runs_of(p):
        seg = mask[pos:pos + len(txt)]
        pos += len(txt)
        if not txt or not any(seg):
            continue
        kids = [k for k in r if k.tag != qn("w:rPr")]
        simple = len(kids) == 1 and kids[0].tag == W_T
        if all(seg) or not simple:
            set_highlight(r)
            continue
        # tach run theo cac khuc to / khong to
        pieces, start = [], 0
        for i in range(1, len(txt) + 1):
            if i == len(txt) or seg[i] != seg[start]:
                pieces.append((txt[start:i], seg[start]))
                start = i
        parent = r.getparent()
        idx = parent.index(r)
        for j, (t, m) in enumerate(pieces):
            nr = copy.deepcopy(r)
            tt = nr.find(W_T)
            tt.text = t
            tt.set(qn("xml:space"), "preserve")
            if m:
                set_highlight(nr)
            parent.insert(idx + j, nr)
        parent.remove(r)


def main():
    old_paras = [norm("".join(t for _, t in runs_of(p))) for p in all_paras(Document(V4))]
    old_set = {s for s in old_paras if s}
    old_words = [(s, s.split()) for s in old_set]
    doc = Document(V5)
    tot = marked = n_new = n_edit = n_same = 0
    for p in all_paras(doc):
        txt = "".join(t for _, t in runs_of(p))
        if not txt.strip():
            continue
        tot += len(txt)
        if norm(txt) in old_set:
            n_same += 1
            continue
        nw = norm(txt).split()
        best, br = None, 0.0
        for s, ow in old_words:
            sm = difflib.SequenceMatcher(None, nw, ow, autojunk=False)
            if sm.real_quick_ratio() < br or sm.quick_ratio() < br:
                continue
            r = sm.ratio()
            if r > br:
                best, br = s, r
        if best is not None and br >= 0.4:
            mask = mark_mask(txt, best)
            n_edit += 1
        else:
            mask = [True] * len(txt)
            n_new += 1
        marked += sum(mask)
        apply_mask(p, mask)

    # chu thich o cuoi bai (chen o dau lam xo trang tieu de hai cot)
    note = doc.add_paragraph()
    r = note.add_run("BẢN ĐÁNH DẤU — phần tô vàng là nội dung mới hoặc đã sửa so với bản v4 (22/11/2026). "
                     "Phần bị xóa của v4 không hiện ở đây; xem bảng so sánh Nhom02_BangSoSanh_v4_v5.docx.")
    r.italic = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
    doc.save(OUT)
    print(f"OK -> {OUT}\n doan giu nguyen {n_same}, doan sua {n_edit}, doan moi {n_new}; "
          f"to vang {marked}/{tot} ky tu ({100 * marked / tot:.0f}%)")


if __name__ == "__main__":
    main()
