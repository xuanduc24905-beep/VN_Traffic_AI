#!/usr/bin/env python3
"""Ve nhan goc cua khung canh S04 (soict24 cam_04 ngay + soictnight cam_05 dem) de duyet bang mat.

Ra: outputs/review_s04/
  anh/cam_04_ngay/*.jpg, anh/cam_05_dem/*.jpg   tung anh da ve hop (mau theo lop, kem ten lop)
  tong_hop/<camera>_NN.jpg                       bang 3 x 3 anh thu nho de luot nhanh
  danh_sach.csv                                  so hop theo lop cua tung anh
  README.txt                                     cach doc
Chay: python3 scripts/verify/92_review_s04.py   (can opencv: moi truong vehicle_env)
"""
import csv
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/merged_v5plus"          # S04 hien nam trong tap train cua V5+
OUT = ROOT / "outputs/review_s04"
NAMES = ["motorcycle", "car", "bus", "truck"]
COLORS = {0: (60, 200, 60), 1: (255, 140, 0), 2: (0, 165, 255), 3: (0, 0, 230)}  # BGR
GROUPS = {"cam_04_ngay": "soict24_cam_04_", "cam_05_dem": "soictnight_cam_05_"}
TILE_W, TILE_H = 640, 360


def draw(img, rows):
    h, w = img.shape[:2]
    t = max(1, round(w / 640))
    for c, x, y, bw, bh in rows:
        x1, y1 = int((x - bw / 2) * w), int((y - bh / 2) * h)
        x2, y2 = int((x + bw / 2) * w), int((y + bh / 2) * h)
        col = COLORS[c]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, t)
        cv2.putText(img, NAMES[c][:4], (x1, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35 * t, col, t)
    return img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = []
    for group, prefix in GROUPS.items():
        d = OUT / "anh" / group
        d.mkdir(parents=True, exist_ok=True)
        files = sorted(f for f in os.listdir(SRC / "images/train") if f.startswith(prefix) and f.endswith(".jpg"))
        tiles = []
        for f in files:
            lab = SRC / "labels/train" / (f[:-4] + ".txt")
            rows = [(int(a[0]), *map(float, a[1:5])) for a in (l.split() for l in open(lab)) if a]
            img = draw(cv2.imread(str(SRC / "images/train" / f)), rows)
            short = f.split("_jpg")[0] + ".jpg"
            cv2.putText(img, f"{short}  n={len(rows)}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imwrite(str(d / short), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            cnt = [sum(1 for r in rows if r[0] == k) for k in range(4)]
            table.append([group, short, len(rows), *cnt])
            tiles.append(cv2.resize(img, (TILE_W, TILE_H)))
        sd = OUT / "tong_hop"
        sd.mkdir(exist_ok=True)
        for i in range(0, len(tiles), 9):
            chunk = tiles[i:i + 9] + [np.zeros((TILE_H, TILE_W, 3), np.uint8)] * (9 - len(tiles[i:i + 9]))
            sheet = np.vstack([np.hstack(chunk[r * 3:r * 3 + 3]) for r in range(3)])
            cv2.imwrite(str(sd / f"{group}_{i // 9 + 1:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(group, len(files), "anh")
    with open(OUT / "danh_sach.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["camera", "anh", "tong_hop", *NAMES])
        w.writerows(table)
    (OUT / "README.txt").write_text(
        "Duyet nhan khung canh S04 (de xuat dua vao tap kiem thu chinh).\n"
        "Mau hop: xanh la = xe may, xanh duong = o to, cam = xe buyt, do = xe tai. So n = so hop cua anh.\n"
        "tong_hop/: bang 3x3 anh thu nho de luot nhanh; anh/: tung anh day du.\n"
        "Can xem: xe nhin ro ma khong co hop (thieu nhan), hop sai lop, hop lech.\n"
        "Ghi lai ten anh co van de vao danh_sach.csv (them cot ghi chu).\n", encoding="utf-8")


if __name__ == "__main__":
    main()
