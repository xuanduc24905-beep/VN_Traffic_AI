#!/usr/bin/env python3
"""Dung bo V5+scene: chia lai V5+ theo KHUNG CANH camera (gop ngay va dem cua cung khung canh).

Kiem tra truoc do (outputs/verify/cam_compare_*.jpg, Muc III-B cua bai): cac camera dem SOICT Night
trung khung canh voi camera ngay: cam_03 ~ cam_01/cam_02, cam_05 ~ cam_04, cam_08 ~ cam_07.
Bon video Can Tho la cung mot camera (outputs/cantho_sample/cantho_4_video.jpg).

Cach chia moi (tap kiem thu giu nguyen):
  train = V5+ train - soictnight_cam_08 (cung canh voi cam_07) + toan bo Can Tho cua V5+ val
  val   = soict24_cam_07 (1.000 anh) + soictnight_cam_08 (300 anh)  -> mot khung canh, khong co trong train
  test  = V5+ test (soict24_cam_09, soict24_cam_10), khong doi

Anh duoc tao symlink toi tep goc (khong chep), nhan duoc chep (de Ultralytics ghi cache rieng).
Ghi them data/data_v5plus_scene.yaml va data/merged_v5plus_scene/manifest.json.
Chay:  python3 scripts/data_prep/build_v5plus_scene.py
"""
import collections
import json
import os
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/merged_v5plus"
DST = ROOT / "data/merged_v5plus_scene"
IMG_EXT = (".jpg", ".jpeg", ".png")


def is_img(f):
    return f.lower().endswith(IMG_EXT)


def scene_key(f):
    """Khoa khung canh camera; anh khong thuoc SOICT/Can Tho tra ve None."""
    m = re.match(r"(soict24|soictnight)_cam_(\d+)_", f)
    if m:
        cam = int(m.group(2))
        return {1: "S01", 2: "S01", 3: "S01", 4: "S04", 5: "S04", 6: "S06", 7: "S07", 8: "S07",
                9: "S09", 10: "S10"}[cam]
    if f.startswith("cantho_"):
        return "CANTHO"
    return None


plan = {"train": [], "val": [], "test": []}
for f in sorted(os.listdir(SRC / "images/train")):
    if not is_img(f):
        continue
    if f.startswith("soictnight_cam_08_"):
        plan["val"].append(("train", f))
    else:
        plan["train"].append(("train", f))
for f in sorted(os.listdir(SRC / "images/val")):
    if not is_img(f):
        continue
    if f.startswith("cantho_"):
        plan["train"].append(("val", f))
    elif f.startswith("soict24_cam_07_"):
        plan["val"].append(("val", f))
    else:
        raise SystemExit(f"anh val khong ro nguon: {f}")
for f in sorted(os.listdir(SRC / "images/test")):
    if is_img(f):
        plan["test"].append(("test", f))

# Kiem tra khong trung khung canh giua cac tap
scenes = {sp: {scene_key(f) for _, f in items} - {None} for sp, items in plan.items()}
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    inter = scenes[a] & scenes[b]
    if inter:
        raise SystemExit(f"trung khung canh {a}/{b}: {inter}")
names = {sp: {f for _, f in items} for sp, items in plan.items()}
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    if names[a] & names[b]:
        raise SystemExit(f"trung ten anh {a}/{b}")

if DST.exists():
    shutil.rmtree(DST)
stats = {}
for sp, items in plan.items():
    (DST / "images" / sp).mkdir(parents=True)
    (DST / "labels" / sp).mkdir(parents=True)
    cls = collections.Counter()
    src_count = collections.Counter()
    for src_sp, f in items:
        os.symlink(SRC / "images" / src_sp / f, DST / "images" / sp / f)
        lab = SRC / "labels" / src_sp / (os.path.splitext(f)[0] + ".txt")
        shutil.copy2(lab, DST / "labels" / sp / lab.name)
        for line in open(lab):
            if line.strip():
                cls[int(line.split()[0])] += 1
        k = scene_key(f) or f.split("_")[0]
        src_count[k] += 1
    stats[sp] = {"images": len(items), "boxes": sum(cls.values()),
                 "boxes_per_class": {n: cls[i] for i, n in enumerate(["motorcycle", "car", "bus", "truck"])},
                 "images_per_scene_or_source": dict(sorted(src_count.items()))}

(ROOT / "data/data_v5plus_scene.yaml").write_text(
    "# V5+scene - sinh boi scripts/data_prep/build_v5plus_scene.py\n"
    "# Chia theo khung canh camera: val = cam_07 + cam_08 dem (cung canh), Can Tho ve train; test = V5+ test\n"
    f"path: {DST}\ntrain: images/train\nval:   images/val\ntest:  images/test\n\nnc: 4\n"
    "names:\n  0: motorcycle\n  1: car\n  2: bus\n  3: truck\n")
manifest = {"source": str(SRC), "rule": __doc__.strip().splitlines()[0], "scenes": {k: sorted(v) for k, v in scenes.items()},
            "stats": stats}
(DST / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
print(json.dumps(manifest, indent=1, ensure_ascii=False))
