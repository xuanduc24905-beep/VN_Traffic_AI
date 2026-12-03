"""Bộ dữ liệu CUỐI KÌ chia theo khung cảnh camera (CK_scene) — dựa trên V5_scene của bài NCKH (build_v5_scene.py).

Khác V5_scene: chuyển khung cảnh S09 (SOICT ngày cam_09) từ test sang train để train có thêm 1 khung cảnh
SOICT; test vẫn có cả ngày lẫn đêm.
  train = SOICT ngày cam_01, cam_02, cam_06, cam_09 + SOICT đêm cam_03 + Vietnam Vehicles v10   (S01, S06, S09)
  val   = SOICT ngày cam_07 + SOICT đêm cam_08                                                   (S07, giữ nguyên)
  test  = SOICT ngày cam_04 + SOICT đêm cam_05 (cùng cây cầu) + SOICT ngày cam_10               (S04, S10)
  Bỏ như V5_scene: Cần Thơ, VNv3 (ước tính thiếu nhãn > 15%); không dùng MIO-TCD/DETRAC (V5_scene không có).
cam_09: V5_scene để cả 1.000 khung liên tiếp trong test. Khi chuyển sang train chỉ lấy cùng nhịp với các camera
train khác: khung chỉ số ≡ 1 (mod 5) vào bộ gốc; khung ≡ 3 (mod 5) vào phần "khung thêm" ở D3. 600 khung còn
lại không dùng (không nằm ở tập nào).

Bốn bộ lồng nhau cho bảng ablation (val/test giống hệt nhau ở cả 4 bộ):
  D0 data/merged_ck_scene          : bộ gốc ở trên
  D1 data/merged_ck_scene_coco     : D0 + 5.000 ảnh COCO đã đổi nhãn (xe máy gộp người lái, xe tải COCO tô xám)
                                     lấy từ data/merged_v6split_coco (build_v6split_coco.py)
  D2 data/merged_ck_scene_coco_tx2 : D1 + bản sao (dup_) mọi ảnh train VN có xe tải
  D3 data/merged_ck_scene_full     : D2 + khung SOICT chưa dùng của camera train (cam_01/02/06/09 ngày, khung ≡ 3
                                     mod 5; cam_03 đêm: khung chưa có bản nào trong bộ, cách khung đã chọn ≥ 2),
                                     nhãn NGƯỜI GÁN gốc + bù hộp yolov8x không trùng (chế độ "ghép" của
                                     build_v6split_pseudo.py, ngưỡng 0,6; tô xám xe tải yolov8x và hộp conf 0,3–0,6)
Kiểm tra: không trùng khung cảnh giữa các tập; khoảng cách dHash nhỏ nhất giữa ảnh train VN và ảnh val/test;
khung thêm gần trùng (Hamming ≤ 6) với val/test/tập ngoài/khung ngã tư thì bỏ.
Ảnh: hardlink tới file thật (merged_v5plus, merged_v6split_coco); cache .npy (cache="disk" của Ultralytics =
np.save(cv2.imread(ảnh))) được tạo trước cho ảnh train/val chưa có và hardlink sang D1–D3 → không tốn đĩa 4 lần.
Danh sách ảnh test ngày/đêm/từng camera: data/merged_ck_scene/test_*.txt (dùng làm split khi chấm).

Chạy: python scripts/data_prep/build_ck_scene.py
Kết quả: 4 bộ trên + data/data_ck_scene{,_coco,_coco_tx2,_full}.yaml + reports/ck_scene/manifest.json + preview_*.jpg
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "data_prep"))
import build_v6split_pseudo as bp  # noqa: E402

V5S = ROOT / "data" / "merged_v5_scene"
COCO_SRC = ROOT / "data" / "merged_v6split_coco"
REPORT = ROOT / "reports" / "ck_scene"
OUT = {k: ROOT / "data" / f"merged_ck_scene{k}" for k in ("", "_coco", "_coco_tx2", "_full")}
SCENE = {1: "S01", 2: "S01", 3: "S01", 4: "S04", 5: "S04", 6: "S06", 7: "S07", 8: "S07", 9: "S09", 10: "S10"}
SPLIT_OF_SCENE = {"S01": "train", "S06": "train", "S09": "train", "S07": "val", "S04": "test", "S10": "test"}
MOVED_CAM, MOVED_KEEP = 9, 1  # cam_09: giữ khung ≡ 1 (mod 5) như các camera train khác
EXTRA_DAY, EXTRA_NIGHT = ("01", "02", "06", "09"), ("03",)
THR = 0.6
SPLITS = ("train", "val", "test")
NAMES = ["motorcycle", "car", "bus", "truck"]
TRUCK = 3


def scene_of(name: str):
    m = re.match(r"(soict24|soictnight)_cam_(\d+)_(\d+)", name)
    if not m:
        return None, None, None
    return ("day" if m.group(1) == "soict24" else "night"), int(m.group(2)), int(m.group(3))


def real(p: Path) -> Path:
    return Path(os.path.realpath(p))


def ensure_npy(img: Path) -> Path:
    """Cache giống Ultralytics cache='disk' (np.save ảnh BGR gốc) cạnh file thật."""
    npy = img.with_suffix(".npy")
    if not npy.exists():
        np.save(npy.as_posix(), cv2.imread(str(img)), allow_pickle=False)
    return npy


def fresh(d: Path):
    if d.exists():
        shutil.rmtree(d)
    for sp in SPLITS:
        (d / "images" / sp).mkdir(parents=True)
        (d / "labels" / sp).mkdir(parents=True)


def base_items():
    """[(split, tên, file ảnh thật, nội dung nhãn, nhóm)] của D0."""
    items, dropped = [], Counter()
    for sp in SPLITS:
        for p in sorted((V5S / "images" / sp).glob("*.jpg")):
            tod, cam, idx = scene_of(p.name)
            lab = (V5S / "labels" / sp / f"{p.stem}.txt").read_text()
            if cam is None:  # v10
                assert p.name.startswith("v10_") and sp == "train", p.name
                items.append(("train", p.name, real(p), lab, "v10"))
                continue
            new_sp = SPLIT_OF_SCENE[SCENE[cam]]
            if cam == MOVED_CAM and idx % 5 != MOVED_KEEP:
                dropped[f"cam_{cam:02d}_khong_dung"] += 1
                continue
            items.append((new_sp, p.name, real(p), lab, f"soict_{tod}_cam{cam:02d}"))
    return items, dict(dropped)


def check_scenes(items):
    sc = defaultdict(set)
    for sp, name, *_ in items:
        _, cam, _ = scene_of(name)
        if cam is not None:
            sc[sp].add(SCENE[cam])
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not (sc[a] & sc[b]), (a, b, sc[a] & sc[b])
    return {k: sorted(v) for k, v in sc.items()}


def min_hamming(a: list[Path], b: list[Path]) -> dict:
    ha = np.array([bp.dhash(p) for p in a], dtype=np.uint64)
    best = (65, None, None)
    for q in b:
        x = np.bitwise_xor(ha, np.uint64(bp.dhash(q)))
        d = np.array([bin(int(v)).count("1") for v in x])
        if d.min() < best[0]:
            best = (int(d.min()), a[int(d.argmin())].name, q.name)
    return {"min_hamming_64bit": best[0], "train_file": best[1], "held_file": best[2]}


def select_extra(used: set[str]):
    """Khung SOICT chưa dùng của camera train (như build_v6split_pseudo.select_frames, đổi danh sách camera)."""
    out, st = [], Counter()
    for p in sorted((ROOT / "data" / "raw_soict2024").glob("*/images/*.jpg")):
        m = re.match(r"cam_(\d+)_(\d+)", p.name)
        cam, idx = m.group(1), int(m.group(2))
        if cam in EXTRA_DAY and idx % 5 == 3 and f"soict24_{bp.frame_key(p.name)}" not in used:
            out.append(("soict_day", p))
            st[f"soict_day_cam{cam}"] += 1
    night = defaultdict(dict)
    for p in sorted((ROOT / "data" / "raw_soict_night").glob("*/images/*.jpg")):
        m = re.match(r"cam_(\d+)_(\d+)", p.name)
        night[m.group(1)].setdefault(int(m.group(2)), p)
    for cam in EXTRA_NIGHT:
        last = -10
        for idx in sorted(night[cam]):
            p = night[cam][idx]
            if f"soictnight_{bp.frame_key(p.name)}" in used or idx - last < 2:
                continue
            out.append(("soict_night", p))
            st[f"soict_night_cam{cam}"] += 1
            last = idx
    return out, dict(st)


def count_boxes(d: Path) -> dict:
    tb = Counter()
    for lp in (d / "labels" / "train").glob("*.txt"):
        for line in lp.read_text().splitlines():
            if line.strip():
                tb[NAMES[int(line.split()[0])]] += 1
    return dict(tb)


def write_yaml(sfx: str, note: str):
    d = OUT[sfx]
    (ROOT / "data" / f"data_ck_scene{sfx}.yaml").write_text(
        f"# {note} — build_ck_scene.py\npath: {d}\ntrain: images/train\nval:   images/val\ntest:  images/test\n\n"
        "nc: 4\nnames:\n  0: motorcycle\n  1: car\n  2: bus\n  3: truck\n")


def clone(src: Path, dst: Path):
    fresh(dst)
    for sp in SPLITS:
        for f in (src / "images" / sp).iterdir():
            bp.link(f, dst / "images" / sp / f.name)
        for f in (src / "labels" / sp).iterdir():
            shutil.copyfile(f, dst / "labels" / sp / f.name)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    man = {"built_at": datetime.now().isoformat(timespec="seconds"), "scene_to_split": SPLIT_OF_SCENE,
           "moved": f"S09 (cam_09) test → train, chỉ khung ≡ {MOVED_KEEP} mod 5"}

    # ---- D0
    items, dropped = base_items()
    man["scenes"] = check_scenes(items)
    names = [n for _, n, *_ in items]
    assert len(names) == len(set(names))
    d0 = OUT[""]
    fresh(d0)
    groups = defaultdict(Counter)
    for sp, name, img, lab, grp in items:
        npy = ensure_npy(img) if sp in ("train", "val") else None
        bp.link(img, d0 / "images" / sp / name)
        if npy is not None:
            bp.link(npy, d0 / "images" / sp / f"{Path(name).stem}.npy")
        (d0 / "labels" / sp / f"{Path(name).stem}.txt").write_text(lab)
        groups[sp][grp] += 1
    test_lists = defaultdict(list)
    for sp, name, _, _, grp in items:
        if sp == "test":
            p = str(d0 / "images" / "test" / name)
            test_lists["day" if "_day_" in grp else "night"].append(p)
            test_lists[grp.split("_")[-1]].append(p)
    for k, v in test_lists.items():
        (d0 / f"test_{k}.txt").write_text("\n".join(sorted(v)) + "\n")
    write_yaml("", "CK_scene D0: V5_scene, chuyển S09 (cam_09) sang train")
    man["D0"] = {"images_per_group": {sp: dict(sorted(c.items())) for sp, c in groups.items()},
                 "counts": {sp: sum(c.values()) for sp, c in groups.items()}, "dropped": dropped,
                 "test_lists": {k: len(v) for k, v in test_lists.items()}, "train_boxes": count_boxes(d0)}
    print("[D0]", json.dumps(man["D0"], ensure_ascii=False), flush=True)

    held = sorted((d0 / "images" / "val").glob("*.jpg")) + sorted((d0 / "images" / "test").glob("*.jpg"))
    train_soict = sorted(p for p in (d0 / "images" / "train").glob("soict*.jpg"))
    man["D0"]["dhash_train_soict_vs_val_test"] = min_hamming(train_soict, held)
    print("[D0] dHash", man["D0"]["dhash_train_soict_vs_val_test"], flush=True)

    # ---- D1: + COCO 5k
    d1 = OUT["_coco"]
    clone(d0, d1)
    coco = sorted((COCO_SRC / "images" / "train").glob("coco_*.jpg"))
    assert len(coco) == 5000, len(coco)
    for p in coco:
        bp.link(p, d1 / "images" / "train" / p.name)
        bp.link(ensure_npy(p), d1 / "images" / "train" / f"{p.stem}.npy")
        shutil.copyfile(COCO_SRC / "labels" / "train" / f"{p.stem}.txt", d1 / "labels" / "train" / f"{p.stem}.txt")
    write_yaml("_coco", "CK_scene D1: D0 + 5.000 ảnh COCO đổi nhãn")
    man["D1"] = {"coco_images": len(coco), "train_images": len(list((d1 / "images" / "train").glob("*.jpg"))),
                 "train_boxes": count_boxes(d1)}

    # ---- D2: + bản sao ảnh VN có xe tải
    d2 = OUT["_coco_tx2"]
    clone(d1, d2)
    dup = Counter()
    for lp in sorted((d1 / "labels" / "train").glob("*.txt")):
        if lp.name.startswith("coco_"):
            continue
        if TRUCK not in [int(l.split()[0]) for l in lp.read_text().splitlines() if l.strip()]:
            continue
        for ext in (".jpg", ".npy"):
            bp.link(d1 / "images" / "train" / f"{lp.stem}{ext}", d2 / "images" / "train" / f"dup_{lp.stem}{ext}")
        shutil.copyfile(lp, d2 / "labels" / "train" / f"dup_{lp.name}")
        dup["v10" if lp.name.startswith("v10_") else lp.name.split("_cam")[0]] += 1
    write_yaml("_coco_tx2", "CK_scene D2: D1 + nhân đôi ảnh VN có xe tải")
    man["D2"] = {"duplicated_truck_images": dict(dup),
                 "train_images": len(list((d2 / "images" / "train").glob("*.jpg"))), "train_boxes": count_boxes(d2)}
    print("[D2]", json.dumps(man["D2"], ensure_ascii=False), flush=True)

    # ---- D3: + khung SOICT chưa dùng (ghép nhãn người gán + bù yolov8x)
    used = set()
    for sp in SPLITS:  # khung đã có trong D0 (train/val/test) → không lấy lại
        used |= {bp.frame_key(p.stem) for p in (d0 / "images" / sp).glob("*.jpg")}
    frames, sel = select_extra(used)
    hh_paths = held + list((ROOT / "data" / "ext_benchmark" / "images").glob("*.jpg")) \
        + list((ROOT / "data" / "deploy_frames").glob("*.jpg"))
    hh = np.array([bp.dhash(p) for p in hh_paths], dtype=np.uint64)
    keep, dd = [], []
    for src, p in frames:
        d = np.array([bin(int(v)).count("1") for v in np.bitwise_xor(hh, np.uint64(bp.dhash(p)))])
        if d.min() <= 6:
            dd.append({"file": str(p.relative_to(ROOT)), "match": hh_paths[int(d.argmin())].name, "hamming": int(d.min())})
        else:
            keep.append((src, p))
    print(f"[D3] chọn {len(frames)} khung {sel}, bỏ {len(dd)} khung gần trùng", flush=True)
    cache_new = REPORT / "pred_cache.json"
    if not cache_new.exists() and bp.CACHE.exists():
        shutil.copyfile(bp.CACHE, cache_new)  # dùng lại dự đoán yolov8x đã có
    bp.CACHE = cache_new
    cache = bp.predict(keep)

    d3 = OUT["_full"]
    clone(d2, d3)
    st, by_src, files = Counter(), Counter(), defaultdict(list)
    for src, p in keep:
        img = cv2.imread(str(p))
        hb = bp.human_boxes(p, img.shape[1], img.shape[0])
        rows, _ = bp.make_label(img, cache[str(p.relative_to(ROOT))], THR, st, hb)
        if not rows:
            st["skip_no_label"] += 1
            continue
        name = f"pl_{src}_{p.stem}"
        ip = d3 / "images" / "train" / f"{name}.jpg"
        cv2.imwrite(str(ip), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        ensure_npy(ip)
        (d3 / "labels" / "train" / f"{name}.txt").write_text("\n".join(rows))
        by_src[src] += 1
        files[src].append(name)
    write_yaml("_full", "CK_scene D3: D2 + khung SOICT camera train (nhãn người gán + bù yolov8x 0,6)")
    man["D3"] = {"selected": sel, "dedup_dropped": dd, "extra_by_source": dict(by_src), "label_stats": dict(st),
                 "train_images": len(list((d3 / "images" / "train").glob("*.jpg"))), "train_boxes": count_boxes(d3),
                 "extra_files": dict(files)}
    print("[D3]", json.dumps({k: v for k, v in man["D3"].items() if k not in ("extra_files", "dedup_dropped")},
                             ensure_ascii=False), flush=True)
    (REPORT / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))

    col = [(0, 200, 0), (255, 140, 0), (0, 0, 255), (255, 0, 255)]
    for src in files:
        tiles = []
        for name in random.Random(1).sample(files[src], min(12, len(files[src]))):
            img = cv2.imread(str(d3 / "images" / "train" / f"{name}.jpg"))
            h, w = img.shape[:2]
            for line in (d3 / "labels" / "train" / f"{name}.txt").read_text().splitlines():
                c, x, y, bw, bh = map(float, line.split())
                cv2.rectangle(img, (int((x - bw / 2) * w), int((y - bh / 2) * h)),
                              (int((x + bw / 2) * w), int((y + bh / 2) * h)), col[int(c)], 2)
            tiles.append(cv2.resize(img, (480, 300)))
        tiles += [np.zeros_like(tiles[0])] * (12 - len(tiles))
        cv2.imwrite(str(REPORT / f"preview_{src}.jpg"),
                    np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, 12, 4)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("[xong]", {k: man[k].get("train_images", man[k].get("counts")) for k in ("D0", "D1", "D2", "D3")}, flush=True)


if __name__ == "__main__":
    main()
