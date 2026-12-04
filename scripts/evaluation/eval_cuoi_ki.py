"""Chấm điểm các run cuối kì (cs_*) trên bộ chia theo khung cảnh CK_scene (build_ck_scene.py).

Nhãn người gán:
  - test (S04 cầu ngày cam_04 + đêm cam_05, S10 ngã tư cam_10): mAP50, mAP50-95, AP50 từng lớp; tách ngày / đêm
    và từng camera (data/merged_ck_scene/test_*.txt)
  - val (S07: cam_07 + cam_08 đêm): chỉ để chọn checkpoint / chọn cấu hình — KHÔNG chọn theo test
  - VN Aerial (635 ảnh flycam, data_vn_aerial_all.yaml): miền khác hẳn, tham khảo
Nhãn nháp / mốc yolov8x (thiên về model giống COCO, chỉ tham khảo): ngã tư (deploy_recall), Ấn Độ, camera VN,
mAP tập ngoài — cùng hàm với eval_chong_quen.py.
imgsz chấm mAP = imgsz lúc train của run (args.yaml; cs_default 640, còn lại 960); ngã tư / tập ngoài luôn 960.
Kết quả: reports/cuoi_ki/results.json, results.md (+ bảng trung bình ± SD theo seed + nhận xét nhan_xet.md)

Chạy: python scripts/evaluation/eval_cuoi_ki.py [--models ten ...] [--md-only]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "evaluation"))
from eval_chong_quen import deploy_recall, prepare_frames  # noqa: E402
from eval_v5fix import ext_recall  # noqa: E402

OUT = ROOT / "reports" / "cuoi_ki"
D0 = ROOT / "data" / "merged_ck_scene"
NAMES = ["motorcycle", "car", "bus", "truck"]
R = "runs/detect"
MODELS = {"coco_yolov8s": "yolov8s.pt"}
for _k in ("cs_default", "cs_recipe", "cs_l2sp", "cs_coco", "cs_tx2", "cs_full", "cs_full_s0", "cs_full_s1",
           "cs_lam04", "cs_lam20"):
    MODELS[_k] = f"{R}/{_k}/weights/best.pt"
MODELS["cs_full_soup"] = "weights/soup/cs_full_soup.pt"  # trung bình trọng số 3 seed (soup_cuoi_ki.py)
SEED_GROUPS = {"cs_full (seed 42, 0, 1)": ["cs_full", "cs_full_s0", "cs_full_s1"]}
SUBSETS = ("test", "day", "night", "cam04", "cam05", "cam10")
NOTES = OUT / "nhan_xet.md"


def eval_yaml(split_file: str) -> Path:
    """yaml tạm có test = danh sách ảnh (test_*.txt) hoặc thư mục test gốc."""
    p = OUT / "yaml" / f"{Path(split_file).stem}.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"path: {D0}\ntrain: images/train\nval: images/val\ntest: {split_file}\n\nnc: 4\nnames:\n"
                 + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    return p


def run_imgsz(weights: str) -> int:
    a = (ROOT / weights).parent.parent / "args.yaml"
    return int(yaml.safe_load(a.read_text())["imgsz"]) if a.exists() else 960


def mval(weights: str, data: Path, split: str, imgsz: int) -> dict:
    from ultralytics import YOLO

    r = YOLO(str(ROOT / weights)).val(data=str(data), split=split, imgsz=imgsz, batch=16, conf=0.001, iou=0.7,
                                      plots=False, verbose=False, project="/tmp", name="ck_eval", exist_ok=True)
    return {"mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4),
            "AP50": {NAMES[c]: round(float(r.box.ap50[i]), 4) for i, c in enumerate(r.box.ap_class_index)}}


def evaluate(name: str, w: str, ims, ref) -> dict:
    is_coco = name.startswith("coco")
    e = {"weights": w, "deploy": deploy_recall(w, is_coco, ims, ref), "ext": ext_recall(w, is_coco)}
    if is_coco:
        return e
    sz = run_imgsz(w)
    e["imgsz"] = sz
    e["val"] = mval(w, eval_yaml("images/val"), "val", sz)
    for k in SUBSETS:
        e[f"test_{k}"] = mval(w, eval_yaml("images/test" if k == "test" else f"test_{k}.txt"), "test", sz)
    e["aerial"] = mval(w, ROOT / "data" / "data_vn_aerial_all.yaml", "test", sz)
    e["ext_map"] = mval(w, ROOT / "data" / "data_ext_benchmark.yaml", "test", 960)
    return e


def row(e: dict) -> dict:
    g = lambda k, *p: _dig(e.get(k, {}), *p)  # noqa: E731
    d, x = e.get("deploy", {}), e.get("ext", {})
    return {"Val mAP50": g("val", "mAP50"), "Test mAP50": g("test_test", "mAP50"), "Test mAP50-95": g("test_test", "mAP50_95"),
            "Ngày": g("test_day", "mAP50"), "Đêm": g("test_night", "mAP50"), "cam_10 ngã tư": g("test_cam10", "mAP50"),
            "Xe máy": g("test_test", "AP50", "motorcycle"), "Ô tô": g("test_test", "AP50", "car"),
            "Xe buýt": g("test_test", "AP50", "bus"), "Xe tải": g("test_test", "AP50", "truck"),
            "VN Aerial": g("aerial", "mAP50"), "Ngã tư xe máy": _dig(d, "0.25", "recall_moto"),
            "Ngã tư ô tô": _dig(d, "0.25", "recall_car"), "Ấn Độ ô tô": _dig(x, "india", "recall", "car"),
            "Camera VN": _dig(x, "vncctv", "recall_all"), "mAP tập ngoài": g("ext_map", "mAP50")}


def _dig(d, *p):
    for k in p:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def write_md(res: dict):
    f = lambda v: "–" if v is None else f"{v:.3f}"  # noqa: E731
    cols = list(row({}).keys())
    lines = ["# Cuối kì — bộ chia theo khung cảnh CK_scene\n",
             "Train: S01, S06, S09 + v10 (+ COCO / nhân đôi xe tải / khung thêm tuỳ run). Val: S07 (cam_07 + cam_08 đêm). "
             "Test: S04 (cam_04 ngày + cam_05 đêm, cùng cây cầu) + S10 (cam_10 ngã tư). Chọn checkpoint và cấu hình theo VAL.\n",
             "Cột từ \"Ngã tư\" trở đi: mốc / nhãn nháp yolov8x (thiên về COCO), chỉ tham khảo. VN Aerial: flycam, nhãn người gán.\n",
             "| Model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, e in res.items():
        r = row(e)
        lines.append(f"| {k} | " + " | ".join(f(r[c]) for c in cols) + " |")
    for title, names in SEED_GROUPS.items():
        if not all(n in res for n in names):
            continue
        rows = [row(res[n]) for n in names]
        lines += [f"\n## Độ dao động theo seed — {title}\n", "| Chỉ số | " + " | ".join(names) + " | Trung bình ± SD |",
                  "|---|" + "---|" * (len(names) + 1)]
        for c in cols:
            v = [r[c] for r in rows]
            if any(z is None for z in v):
                continue
            a = np.array(v, float)
            lines.append(f"| {c} | " + " | ".join(f"{z:.3f}" for z in a) + f" | {a.mean():.3f} ± {a.std(ddof=1):.3f} |")
    notes = NOTES.read_text(encoding="utf-8") if NOTES.exists() else ""
    (OUT / "results.md").write_text("\n".join(lines) + "\n" + ("\n" + notes if notes else ""), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--md-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rj = OUT / "results.json"
    res = json.loads(rj.read_text(encoding="utf-8")) if rj.exists() else {}
    if not a.md_only:
        ims, ref = prepare_frames()
        for name in a.models:
            w = MODELS[name]
            if not (ROOT / w).exists():
                print(f"[SKIP] {name}: chưa có {w}", flush=True)
                continue
            res[name] = evaluate(name, w, ims, ref)
            rj.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
            print(name, json.dumps(row(res[name]), ensure_ascii=False), flush=True)
    order = [k for k in MODELS if k in res]
    write_md({k: res[k] for k in order})


if __name__ == "__main__":
    main()
