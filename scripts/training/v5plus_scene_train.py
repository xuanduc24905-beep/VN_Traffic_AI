#!/usr/bin/env python3
"""Train lai cac cau hinh cua bai bao SSRC tren bo V5+scene (chia theo khung canh camera).

Moi luot doc lai DUNG args.yaml cua luot goc trong bai, chi doi: du lieu (data_v5plus_scene.yaml),
ten luot (tien to sc_), diem khoi tao (cac luot khoi tao am lay sc_baseline thay cho exp_baseline)
va hat giong cua cac luot doi chung. Thu tu = thu tu uu tien cho bai bao.

- Giu khoa logs/cuoi_ki.lock trong suot qua trinh: hang doi cuoi ki (queue_cuoi_ki.sh) tu cho.
- Chay lai duoc: luot co tep DONE thi bo qua; luot dang do (co last.pt) thi resume.
- --dry-run: chi in va kiem tra cau hinh, khong train.

Chay (moi truong danh gia cua bai, Ultralytics 8.4.126):
  /home/xuand/miniconda3/envs/vehicle_env/bin/python scripts/training/v5plus_scene_train.py
  ... --only sc_baseline sc_cw      (chi chay mot so luot)
"""
import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs/detect"
DATA = ROOT / "data/data_v5plus_scene.yaml"
LOCK = ROOT / "logs/cuoi_ki.lock"
BASE_BEST = RUNS / "sc_baseline/weights/best.pt"

# (ten moi, luot goc lay args.yaml, diem khoi tao, kien truc .yaml neu co, ghi de them)
PLAN = [
    ("sc_baseline", "exp_baseline", "yolov8s.pt", None, {}),
    ("sc_cw", "r_clspw_v2", BASE_BEST, None, {}),
    ("sc_ctrl_cw0_s0", "ctrl_cw0_s0", BASE_BEST, None, {"seed": 0}),
    ("sc_ctrl_cw05_s0", "ctrl_cw05_s0", BASE_BEST, None, {"seed": 0}),
    ("sc_ctrl_cw0_s1", "ctrl_cw0_s0", BASE_BEST, None, {"seed": 1}),
    ("sc_ctrl_cw05_s1", "ctrl_cw05_s0", BASE_BEST, None, {"seed": 1}),
    ("sc_ctrl_cw0_s2", "ctrl_cw0_s0", BASE_BEST, None, {"seed": 2}),
    ("sc_ctrl_cw05_s2", "ctrl_cw05_s0", BASE_BEST, None, {"seed": 2}),
    ("sc_p4_scale", "p4_scale_from_baseline", BASE_BEST, None, {}),
    ("sc_r_p2", "r_p2", "yolov8s.pt", "yolov8s-p2.yaml", {}),
    ("sc_r_progressive_s1", "r_progressive_s1", "yolov8s.pt", None, {}),
    ("sc_r_progressive", "r_progressive", RUNS / "sc_r_progressive_s1/weights/best.pt", None, {}),
    ("sc_p4_imgsz1280", "p4_imgsz1280_from_baseline", BASE_BEST, None, {}),
]
DROP = {"save_dir", "model", "data", "name", "project", "resume", "exist_ok", "pretrained"}


def build_cfg(name, orig, extra):
    a = yaml.safe_load(open(RUNS / orig / "args.yaml"))
    # bo khoa None: ban 8.4.142 ghi vai khoa = null ma 8.4.126 khong nhan; bo di thi dung mac dinh (cung la None/rong)
    cfg = {k: v for k, v in a.items() if k not in DROP and v is not None}
    cfg.update(extra)
    cfg.update(data=str(DATA), project=str(RUNS), name=name, exist_ok=True)
    return cfg


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def gpu_free_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.split(",")
        return int(out[1]) - int(out[0])
    except Exception:
        return -1


def run_one(name, orig, init, arch, extra, dry):
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    d = RUNS / name
    if (d / "DONE").exists():
        log(f"{name}: da xong, bo qua")
        return
    cfg = build_cfg(name, orig, extra)
    get_cfg(overrides=cfg)  # bao loi ngay neu co khoa khong hop le voi ban Ultralytics nay
    diff = {k: cfg[k] for k in ("epochs", "patience", "batch", "imgsz", "lr0", "lrf", "cls_pw", "seed",
                                "close_mosaic", "copy_paste", "scale", "translate", "mixup") if k in cfg}
    log(f"{name} <- args cua {orig}; khoi tao {Path(str(init)).name}{' + ' + arch if arch else ''}; {diff}")
    if dry:
        return
    init = init if isinstance(init, Path) else ROOT / init
    if not init.exists():
        raise SystemExit(f"{name}: chua co diem khoi tao {init}")
    last = d / "weights/last.pt"
    if last.exists():
        log(f"{name}: tiep tuc tu {last}")
        try:
            YOLO(str(last)).train(resume=True)
        except AssertionError as e:  # luot da train xong nhung chua kip ghi DONE
            if "finished" not in str(e):
                raise
            log(f"{name}: {e}")
    else:
        model = YOLO(arch).load(str(init)) if arch else YOLO(str(init))
        model.train(**cfg)
    (d / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"{name}: xong")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not DATA.exists():
        raise SystemExit("Chua co data/data_v5plus_scene.yaml: chay scripts/data_prep/build_v5plus_scene.py truoc")
    plan = [p for p in PLAN if a.only is None or p[0] in a.only]
    if a.dry_run:
        for p in plan:
            run_one(*p, dry=True)
        return
    LOCK.parent.mkdir(exist_ok=True)
    fh = open(LOCK, "a")
    log(f"Cho khoa {LOCK} (hang doi cuoi ki dang chay thi doi den khi buoc hien tai xong)...")
    fcntl.flock(fh, fcntl.LOCK_EX)
    log(f"Da giu khoa. GPU con trong {gpu_free_mb()} MiB")
    for p in plan:
        run_one(*p, dry=False)
    log("Hoan tat tat ca cac luot")


if __name__ == "__main__":
    sys.exit(main())
