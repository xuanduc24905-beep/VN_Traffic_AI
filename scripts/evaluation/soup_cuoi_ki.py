"""Model soup: trung bình trọng số best.pt của các seed cs_full (42, 0, 1) → weights/soup/cs_full_soup.pt.

Cả 3 run cùng khởi tạo từ yolov8s COCO, cùng dữ liệu và bị L2-SP kéo gần COCO → thường nằm cùng một "lưu vực"
nên trung bình trọng số (Wortsman và cs., 2022, "uniform soup") cho được một model dùng như model thường
(không tốn thêm thời gian suy luận). Thống kê BatchNorm (running_mean/var) cũng lấy trung bình — xấp xỉ, chưa hiệu
chỉnh lại. Soup chỉ được chọn làm model cuối nếu VAL tốt hơn từng seed (không xét test).

Chạy: python scripts/evaluation/soup_cuoi_ki.py [--runs cs_full cs_full_s0 cs_full_s1]
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "weights" / "soup" / "cs_full_soup.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["cs_full", "cs_full_s0", "cs_full_s1"])
    a = ap.parse_args()
    cks = [torch.load(ROOT / "runs" / "detect" / r / "weights" / "best.pt", map_location="cpu", weights_only=False)
           for r in a.runs]
    sds = [c["model"].float().state_dict() for c in cks]
    avg = {}
    for k, v in sds[0].items():
        if v.dtype.is_floating_point:
            avg[k] = sum(sd[k] for sd in sds) / len(sds)
        else:
            avg[k] = v  # num_batches_tracked
    out = deepcopy(cks[0])
    out["model"].load_state_dict(avg)
    out["model"] = out["model"].half()
    out.update(epoch=-1, optimizer=None, ema=None, updates=None, best_fitness=None,
               train_args={**cks[0]["train_args"], "name": "cs_full_soup"}, soup_of=a.runs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, OUT)
    print(f"soup {a.runs} → {OUT}")


if __name__ == "__main__":
    main()
