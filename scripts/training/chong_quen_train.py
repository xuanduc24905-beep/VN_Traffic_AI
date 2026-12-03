"""Bước 3 (LR thấp) và bước 5 (L2-SP, EWC) — chống quên kiến thức COCO khi fine-tune YOLOv8s.

Mọi run dùng đúng cấu hình S2 (V6split, không freeze, 30 epoch, imgsz 960, RECIPE) để so được với S1/S2.

  lowlr    : như S2 nhưng lr0 = 0.002 (S2 dùng 0.01)
  l2sp_lo/mid/hi : loss + λ·Σ(w − w_COCO)² trên backbone + neck (layer 0..21), λ = 0.1 / 1 / 10 × λ_c
  ewc      : loss + λ_mid·Σ F̂·(w − w_COCO)²,  F̂ = Fisher (tính trên ảnh COCO) chuẩn hoá về trung bình 1
  l2sp_coco5k : như l2sp_mid nhưng train trên V6split + 5.000 ảnh COCO (replay, build_v6split_coco.py)
  t1_bigtruck : như l2sp_coco5k, giữ xe tải COCO cỡ lớn (build_v6split_coco.py --keep-big-trucks)
  t2_truckx2  : như l2sp_coco5k, nhân đôi ảnh VN có xe tải (build_v6split_coco_truckx2.py)
  t2_pseudo / t2_pseudo50 / t2_pseudo70 : như t2_truckx2 + khung VN nhãn giả yolov8x ngưỡng 0.6 / 0.5 / 0.7
                (build_v6split_pseudo.py)
  t2_ghep / t2_ghep50 / t2_ghep70 : như t2_truckx2 + cùng khung VN đó với nhãn NGƯỜI GÁN gốc + bù hộp yolov8x
                không trùng (build_v6split_pseudo.py --mode ghep); t2_ghep_nocctv: bỏ khung Đà Nẵng (--no-cctv)
  t2_tron     : ghép cho khung SOICT/VNv3 + nhãn giả thuần cho khung Đà Nẵng (--mode tron)
  g_e50 / g_lam04 / g_lam20 : như t2_ghep_nocctv nhưng 50 epoch (close_mosaic 10) / λ_rel 0.4 / λ_rel 2.0
  cs_*     : CUỐI KÌ trên bộ chia theo khung cảnh CK_scene (build_ck_scene.py), 30 epoch, bảng ablation:
             cs_default (Ultralytics mặc định, imgsz 640) → cs_recipe (RECIPE) → cs_l2sp → cs_coco → cs_tx2 → cs_full;
             cs_full chạy 3 seed (42, 0, 1); cs_lam04 / cs_lam20: cs_full với λ_rel 0,4 / 2,0
  probe    : chạy ngắn với λ = 0 để đo λ_c (xem dưới) và kiểm tra trainer

Cài đặt: phạt được cộng trực tiếp vào gradient trong optimizer_step (sau khi unscale AMP, trước clip/step):
  grad += 2λ·F̂·(w − w_COCO). Không đổi cấu trúc model → best.pt mở được ở mọi nơi như bình thường.
Weight decay mặc định vẫn giữ.
λ_c = (trung bình |grad dữ liệu| ở backbone) / (2 · trung bình |w_S2 − w_COCO|): ở mức trôi trọng số của S2,
lực kéo về COCO bằng lực của dữ liệu. Đo bằng run probe → weights/chong_quen_lambda.json.
Fisher: scripts/training/chong_quen_fisher.py → weights/chong_quen_fisher.pt

Ghim Ultralytics 8.4.142 (optimizer_step được chép theo bản này).

Chạy: python scripts/training/chong_quen_train.py --run probe|lowlr|l2sp_lo|l2sp_mid|l2sp_hi|ewc
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "training"))
from v5plus_clean_train import RECIPE  # noqa: E402

DATA = ROOT / "data" / "data_v6split.yaml"
DATA_COCO = ROOT / "data" / "data_v6split_coco.yaml"  # V6split + 5.000 ảnh COCO (replay)
DATA_COCO_TK = ROOT / "data" / "data_v6split_coco_tk.yaml"  # T1: + giữ xe tải COCO cỡ lớn
DATA_COCO_TX2 = ROOT / "data" / "data_v6split_coco_tx2.yaml"  # T2: + nhân đôi ảnh VN có xe tải
DATA_PSEUDO = ROOT / "data" / "data_v6split_pseudo.yaml"  # T2 + nhãn giả yolov8x conf >= 0.6
DATA_PSEUDO_50 = ROOT / "data" / "data_v6split_pseudo_c50.yaml"  # ngưỡng 0.5
DATA_PSEUDO_70 = ROOT / "data" / "data_v6split_pseudo_c70.yaml"  # ngưỡng 0.7
DATA_GHEP = ROOT / "data" / "data_v6split_pseudo_ghep.yaml"  # T2 + khung VN nhãn người gán + bù yolov8x 0.6
DATA_GHEP_50 = ROOT / "data" / "data_v6split_pseudo_c50_ghep.yaml"
DATA_GHEP_70 = ROOT / "data" / "data_v6split_pseudo_c70_ghep.yaml"
CK = {k: ROOT / "data" / f"data_ck_scene{v}.yaml" for k, v in
      (("D0", ""), ("D1", "_coco"), ("D2", "_coco_tx2"), ("D3", "_full"))}  # build_ck_scene.py
# Cấu hình "mặc định Ultralytics" (cs_default): chỉ đặt số epoch, batch, seed; còn lại mặc định (imgsz 640,
# tăng cường mặc định, lr tuyến tính, không L2-SP). cache="disk" chỉ để nhanh, không đổi kết quả.
DEFAULT_ARGS = dict(imgsz=640, batch=16, cache="disk", workers=8, save_period=10, exist_ok=True)
RUNS = ROOT / "runs" / "detect"
COCO = ROOT / "yolov8s.pt"
S2_BEST = ROOT / "runs" / "detect" / "v6split_f2_nofreeze" / "weights" / "best.pt"
LAMBDA_JSON = ROOT / "weights" / "chong_quen_lambda.json"
FISHER_PT = ROOT / "weights" / "chong_quen_fisher.pt"
SEED, EPOCHS, HEAD_IDX = 42, 30, 22
ULTRA_VERSION = "8.4.142"

RUNS_CFG = {
    "lowlr": dict(name="cq_lowlr_s2", lam=None, lr0=0.002),
    "l2sp_lo": dict(name="cq_l2sp_lo", lam=0.1),
    "l2sp_mid": dict(name="cq_l2sp_mid", lam=1.0),
    "l2sp_hi": dict(name="cq_l2sp_hi", lam=10.0),
    "ewc": dict(name="cq_ewc", lam=1.0, fisher=True),
    "l2sp_coco5k": dict(name="cq_l2sp_mid_coco5k", lam=1.0, data=DATA_COCO),
    "t1_bigtruck": dict(name="cq_l2sp_coco5k_bigtruck", lam=1.0, data=DATA_COCO_TK),
    "t2_truckx2": dict(name="cq_l2sp_coco5k_truckx2", lam=1.0, data=DATA_COCO_TX2),
    "t2_pseudo": dict(name="ck_t2_pseudo60", lam=1.0, data=DATA_PSEUDO),
    "t2_pseudo50": dict(name="ck_t2_pseudo50", lam=1.0, data=DATA_PSEUDO_50),
    "t2_pseudo70": dict(name="ck_t2_pseudo70", lam=1.0, data=DATA_PSEUDO_70),
    "t2_ghep": dict(name="ck_t2_ghep60", lam=1.0, data=DATA_GHEP),
    "t2_ghep50": dict(name="ck_t2_ghep50", lam=1.0, data=DATA_GHEP_50),
    "t2_ghep70": dict(name="ck_t2_ghep70", lam=1.0, data=DATA_GHEP_70),
    "t2_tron": dict(name="ck_t2_tron60", lam=1.0, data=ROOT / "data" / "data_v6split_pseudo_tron.yaml"),  # ghép SOICT/VNv3 + nhãn giả Đà Nẵng
    "t2_ghep_nocctv": dict(name="ck_t2_ghep60_nocctv", lam=1.0,
                           data=ROOT / "data" / "data_v6split_pseudo_ghep_nocctv.yaml"),  # bỏ khung Đà Nẵng
    # cấu hình thắng mục 2 (t2_ghep_nocctv): train dài và dò lại λ khi đã có COCO replay
    "g_e50": dict(name="ck_g_e50", lam=1.0, epochs=50, data=ROOT / "data" / "data_v6split_pseudo_ghep_nocctv.yaml"),
    "g_lam04": dict(name="ck_g_lam04", lam=0.4, data=ROOT / "data" / "data_v6split_pseudo_ghep_nocctv.yaml"),
    "g_lam20": dict(name="ck_g_lam20", lam=2.0, data=ROOT / "data" / "data_v6split_pseudo_ghep_nocctv.yaml"),
    # ---- Cuối kì trên bộ chia theo khung cảnh CK_scene (build_ck_scene.py), mọi run 30 epoch ----
    "cs_default": dict(name="cs_default", lam=None, default=True, epochs=30, data=CK["D0"]),  # Ultralytics mặc định
    "cs_recipe": dict(name="cs_recipe", lam=None, epochs=30, data=CK["D0"]),  # + RECIPE (imgsz 960, tăng cường)
    "cs_l2sp": dict(name="cs_l2sp", lam=1.0, epochs=30, data=CK["D0"]),  # + L2-SP
    "cs_coco": dict(name="cs_coco", lam=1.0, epochs=30, data=CK["D1"]),  # + 5.000 ảnh COCO
    "cs_tx2": dict(name="cs_tx2", lam=1.0, epochs=30, data=CK["D2"]),  # + nhân đôi ảnh có xe tải
    "cs_full": dict(name="cs_full", lam=1.0, epochs=30, data=CK["D3"]),  # + khung SOICT thêm (cấu hình cuối)
    "cs_lam04": dict(name="cs_lam04", lam=0.4, epochs=30, data=CK["D3"]),
    "cs_lam20": dict(name="cs_lam20", lam=2.0, epochs=30, data=CK["D3"]),
    "probe": dict(name="cq_probe", lam=0.0, probe=True),
}


def penalized(name: str) -> bool:
    parts = name.split(".")
    return parts[0] == "model" and parts[1].isdigit() and int(parts[1]) < HEAD_IDX


def make_trainer(lam_abs: float, fisher: dict | None, probe: bool):
    from ultralytics.models.yolo.detect import DetectionTrainer

    class AnchorTrainer(DetectionTrainer):
        """DetectionTrainer + phạt kéo trọng số về COCO (L2-SP / EWC)."""

        _ref = None
        _stats = []

        def _anchor(self):
            if self._ref is None:
                from ultralytics import YOLO
                coco = YOLO(str(COCO)).model.float().state_dict()
                ref, fis = {}, {}
                for n, p in self.model.named_parameters():
                    if penalized(n) and n in coco and coco[n].shape == p.shape:
                        ref[n] = coco[n].to(p.device, torch.float32)
                        if fisher is not None:
                            fis[n] = fisher[n].to(p.device, torch.float32)
                type(self)._ref, type(self)._fis = ref, fis
            return self._ref, self._fis

        def optimizer_step(self):
            self.scaler.unscale_(self.optimizer)
            ref, fis = self._anchor()
            if probe:
                g = [p.grad.abs().mean().item() for n, p in self.model.named_parameters()
                     if n in ref and p.grad is not None]
                if g:
                    type(self)._stats.append(sum(g) / len(g))
            if lam_abs > 0:
                with torch.no_grad():
                    for n, p in self.model.named_parameters():
                        if n in ref and p.grad is not None:
                            d = p.detach().float() - ref[n]
                            if fis:
                                d = d * fis[n]
                            p.grad.add_((2.0 * lam_abs) * d.to(p.grad.dtype))
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            if self.ema:
                self.ema.update(self.model)

    return AnchorTrainer


def drift_s2() -> float:
    from ultralytics import YOLO
    a = YOLO(str(S2_BEST)).model.float().state_dict()
    c = YOLO(str(COCO)).model.float().state_dict()
    tot, n = 0.0, 0
    for k, v in a.items():
        if penalized(k) and k in c and v.dtype.is_floating_point and c[k].shape == v.shape and \
                not k.endswith(("running_mean", "running_var", "num_batches_tracked")):
            tot += (v - c[k]).abs().sum().item()
            n += v.numel()
    return tot / n


def run(key: str, seed: int = SEED):
    import ultralytics
    from ultralytics import YOLO

    assert ultralytics.__version__ == ULTRA_VERSION, f"Cần Ultralytics {ULTRA_VERSION}, đang có {ultralytics.__version__}"
    cfg = RUNS_CFG[key]
    recipe = dict(RECIPE, epochs=cfg.get("epochs", EPOCHS))  # close_mosaic 10 giữ nguyên theo RECIPE
    if cfg.get("lr0"):
        recipe["lr0"] = cfg["lr0"]
    probe = cfg.get("probe", False)
    if probe:
        recipe.update(epochs=1, fraction=0.3, save_period=-1, plots=False, exist_ok=True)

    lam_abs, fisher = 0.0, None
    if cfg["lam"]:
        lam_c = json.loads(LAMBDA_JSON.read_text())["lambda_c"]
        lam_abs = cfg["lam"] * lam_c
    if cfg.get("fisher"):
        fisher = torch.load(FISHER_PT, map_location="cpu")
    trainer = make_trainer(lam_abs, fisher, probe) if (cfg["lam"] is not None) else None

    name = cfg["name"] if seed == SEED else f'{cfg["name"]}_s{seed}'  # seed khác → run riêng
    out = RUNS / name
    last = out / "weights" / "last.pt"
    if last.exists() and not probe:
        YOLO(str(last)).train(resume=True, trainer=trainer)
    elif cfg.get("default"):
        YOLO(str(COCO)).train(data=str(cfg["data"]), seed=seed, epochs=recipe["epochs"], patience=recipe["epochs"],
                              project=str(RUNS), name=name, **DEFAULT_ARGS)
    else:
        YOLO(str(COCO)).train(data=str(cfg.get("data", DATA)), seed=seed, patience=recipe["epochs"], freeze=None, project=str(RUNS),
                              name=name, trainer=trainer, **recipe)
    if trainer is not None and not probe:
        (out / "chong_quen_cfg.json").write_text(json.dumps(
            {"lambda_rel": cfg["lam"], "lambda_abs": lam_abs, "fisher": bool(fisher),
             "penalized_layers": f"0..{HEAD_IDX - 1}"}, indent=1))
    if probe:
        st = trainer._stats
        st = st[len(st) // 4:] if len(st) > 8 else st
        g = sorted(st)[len(st) // 2]
        d = drift_s2()
        res = {"median_mean_abs_grad": g, "mean_abs_drift_S2": d, "lambda_c": g / (2 * d), "n_steps": len(trainer._stats)}
        LAMBDA_JSON.parent.mkdir(parents=True, exist_ok=True)
        LAMBDA_JSON.write_text(json.dumps(res, indent=1))
        print("[probe]", res, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=list(RUNS_CFG), required=True)
    ap.add_argument("--seed", type=int, default=SEED, help="mặc định 42; seed khác lưu vào <tên run>_s<seed>")
    a = ap.parse_args()
    run(a.run, a.seed)
