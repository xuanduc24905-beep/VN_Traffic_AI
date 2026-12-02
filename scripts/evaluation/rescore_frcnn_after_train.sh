#!/usr/bin/env bash
# Cho Faster R-CNN V5_scene train xong (weights/trained/frcnn_v5_scene/DONE), roi neu best.pt moi hon du doan da cham
# thi xoa du doan + ket qua cu cua frcnn va cham lai (frcnn -> coco -> select -> boot).
# Chay: nohup setsid bash scripts/evaluation/rescore_frcnn_after_train.sh > logs/rescore_frcnn.log 2>&1 &
set -euo pipefail
ROOT=/home/xuand/vn_traffic_ai
W=$ROOT/weights/trained/frcnn_v5_scene
E=$ROOT/outputs/v5_scene_eval
PY=/home/xuand/miniconda3/envs/vehicle_env/bin/python
until [ -f "$W/DONE" ]; do sleep 300; done
# doi cac buoc cham khac (neu dang chay) xong
while ps -eo cmd | grep 'scripts/evaluation/v5_scene_eval.py' | grep -qv grep; do sleep 60; done
if [ -f "$E/pred_test_frcnn.npz" ] && [ "$W/best.pt" -ot "$E/pred_test_frcnn.npz" ]; then
    echo "[$(date '+%F %H:%M')] best.pt khong doi sau khi train tiep -> giu ket qua da cham"; exit 0
fi
echo "[$(date '+%F %H:%M')] best.pt moi -> cham lai Faster R-CNN"
rm -f "$E"/pred_*_frcnn.npz
"$PY" - <<EOF
import json, pathlib
p = pathlib.Path("$E/pycocotools.json")
if p.exists():
    d = json.loads(p.read_text())
    p.write_text(json.dumps({k: v for k, v in d.items() if not k.endswith("/frcnn")}, indent=1, ensure_ascii=False))
EOF
cd "$ROOT"
"$PY" scripts/evaluation/v5_scene_eval.py frcnn coco select boot
echo "[$(date '+%F %H:%M')] xong"
