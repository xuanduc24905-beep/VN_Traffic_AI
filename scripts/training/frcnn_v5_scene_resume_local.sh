#!/usr/bin/env bash
# Train tiep Faster R-CNN V5_scene tren MAY tu last.pt cua Colab (cung cau hinh 30 epoch).
# - Cho hang doi YOLO (scripts/training/v5_scene_train.py) chay xong roi moi bat dau, de khong tranh GPU.
# - Notebook tu doc weights/trained/frcnn_v5_scene/last.pt, kiem tra config.json trung cau hinh, ghi env_local.json
#   va resume_history.txt (ghi epoch nao train tren GPU nao).
# Chay:  nohup setsid bash scripts/training/frcnn_v5_scene_resume_local.sh > logs/frcnn_v5_scene_local.log 2>&1 &
set -euo pipefail
ROOT=/home/xuand/vn_traffic_ai
OUT=$ROOT/weights/trained/frcnn_v5_scene
PY=/home/xuand/miniconda3/envs/vehicle_env/bin/python
[ -f "$OUT/last.pt" ] || { echo "chua co $OUT/last.pt"; exit 1; }
while ps -eo cmd | grep 'envs/vehicle_env/bin/python scripts/training/v5_scene_train.py' | grep -qv grep; do
    echo "[$(date '+%F %H:%M')] cho hang doi YOLO xong..."; sleep 300
done
rm -f "$OUT/DONE"
echo "[$(date '+%F %H:%M')] bat dau train tiep Faster R-CNN"
export FRCNN_LOCAL=1 FRCNN_LOCAL_DATA="$ROOT/data/merged_v5_scene" FRCNN_LOCAL_OUT="$OUT"
cd "$OUT"   # thu muc khong co .py, tranh import nham module
"$PY" "$ROOT/scripts/colab/run_notebook_cells.py" "$ROOT/notebooks/frcnn_v5_scene_local.ipynb"
date '+%F %H:%M' > "$OUT/DONE"
echo "[$(date '+%F %H:%M')] xong"
