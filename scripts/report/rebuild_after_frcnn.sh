#!/usr/bin/env bash
# Cho Faster R-CNN V5_scene train xong va buoc cham lai (rescore_frcnn_after_train.sh) ket thuc, roi tinh lai so lieu
# va dung lai bai v5 + xuat PDF bang Word. Ghi ket qua vao logs/rebuild_after_frcnn.log.
set -euo pipefail
ROOT=/home/xuand/vn_traffic_ai
PY=/home/xuand/miniconda3/envs/vehicle_env/bin/python
until [ -f "$ROOT/weights/trained/frcnn_v5_scene/DONE" ]; do sleep 300; done
while ps -eo cmd | grep 'rescore_frcnn_after_train.sh' | grep -qv grep; do sleep 60; done
while ps -eo cmd | grep 'scripts/evaluation/v5_scene_eval.py' | grep -qv grep; do sleep 60; done
cd "$ROOT"
"$PY" scripts/evaluation/v5_scene_paper_numbers.py
"$PY" scripts/report/build_paper_v5.py
W=/mnt/c/Users/xuand/AppData/Local/Temp/ssrc_render_v5
mkdir -p "$W"
cp docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v5.docx "$W/v5.docx"
printf '%s\n' 'param([string]$in,[string]$out)' '$w = New-Object -ComObject Word.Application' '$w.Visible = $false' \
  '$w.DisplayAlerts = 0' 'try { $d = $w.Documents.Open($in, $false, $true); $d.ExportAsFixedFormat($out, 17); $d.Close(0) } finally { $w.Quit() }' \
  > "$W/render.ps1"
timeout 300 powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'C:\Users\xuand\AppData\Local\Temp\ssrc_render_v5\render.ps1' \
  'C:\Users\xuand\AppData\Local\Temp\ssrc_render_v5\v5.docx' 'C:\Users\xuand\AppData\Local\Temp\ssrc_render_v5\v5.pdf' || true
[ -f "$W/v5.pdf" ] && cp "$W/v5.pdf" docs/paper/Nhom02_PhuongTienGiaoThong_BaiBao_SSRC_v5.pdf
rm -rf "$W"
echo "[$(date '+%F %H:%M')] xong: da dung lai bai v5 voi Faster R-CNN 30 epoch"
