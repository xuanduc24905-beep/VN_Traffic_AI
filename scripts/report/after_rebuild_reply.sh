#!/usr/bin/env bash
# Sau khi rebuild_after_frcnn.sh dung lai bai v5, sinh lai thu phan hoi phan bien voi so Faster R-CNN cuoi.
cd /home/xuand/vn_traffic_ai
until grep -q "xong: da dung lai" logs/rebuild_after_frcnn.log 2>/dev/null; do sleep 120; done
python3 -I scripts/report/build_reply_v5.py >> logs/rebuild_after_frcnn.log 2>&1
