#!/bin/bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
d=../docs/experiments/robust13
p=/data/Neu/.conda/envs/unitree-mjlab-120/bin/python
"$p" -u "$d/choose_controller.py" > "$d/choose.log" 2>&1
for cm in 13 20; do
  "$p" "$d/verify.py" "$d/selected.json" "0.$cm" > "$d/selected_${cm}.tmp"
  mv "$d/selected_${cm}.tmp" "$d/selected_${cm}.csv"
done
