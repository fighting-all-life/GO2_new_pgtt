#!/bin/bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
d=../docs/experiments/robust13
p=/data/Neu/.conda/envs/unitree-mjlab-120/bin/python
"$p" -u "$d/fit_width.py" > "$d/width.log" 2>&1
"$p" "$d/verify.py" "$d/width_14.json" > "$d/width_check.tmp"
mv "$d/width_check.tmp" "$d/width_check.csv"
