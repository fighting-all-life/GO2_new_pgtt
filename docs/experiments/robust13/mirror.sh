#!/bin/bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
d=../docs/experiments/robust13
p=/data/Neu/.conda/envs/unitree-mjlab-120/bin/python
"$p" -u "$d/fit_mirror.py" > "$d/mirror.log" 2>&1
"$p" "$d/verify.py" "$d/mirror_14.json" > "$d/mirror_check.tmp"
mv "$d/mirror_check.tmp" "$d/mirror_check.csv"
