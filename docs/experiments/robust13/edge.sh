#!/bin/bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
d=../docs/experiments/robust13
p=/data/Neu/.conda/envs/unitree-mjlab-120/bin/python
"$p" -u "$d/fit_edge.py" > "$d/edge.log" 2>&1
"$p" "$d/verify.py" "$d/edge_11.json" > "$d/edge_check.tmp"
mv "$d/edge_check.tmp" "$d/edge_check.csv"
