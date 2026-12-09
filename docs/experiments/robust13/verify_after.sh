#!/bin/bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
d=../docs/experiments/robust13
while tmux has-session -t '=pgtt_robust13_fit' 2>/dev/null; do sleep 15; done
/data/Neu/.conda/envs/unitree-mjlab-120/bin/python "$d/verify.py" "$d/fit_15.json" > "$d/verified.tmp"
mv "$d/verified.tmp" "$d/verified.csv"
