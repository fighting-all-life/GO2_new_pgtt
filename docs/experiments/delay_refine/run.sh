#!/usr/bin/env bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
d=../docs/experiments/delay_refine
s=../docs/experiments/delay_history
p=/data/Neu/.conda/envs/unitree-mjlab-120/bin/python
"$p" -u "$s/fit.py" --resume "$s/iteration_4.pt" --out "$d" --episodes 280 --rounds 6 > "$d/train.log" 2>&1
"$p" "$s/verify.py" "$d/iteration_5.pt" > "$d/holdout.csv"
