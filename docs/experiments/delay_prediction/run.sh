#!/bin/bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
p=/data/Neu/.conda/envs/unitree-mjlab-120/bin/python
d=../docs/experiments/delay_prediction
"$p" "$d/train.py" > "$d/train.log" 2>&1
"$p" "$d/evaluate.py" > "$d/motor.csv"
