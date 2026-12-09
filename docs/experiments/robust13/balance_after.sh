#!/bin/bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
d=../docs/experiments/robust13
while tmux has-session -t '=pgtt_balance' 2>/dev/null; do sleep 15; done
/data/Neu/.conda/envs/unitree-mjlab-120/bin/python "$d/verify.py" "$d/balance_23.json" > "$d/balance_check.tmp"
mv "$d/balance_check.tmp" "$d/balance_check.csv"
