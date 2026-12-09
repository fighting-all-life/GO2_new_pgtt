#!/bin/bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
d=../docs/experiments/robust13
while tmux has-session -t '=pgtt_balance' 2>/dev/null; do sleep 15; done
p=/data/Neu/.conda/envs/unitree-mjlab-120/bin/python
"$p" -u "$d/fit_heading.py" > "$d/heading.log" 2>&1
"$p" "$d/verify.py" "$d/heading_20.json" > "$d/heading_check.tmp"
mv "$d/heading_check.tmp" "$d/heading_check.csv"
