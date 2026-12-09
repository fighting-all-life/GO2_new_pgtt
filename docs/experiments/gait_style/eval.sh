#!/bin/bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
d=../docs/experiments/gait_style
while tmux has-session -t '=pgtt_gait_style' 2>/dev/null; do sleep 10; done
/data/Neu/.conda/envs/unitree-mjlab-120/bin/python deploy/evaluate_starts.py policies/policy_go2_pgtt_level13_run0 --gait_style "$d/generation_14.json" > "$d/final_poses.tmp"
mv "$d/final_poses.tmp" "$d/final_poses.csv"
