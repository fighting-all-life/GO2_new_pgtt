#!/bin/bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
d=../docs/experiments/high_riser
while tmux has-session -t '=pgtt_high_riser' 2>/dev/null; do sleep 15; done
/data/Neu/.conda/envs/unitree-mjlab-120/bin/python deploy/evaluate_starts.py policies/policy_ascent_range_ft13 --sagittal_gain 1.5 --high_step_style "$d/generation_29.json" > "$d/final_poses.tmp"
mv "$d/final_poses.tmp" "$d/final_poses.csv"
