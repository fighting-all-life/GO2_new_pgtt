#!/usr/bin/env bash
set -euo pipefail
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
d=../docs/experiments/ascent_mix
while tmux has-session -t '=pgtt_ascent_mix' 2>/dev/null; do sleep 15; done
test -f checks_stairs/checkpoint_ascent_mix_ft13/1024000/_CHECKPOINT_METADATA
test "$(wc -l < "$d/stairs.csv")" -eq 5
/data/Neu/.conda/envs/unitree-mjlab-120/bin/python deploy/evaluate_starts.py policies/policy_ascent_mix_ft13 > "$d/final_poses.tmp"
mv "$d/final_poses.tmp" "$d/final_poses.csv"
