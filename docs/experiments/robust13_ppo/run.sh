#!/bin/bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
export PGTT_LOCAL_ASSETS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MPLBACKEND=Agg PYTHONPATH="$PWD"
d=../docs/experiments/robust13_ppo
mode=$1
p=/data/Neu/ZhangXingMing_2500963/conda-envs/pgtt-mjx/bin/python
eval_py=/data/Neu/.conda/envs/unitree-mjlab-120/bin/python
"$p" -u training/train.py --index "robust13_$mode" --ascent_course --roll_stability --stress_profile "$mode" --sagittal_gain 1.5 --init_policy policies/policy_ascent_range_ft13 --terrain_file terrains/robust13.npy --num_envs 256 --batch_size 64 --num_minibatches 4 --num_eval_envs 8 --num_timesteps 5120000 --num_evals 6 --learning_rate .000015 > "$d/$mode.log" 2>&1
"$eval_py" ../docs/experiments/ascent_range/holdout.py "policies/policy_robust13_$mode" > "$d/$mode.tmp"
mv "$d/$mode.tmp" "$d/$mode.csv"
