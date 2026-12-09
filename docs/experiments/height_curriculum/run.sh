#!/usr/bin/env bash
set -euo pipefail
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
export PGTT_LOCAL_ASSETS=1 CUDA_VISIBLE_DEVICES=6 XLA_PYTHON_CLIENT_PREALLOCATE=false MPLBACKEND=Agg PYTHONPATH="$PWD"
d=../docs/experiments/height_curriculum
eval_py=/data/Neu/.conda/envs/unitree-mjlab-120/bin/python
train_py=/data/Neu/ZhangXingMing_2500963/conda-envs/pgtt-mjx/bin/python
exec > >(tee -a "$d/run.log") 2>&1
"$eval_py" - <<'PY'
import numpy as np
from terrain.ascent_course import build
np.save('terrains/ascent_focus15.npy',build(np.load('terrains/level13.npy'),seed=334,rise_range=(.135,.165)))
PY
"$train_py" -u training/train.py --index focus15 --ascent_course --sagittal_gain 1.5 --init_policy policies/policy_ascent_range_ft13 --terrain_file terrains/ascent_focus15.npy --num_envs 256 --batch_size 64 --num_minibatches 4 --num_eval_envs 8 --num_timesteps 4096000 --num_evals 9 --learning_rate .00002
"$eval_py" deploy/evaluate_starts.py policies/policy_focus15 --sagittal_gain 1.5 > "$d/final_poses.csv"
"$eval_py" ../docs/experiments/rise_curve/eval.py policies/policy_focus15 > "$d/curve.csv"
