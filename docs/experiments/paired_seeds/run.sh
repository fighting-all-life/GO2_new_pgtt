#!/usr/bin/env bash
set -euo pipefail
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
export PGTT_LOCAL_ASSETS=1 CUDA_VISIBLE_DEVICES=4 XLA_PYTHON_CLIENT_PREALLOCATE=false MPLBACKEND=Agg PYTHONPATH="$PWD"
d=../docs/experiments/paired_seeds
train_py=/data/Neu/ZhangXingMing_2500963/conda-envs/pgtt-mjx/bin/python
eval_py=/data/Neu/.conda/envs/unitree-mjlab-120/bin/python
for seed in 1 2; do
  for gain in 1.5 1.0; do
    tag=paired_s${seed}_g${gain}
    "$train_py" -u training/train.py --index "$tag" --seed "$seed" --ascent_course --sagittal_gain "$gain" --init_policy policies/policy_go2_pgtt_level13_run0 --terrain_file terrains/ascent_mix.npy --num_envs 128 --num_eval_envs 8 --batch_size 64 --num_minibatches 4 --num_timesteps 1024000 --num_evals 6 --learning_rate .00003 > "$d/$tag.log" 2>&1
    "$eval_py" deploy/evaluate_starts.py "policies/policy_$tag" --sagittal_gain "$gain" > "$d/$tag.tmp"
    mv "$d/$tag.tmp" "$d/$tag.csv"
  done
done
