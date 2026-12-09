#!/bin/bash
set -eu
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
export PGTT_LOCAL_ASSETS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MPLBACKEND=Agg PYTHONPATH="$PWD"
d=../docs/experiments/high_swing_map
train=/data/Neu/ZhangXingMing_2500963/conda-envs/pgtt-mjx/bin/python
evaluate=/data/Neu/.conda/envs/unitree-mjlab-120/bin/python
mode=$1
for seed in 0 1 2; do
  name="high_swing_${mode}_s${seed}"
  "$train" -u training/train.py --index "$name" --seed "$seed" --ascent_course --roll_stability --swing_path --stress_profile "$mode" --sagittal_gain 1.5 --init_policy policies/policy_robust13_clean --terrain_file terrains/level20.npy --num_envs 256 --batch_size 64 --num_minibatches 4 --num_eval_envs 8 --num_timesteps 5120000 --num_evals 6 --learning_rate .000015 > "$d/$name.log" 2>&1
  for cm in 13 20; do
    "$evaluate" ../docs/experiments/ascent_range/holdout.py "policies/policy_$name" "0.$cm" > "$d/${name}_${cm}.tmp"
    mv "$d/${name}_${cm}.tmp" "$d/${name}_${cm}.csv"
  done
  echo "高台阶摆腿 PPO，$mode 种子 $seed 已完成训练及 13/20 cm MuJoCo 复测。结果见 experiments/high_swing_map。" >> ../docs/进度改进与问题日志.md
done
