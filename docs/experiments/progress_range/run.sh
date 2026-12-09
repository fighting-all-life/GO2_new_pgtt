#!/bin/bash
set -euo pipefail
cd /data/Neu/ZhangXingMing_2500963/Pgtt/phase_guided_terrain_traversal
export PGTT_LOCAL_ASSETS=1 CUDA_VISIBLE_DEVICES=4 XLA_PYTHON_CLIENT_PREALLOCATE=false MPLBACKEND=Agg PYTHONPATH="$PWD"
dst=../docs/experiments/progress_range
exec > >(tee -a "$dst/run.log") 2>&1
/data/Neu/ZhangXingMing_2500963/conda-envs/pgtt-mjx/bin/python -u training/train.py --index progress_range_ft13 --ascent_course --progress_weight 6 --sagittal_gain 1.5 --init_policy policies/policy_go2_pgtt_level13_run0 --terrain_file terrains/ascent_mix.npy --num_envs 256 --num_eval_envs 8 --batch_size 64 --num_minibatches 4 --num_timesteps 10240000 --num_evals 11 --learning_rate 0.00003
/data/Neu/.conda/envs/unitree-mjlab-120/bin/python - <<'PY' | tee "$dst/stairs.csv"
import sys
sys.path.insert(0,'deploy')
from check_go2_stairs import load_path,trial
from pathlib import Path
import torch
torch.set_num_threads(1)
print('rise_cm,result,sim_s,max_x_m')
with torch.inference_mode():
    policy=load_path(Path('policies/policy_progress_range_ft13'))
    for cm in (0,7,13,20):
        result,t,x=trial(policy,cm/100,swing_gain=1.5)
        print(f'{cm},{result},{t:.3f},{x:.3f}')
PY

/data/Neu/.conda/envs/unitree-mjlab-120/bin/python deploy/evaluate_starts.py policies/policy_progress_range_ft13 --sagittal_gain 1.5 > "$dst/final_poses.tmp"
mv "$dst/final_poses.tmp" "$dst/final_poses.csv"
