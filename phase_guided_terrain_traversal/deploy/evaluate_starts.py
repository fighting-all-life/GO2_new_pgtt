"""Evaluate a saved Go2 policy at fixed starting poses shared across variants."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import numpy as np
import sys
import torch

from check_go2_stairs import load_path, trial
from observation_stress import ObservationStress

if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('policy', type=Path)
    parser.add_argument('--profile', choices=['clean', 'map', 'imu', 'motor'], default='clean')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument("--sagittal_gain", type=float, default=1.)
    parser.add_argument('--gait_style', type=Path, help='JSON with fitted gait parameters')
    parser.add_argument('--high_step_style', type=Path, help='JSON with high-riser joint offsets')
    args = parser.parse_args()
    high_step = None if args.high_step_style is None else np.array(json.loads(args.high_step_style.read_text())['params'])
    gait_params = None if args.gait_style is None else np.array(json.loads(args.gait_style.read_text())['params'])
    torch.set_num_threads(1)
    writer = csv.writer(sys.stdout)
    writer.writerow(['rise_cm', 'start_x', 'start_y', 'start_yaw', 'result', 'sim_s', 'max_x_m'])
    with torch.inference_mode():
        policy = load_path(args.policy)
        for cm in (0, 7, 13, 20):
            for x, y, yaw in [(0, 0, 0), (-.15, .08, .08), (.12, -.10, -.12)]:
                stress = None if args.profile == "clean" else ObservationStress(args.profile, args.seed)
                result, t, far = trial(policy, cm/100, start_x=x, start_y=y, start_yaw=yaw, stress=stress, swing_gain=args.sagittal_gain, gait_params=gait_params, high_step_params=high_step)
                writer.writerow([cm, x, y, yaw, result, round(t, 3), round(far, 3)])
                sys.stdout.flush()
