"""Run the frozen mirror controller on one configurable MuJoCo flight."""
import argparse
from pathlib import Path
import json
import torch
from riser_policy import build_riser_policy
from ascent_config import gait_parameters
from check_go2_stairs import load_path, trial
from observation_stress import ObservationStress
from predictive_drive import PredictiveDrive, create_replica


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('policies/go2_stair_ascent.json'))
    parser.add_argument('--rise', type=float, default=.13)
    parser.add_argument('--start', nargs=3, type=float, metavar=('X','Y','YAW'), default=(0.,0.,0.))
    parser.add_argument('--tread', type=float, default=.35)
    parser.add_argument('--edge', type=float, default=1.)
    parser.add_argument('--profile', choices=['clean','map','imu','motor'], default='clean')
    parser.add_argument('--seed', type=int, default=902)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    drive_delay = .02 if args.profile == 'motor' else 0.
    heightmap_hz = 10. if args.profile == 'map' else 50.
    parameters = gait_parameters(config, heightmap_hz, drive_delay)
    if any(parameters[15:22]) or any(parameters[26:30]):
        parser.error('This entry point supports the frozen controller with fixed velocity command.')
    torch.set_num_threads(1)
    policy, parameters = build_riser_policy(config, lambda name: load_path(Path('policies')/name),
                                            heightmap_hz, drive_delay)
    frequency, gain = parameters[:2]
    stress, forecast = None, None
    if drive_delay:
        stress = PredictiveDrive(create_replica(), policy)
        stress.frequency, stress.gain = frequency, gain
        forecast = stress.correct
    elif args.profile != 'clean':
        stress = ObservationStress(args.profile, args.seed)
    with torch.inference_mode():
        result, time, distance = trial(policy, args.rise, start_x=args.start[0], start_y=args.start[1],
                                      start_yaw=args.start[2], first_edge=args.edge, tread=args.tread,
                                      frequency=frequency, swing_gain=gain, stress=stress, forecast=forecast)
    print(f'{result}, time_s={time:.3f}, max_x_m={distance:.3f}')


if __name__ == '__main__':
    main()
