"""Native MuJoCo comparison of the deployed controllers, with paired perturbations."""
import argparse
import csv
from itertools import product
from multiprocessing import Pool

import paired_stairs as stairs
from paired_stairs import mujoco, np
from deploy.deploy_new.controller import Controller


def run(case):
    mode, scenario, seed = case
    rng = np.random.default_rng(2310 + seed)
    height = 13 if scenario == 'hold' else 0
    m, edge, tread, _, heights, _ = stairs.scene(str(height), 'up', seed)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key('home').id)
    if height:
        d.qpos[0] = edge - .40
    mujoco.mj_forward(m, d)
    actor = Controller(50) if mode == 'original' else Controller(
        50, stabilized=True, speed_assist=mode == 'stable', heading_assist=mode == 'stable')
    origin = d.qpos[:2].copy()
    targets, roll, pitch, gyro = [], [], [], []
    push = {'left': 1., 'right': -1.}.get(scenario, 0.)
    start = 800 if seed == 0 else int(rng.integers(500, 1100))
    push *= 60. if seed == 0 else rng.uniform(30., 90.)
    stop = None
    fall = False
    yaw = 0.
    moving = scenario not in ('hold', 'idle')
    for tick in range(1600):
        rotation = d.site('imu').xmat.reshape(3, 3)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        if rotation[2, 2] < .5:
            fall = True
            break
        roll.append(np.degrees(np.arctan2(rotation[2, 1], rotation[2, 2])))
        pitch.append(np.degrees(np.arcsin(np.clip(-rotation[2, 0], -1, 1))))
        gyro.append(d.sensor('gyro').data.copy())
        d.xfrc_applied[m.jnt_bodyid[0], 1] = push if start <= tick < start+20 else 0.
        if scenario == 'brake' and tick == 600:
            stop = d.qpos[:2].copy()
        if tick % 4 == 0:
            grid = stairs.stair_scan(d.qpos[:2], yaw, edge, tread, heights)
            if scenario == 'noise':
                grid += rng.uniform(-.015, .015, grid.shape)
                grid.flat[rng.integers(99)] += rng.choice([-.25, .25])
            cmd = [.2 if moving and tick >= 200 and stop is None else 0., 0., 0.]
            kw = {'yaw':yaw} if mode == 'stable' else {}
            d.ctrl[:] = actor.target(gyro[-1], -rotation[2], d.qpos[7:], d.qvel[6:], grid, cmd, **kw)
            targets.append(d.ctrl.copy())
        mujoco.mj_step(m, d)
    x, y = d.qpos[:2] - origin
    def rms(values):
        return np.sqrt(np.mean(np.square(values)))
    return [mode, scenario, seed, fall, d.time, x, y, np.degrees(yaw), rms(roll),
            rms(pitch), max(np.abs(roll)), rms(np.diff(gyro, axis=0)),
            rms(np.diff(targets, n=2, axis=0)), push*.1, start/200 if push else None,
            np.linalg.norm(d.qpos[:2] - stop) if stop is not None else None]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('modes', nargs='+', choices=['original', 'stable', 'direct'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    cases = ((mode, sc, seed) for mode, sc, seed in
             product(args.modes, ['idle', 'walk', 'hold', 'brake', 'noise', 'left', 'right'], args.seeds)
             if sc in ('noise', 'left', 'right') or seed == args.seeds[0])
    with open(args.output, 'x') as stream, Pool(args.workers) as pool:
        writer = csv.writer(stream)
        writer.writerow('mode scenario seed fall time_s x_m y_m yaw_deg roll_rms_deg pitch_rms_deg roll_max_deg gyro_diff_rms target_diff2_rms impulse_Ns push_start_s stop_drift_m'.split())
        for row in pool.imap(run, cases):
            writer.writerow(row)
            stream.flush()
