"""Run from the repository root. Print deterministic Go2 stair trials as CSV."""
from pathlib import Path
import csv
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from cpu_heightmap.heightmap import create_sensor_matrix
from gait_adapter import gait_offset, high_step_offset
from sagittal_gain import sagittal_multiplier
from terrain_profiles import add_course


from checkpoint_reader import load_path


def load(level):
    return load_path(Path(f'policies/policy_go2_pgtt_level{level}_run0'))


def trial(policy, height, trace=None, *, start_x=0., start_y=0., start_yaw=0., stress=None, frequency=2., swing_gain=1., gait_params=None, first_edge=1., tread=.35, terrain_profile="steps", high_step_params=None, forecast=None, training_timing=False, command_filter=None, interactive=False):
    folder = Path('go2/xmls')
    xml = ET.parse(folder / 'scene_mjx_feetonly.xml')
    start_z = add_course(xml.find("worldbody"), terrain_profile, height, first_edge, tread)
    assets = {p.name: p.read_bytes() for p in [*folder.glob('*.xml'), *(folder/'assets').glob('*.obj')]}
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding='unicode'), assets)
    data = mujoco.MjData(model)
    model.dof_damping[6:] = .5
    model.actuator_gainprm[:, 0] = 40
    model.actuator_biasprm[:, 1] = -40
    data.qpos[:] = model.keyframe('home').qpos
    data.qpos[2] += start_z
    data.qpos[:2] += [start_x, start_y]
    data.qpos[3:7] = [np.cos(start_yaw/2), 0., 0., np.sin(start_yaw/2)]
    pose = data.qpos[7:].copy()
    mujoco.mj_step(model, data)
    model.opt.timestep = .005
    action = np.zeros(12)
    lagged_action = action.copy()
    phase = np.array([0, np.pi, np.pi, 0], dtype=np.float32)
    peak = 0
    from itertools import count
    for step in (count() if interactive else range(2400)):
        r = data.site('imu').xmat.reshape(3, 3)
        if r[2, 2] < .5:
            return 'tilted>60deg', data.time, peak
        if not interactive and data.qpos[0] >= first_edge + 5*tread + .70:
            return 'passed', data.time, peak
        if step % 4 == 0:
            if not training_timing or step >= 8:
                phase = np.fmod(phase + 2*np.pi*frequency*.02, 2*np.pi)
            yaw = np.arctan2(r[1, 0], r[0, 0])
            z = create_sensor_matrix(model, data, data.qpos[:3], yaw, dist_x=.1,
                                     dist_y=.1, num_heightscans=11, num_widthscans=9)[..., 2].ravel()
            gyro, gravity = data.sensor('gyro').data, -r[2]
            if stress is not None:
                z, gyro, gravity = stress.observe(z, gyro, gravity)
            command = (.6, 0, 0) if command_filter is None else command_filter(
                data, yaw, gyro, gravity, z)
            obs = np.r_[gyro, gravity, data.qpos[7:]-pose,
                        data.qvel[6:], np.cos(phase), np.sin(phase), z-z.min(),
                        frequency, lagged_action if training_timing else action, command]
            lagged_action = action
            action = policy(torch.tensor(obs, dtype=torch.float32)).numpy()
            gain = sagittal_multiplier(z.reshape(11, 9), swing_gain)
            target = pose + .5*action*gain
            if gait_params is not None:
                target += gait_offset(z, phase, gait_params)
            if high_step_params is not None:
                target += high_step_offset(z, phase, high_step_params)
            if forecast is not None:
                target = forecast(data, phase, z, action, pose)
            data.ctrl[:] = target if stress is None else stress.actuate(target, pose)
        if trace is not None:
            trace(model, data, phase, z)
        mujoco.mj_step(model, data)
        peak = max(peak, data.qpos[0])
    return 'timeout', data.time, peak


if __name__ == '__main__':
    torch.set_num_threads(1)
    writer = csv.writer(sys.stdout)
    writer.writerow(['checkpoint_level', 'rise_cm', 'result', 'sim_s', 'max_x_m'])
    with torch.inference_mode():
        for level in ('03', '13', '20'):
            policy = load(level)
            for cm in (0, 7, 13, 20):
                result, t, x = trial(policy, cm/100)
                writer.writerow([level, cm, result, round(t, 3), round(x, 3)])
                sys.stdout.flush()
