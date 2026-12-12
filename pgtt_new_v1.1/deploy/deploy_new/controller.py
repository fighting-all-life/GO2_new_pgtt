"""CPU inference shared by the offline check and the Go2 DDS entry point."""
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import torch

DEPLOY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY))
from checkpoint_reader import load_path
from riser_policy import build_riser_policy
from sagittal_gain import sagittal_multiplier

CONFIG = DEPLOY.parent / 'policies/new_policies/go2_stair_ascent_high.json'
HOME_POSE = np.tile([0., .9, -1.8], 4)


def clean_grid(z):
    # Cross median preserves a straight step while rejecting isolated highs and lows.
    p = np.pad(z, 1, mode='reflect')
    clean = np.median([z, p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]], axis=0)
    if np.ptp(clean) < .035:
        return np.zeros_like(z)
    return clean


def edge_heading(z):
    # First ascending edge ahead, in the body frame (+x forward, +y left).
    rises = (z[:5] - z[1:6])[::-1] > .045
    cols = np.flatnonzero(rises.any(axis=0))
    if cols.size < 6:
        return None
    x = .1 * rises[:, cols].argmax(axis=0)
    y = .1 * (4 - cols)
    y -= y.mean()
    slope = y @ x / (y @ y)
    if np.max(np.abs(x - x.mean() - slope*y)) > .075 or abs(slope) > .7:
        return None
    return -np.arctan(slope)


class Controller:
    flat_hz = 2.2
    stop_steps = 4

    def __init__(self, map_hz, *, stabilized=False, fine_tune=False,
                 speed_assist=False, heading_assist=False):
        self.fine_tune = fine_tune
        self.speed_assist = speed_assist
        self.heading_assist = heading_assist
        if fine_tune and not stabilized:
            raise ValueError('Fine tuning requires the stabilized controller')
        if not np.isfinite(map_hz) or map_hz <= 0:
            raise ValueError('map-hz must be positive and finite')
        torch.set_num_threads(1)
        @lru_cache(None)
        def network(name):
            return load_path(CONFIG.parent / name)
        self.actor, params = build_riser_policy(json.loads(CONFIG.read_text()), network, map_hz, 0.,
                                                forward_only=stabilized,
                                                speed_assist=not stabilized or speed_assist)
        self.frequency, self.gain = params[:2]
        self.stabilized = stabilized
        self.reset()

    def reset(self):
        self.phase = np.array([0, np.pi, np.pi, 0], dtype=np.float32)
        self.action = np.zeros(12)
        self.heading = None
        self.blend = 0.
        self.previous = HOME_POSE.copy()

    @torch.inference_mode()
    def target(self, gyro, gravity, q, dq, heights, command, *, yaw=None):
        z = np.asarray(heights).reshape(11, 9)
        frequency = self.frequency
        if self.stabilized:
            command = np.asarray(command, dtype=float).copy()
            if command.shape != (3,) or not np.isfinite(np.r_[gyro, gravity, q, dq, z.ravel(), command]).all():
                raise ValueError('Invalid Go2 sensor or command')
            if yaw is not None and not np.isfinite(yaw):
                raise ValueError('Invalid yaw')
            command[np.abs(command) < .025] = 0.
            if not command.any():
                self.heading = None
                self.blend = max(0., self.blend - 1./self.stop_steps)
                if self.blend == 0.:
                    self.reset()
                return HOME_POSE + self.blend * (self.previous - HOME_POSE)
            z = clean_grid(z)
            side = self.fine_tune and command[1] != 0 and not command[0] and not command[2]
            downhill = (self.fine_tune and command[0] > 0 and not command[1:].any()
                        and np.median(z[:3])-np.median(z[-3:]) < -.04)
            if self.heading_assist and yaw is not None and (side or (command[0] > 0 and not command[1:].any())):
                if self.heading is None:
                    self.heading = yaw
                error = None if side else edge_heading(-z if downhill else z)
                if error is not None:
                    correction = yaw + error - self.heading
                    self.heading += np.clip(np.arctan2(np.sin(correction), np.cos(correction)), -.012, .012)
                delta = self.heading - yaw
                command[2] = np.clip(1.5*np.arctan2(np.sin(delta), np.cos(delta)), -.25, .25)
                if downhill:
                    command[1] = .16 * command[2]
            else:
                self.heading = None
            if side and self.heading_assist:
                # Compensate forward creep during pure strafing, ramp with stick input.
                strength = min(1., abs(command[1])/.2)
                command[0] = -.06 * strength
                if not z.any():
                    frequency = self.flat_hz
            elif downhill and self.speed_assist:
                command[0] = min(command[0], .18)
            elif not z.any():
                frequency = self.flat_hz
            elif self.speed_assist and command[0] > 0 and np.ptp(z[:5]) < .04 and np.median(z[:5]) - z.min() > .04:
                # Final landing in front; the rear edge still triggers the actor's speed boost.
                command[0] -= min(.08, .4 * command[0])
        self.phase = np.fmod(self.phase + 2*np.pi*frequency*.02, 2*np.pi)
        obs = np.r_[gyro, gravity, q-HOME_POSE, dq, np.cos(self.phase), np.sin(self.phase),
                    (z-z.min()).ravel(), frequency, self.action, command]
        if obs.shape != (153,) or not np.isfinite(obs).all():
            raise ValueError('Invalid Go2 policy observation')
        self.action = self.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        target = HOME_POSE + .5*self.action*sagittal_multiplier(z, self.gain)
        if target.shape != (12,) or not np.isfinite(target).all():
            raise ValueError('Invalid Go2 joint targets')
        if self.stabilized:
            if downhill:
                target += np.clip(.10*gravity[0], -.05, .05) * np.array([0.,-.5,1.]*2+[0.,.5,-1.]*2)
            if not z.any():
                # FR/FL/RR/RL: extend the low side, with bounded rate damping.
                correction = np.clip(-.6*gravity[1] + .03*gyro[0], -.08, .08)
                target += correction * np.array([0., -.5, 1., 0., .5, -1.] * 2)
            self.blend = min(1., self.blend + .125)
            self.previous = target
            target = HOME_POSE + self.blend * (target - HOME_POSE)
        return target


def decode_heightmap(msg):
    if (msg.height, msg.width) not in ((11, 9), (1, 99)):
        raise ValueError('Expected 11 rows x 9 columns or 99 row-major samples')
    z = next((f for f in msg.fields if f.name == 'z'), None)
    if z is None or z.count != 1 or z.datatype not in (7, 8):
        raise ValueError('Expected scalar floating-point z coordinates')
    dtype = np.dtype(('>' if msg.is_bigendian else '<') + ('f4' if z.datatype == 7 else 'f8'))
    if z.offset < 0 or z.offset+dtype.itemsize > msg.point_step or msg.row_step < msg.point_step*msg.width:
        raise ValueError('Invalid PointCloud2 strides')
    grid = np.ndarray((msg.height,msg.width), dtype, buffer=bytes(msg.data), offset=z.offset,
                      strides=(msg.row_step,msg.point_step)).astype(float).reshape(11,9)
    if not np.isfinite(grid).all():
        raise ValueError('Nonfinite elevation')
    return grid
