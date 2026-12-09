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


class Controller:
    def __init__(self, map_hz):
        if not np.isfinite(map_hz) or map_hz <= 0:
            raise ValueError('map-hz must be positive and finite')
        torch.set_num_threads(1)
        @lru_cache(None)
        def network(name):
            return load_path(CONFIG.parent / name)
        self.actor, params = build_riser_policy(json.loads(CONFIG.read_text()), network, map_hz, 0.)
        self.frequency, self.gain = params[:2]
        self.phase = np.array([0, np.pi, np.pi, 0], dtype=np.float32)
        self.action = np.zeros(12)

    @torch.inference_mode()
    def target(self, gyro, gravity, q, dq, heights, command):
        self.phase = np.fmod(self.phase + 2*np.pi*self.frequency*.02, 2*np.pi)
        z = np.asarray(heights).reshape(11, 9)
        obs = np.r_[gyro, gravity, q-HOME_POSE, dq, np.cos(self.phase), np.sin(self.phase),
                    (z-z.min()).ravel(), self.frequency, self.action, command]
        if obs.shape != (153,) or not np.isfinite(obs).all():
            raise ValueError('Invalid Go2 policy observation')
        self.action = self.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        target = HOME_POSE + .5*self.action*sagittal_multiplier(z, self.gain)
        if target.shape != (12,) or not np.isfinite(target).all():
            raise ValueError('Invalid Go2 joint targets')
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
