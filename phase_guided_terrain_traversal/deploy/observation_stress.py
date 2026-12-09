"""Reproducible simulation stress profiles. Values are assumptions, not Go2 calibration."""
import numpy as np


class ObservationStress:
    def __init__(self, profile, seed):
        self.profile = profile
        self.rng = np.random.default_rng(seed)
        self.cached = None
        self.previous_target = None
        self.bias = self.rng.uniform(-.04, .04, 3)
        self.tick = 0

    def observe(self, scan, gyro, gravity):
        if self.profile == 'map':
            if self.cached is None:
                self.cached = scan.copy()
            elif self.tick % 5 == 0:
                # At 10 Hz replace a 3x3 missing patch with its last available cells.
                observed = scan.copy().reshape(11, 9)
                row = self.rng.integers(9)
                col = self.rng.integers(7)
                observed[row:row+3, col:col+3] = self.cached.reshape(11, 9)[row:row+3, col:col+3]
                self.cached = observed.ravel()
            scan = self.cached
        if self.profile == 'imu':
            self.bias = np.clip(self.bias + .01*np.sqrt(.02)*self.rng.normal(size=3), -.10, .10)
            gyro = gyro + self.bias
            # Fixed 2 degree roll mounting error in the estimated gravity direction.
            a = np.deg2rad(2.)
            x, y, z = gravity
            gravity = np.array([x, y*np.cos(a)-z*np.sin(a), y*np.sin(a)+z*np.cos(a)])
        self.tick += 1
        return scan, gyro, gravity

    def actuate(self, target, initial):
        if self.profile != 'motor':
            return target
        applied = initial if self.previous_target is None else self.previous_target
        self.previous_target = target.copy()
        return applied
