import numpy as np


def sagittal_multiplier(heightmap, maximum):
    if maximum == 1.:
        return 1.
    riser = np.max(heightmap[:-1] - heightmap[1:])
    scale = 1 + (maximum - 1) * np.clip((riser - .06) / .07, 0., 1.)
    return np.tile([1., scale, scale], 4)
