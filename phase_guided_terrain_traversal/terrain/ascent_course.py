"""Build a reproducible mixture of straight flights and original WFC scenes."""
from pathlib import Path
import numpy as np


def build(template, seed=231, rise_range=(.055, .205)):
    rng = np.random.default_rng(seed)
    scenes = template.copy()
    for i, boxes in enumerate(scenes):
        if i % 5 == 0:
            continue
        boxes[:] = [0, 0, -2, 1, 0, 0, 0, .01, .01, .01]
        boxes[:, 1] = 10 + np.arange(len(boxes)) * .1
        rise = rng.uniform(*rise_range)
        tread = rng.uniform(.28, .46)
        edge = rng.uniform(.90, 1.35)
        count = rng.integers(5, 11)
        for k in range(count):
            length = tread if k < count - 1 else 8.
            half_z = (k+1) * rise / 2
            boxes[k] = [edge+length/2, 0, half_z, 1, 0, 0, 0, length/2, 2., half_z]
            edge += length
    return scenes


if __name__ == '__main__':
    folder = Path('terrains')
    np.save(folder/'ascent_mix.npy', build(np.load(folder/'level13.npy')))
