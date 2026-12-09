"""Trace level13/run0 with the same physics and inference as check_go2_stairs.py."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from check_go2_stairs import load, trial


def collect(model, data, phase, scan):
    row = dict(t=data.time, x=data.qpos[0], vx=data.qvel[0],
               tilt_deg=np.degrees(np.arccos(np.clip(data.site('imu').xmat[8], -1, 1))))
    for leg in ('FR', 'FL', 'RR', 'RL'):
        for axis, value in zip('xyz', data.site(leg + '_foot').xpos):
            row[f'{leg}_{axis}'] = value
        contacts = []
        for contact in data.contact:
            a, b = (model.geom(g).name for g in contact.geom)
            if leg in (a, b):
                terrain = b if a == leg else a
                contacts.append(f'{terrain}@{abs(contact.frame[2]):.3f}')
        row[leg + '_contacts'] = '|'.join(contacts)
    row.update({f'phase_{i}': v for i, v in enumerate(phase)})
    row.update({f'z_{i}': v for i, v in enumerate(scan)})
    return row


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for cm in (7, 13):
        rows = []
        with torch.inference_mode():
            result = trial(load('13'), cm/100,
                           lambda *state: rows.append(collect(*state)))
        with (out / f'trace_{cm}cm.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(cm, result)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
