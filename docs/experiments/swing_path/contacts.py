"""Run from the repository root using the MuJoCo evaluation environment."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, 'deploy')
from check_go2_stairs import trial, load_path

torch.set_num_threads(1)
print('policy,rise_cm,result,FR_step2_frames,FL_step2_frames')
with torch.inference_mode():
    for name in ('quadrant_ft13', 'swing_path_ft13'):
        policy = load_path(Path(f'policies/policy_{name}'))
        for cm in (7, 13):
            counts = [0, 0]
            def record(model, data, phase, z):
                hit = set()
                for contact in data.contact:
                    if abs(contact.frame[2]) >= .3:
                        continue
                    pair = {model.geom(i).name for i in contact.geom}
                    if 'step_2' in pair:
                        hit.update(pair)
                for i, leg in enumerate(('FR', 'FL')):
                    counts[i] += leg in hit
            result, _, _ = trial(policy, cm/100, record)
            print(name, cm, result, *counts, sep=',')
