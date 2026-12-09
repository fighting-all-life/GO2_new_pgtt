import os
import csv
import json
from itertools import product
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np
import torch
import fit_controller as fit
from ascent_config import gait_parameters

def score(job):
    pose_number,profile=job
    layout=layouts[pose_number]
    selected = gait_parameters(config, heightmap_hz=10. if profile=='map' else 50.,
                               actuator_delay_s=.02 if profile=='motor' else 0.)
    result,value=fit.evaluate((selected,layout,profile), rise=rise, recovery=os.getenv("PGTT_RECOVERY") == "1")
    return pose_number,profile,result,value

if __name__=='__main__':
    rise=float(sys.argv[2]) if len(sys.argv)>2 else .13
    config=json.loads(Path(sys.argv[1]).read_text())
    torch.set_num_threads(1)
    fit.policies=[fit.load_path(Path('policies')/n) for n in config.get('policies', ('policy_ascent_range_ft13','policy_paired_s1_g1.5','policy_focus15'))]
    fit.search.delayed.model=fit.search.delayed.create_replica()
    def poses(seed,n):
        return np.random.default_rng(seed).uniform([-.22,-.15,-.20,.30,.92],[.22,.15,.20,.41,1.22],size=(n,5))
    layouts=np.vstack([[(0,0,0,.35,1),(-.15,.08,.08,.35,1),(.12,-.1,-.12,.35,1)],poses(78333,12),poses(610321,36)])
    # Reuse the exact disturbance keys from both published test sets.
    layouts=np.column_stack([layouts,np.r_[902+np.arange(3),902+np.arange(12),902+np.arange(36)]])
    if len(sys.argv) > 3:
        seed = int(sys.argv[3])
        layouts = np.column_stack([poses(seed, 51), np.random.default_rng(seed+1).integers(1,1000000,51)])
    writer=csv.writer(sys.stdout)
    writer.writerow(['layout','profile','result','score'])
    with Pool(8) as pool:
        for row in pool.imap(score,product(range(len(layouts)),('clean','map','imu','motor'))):
            writer.writerow(row)
            sys.stdout.flush()
