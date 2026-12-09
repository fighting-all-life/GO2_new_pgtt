"""Paired full-suite evaluation of the new PPO blend using the published fixtures."""
import csv
from itertools import product
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,'deploy')
from riser_policy import build_riser_policy
from check_go2_stairs import load_path, trial
from predictive_drive import create_replica, PredictiveDrive
from observation_stress import ObservationStress

def run(job):
    i,p,h=job
    x,y,yaw,tread,edge,seed=layouts[i]
    actor,params=actors[p]
    stress=None if p=='clean' else ObservationStress(p,int(seed))
    forecast=None
    if p=='motor':
        stress=PredictiveDrive(model,actor)
        stress.frequency, stress.gain=params[:2]
        forecast=stress.correct
    with torch.inference_mode():
        result=trial(actor,h,start_x=x,start_y=y,start_yaw=yaw,tread=tread,first_edge=edge,
                     stress=stress,forecast=forecast,frequency=params[0],swing_gain=params[1])
    return i,p,h,*result

if __name__=='__main__':
    torch.set_num_threads(1)
    cfg=json.loads(Path('policies/go2_stair_ascent_high.json').read_text())
    kinds=('clean','map','imu','motor')
    actors={p:build_riser_policy(cfg,lambda n:load_path(Path('policies')/n),
                                 10. if p=='map' else 50.,.02 if p=='motor' else 0.) for p in kinds}
    model=create_replica()
    def poses(seed,n):
        return np.random.default_rng(seed).uniform([-.22,-.15,-.20,.30,.92],[.22,.15,.20,.41,1.22],size=(n,5))
    layouts=np.vstack([[(0,0,0,.35,1),(-.15,.08,.08,.35,1),(.12,-.1,-.12,.35,1)],poses(78333,12),poses(610321,36)])
    layouts=np.column_stack([layouts,902+np.r_[np.arange(3),np.arange(12),np.arange(36)]])
    if len(sys.argv)>1:
        seed=int(sys.argv[1])
        layouts=np.column_stack([poses(seed,51),np.random.default_rng(seed+1).integers(1,1000000,51)])
    with Pool(12) as pool:
        w=csv.writer(sys.stdout);w.writerow(['layout','profile','rise','result','time','max_x'])
        for row in pool.imap(run,product(range(51),kinds,(.13,.20))):
            w.writerow(row)
            sys.stdout.flush()
