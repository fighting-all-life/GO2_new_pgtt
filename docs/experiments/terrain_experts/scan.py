import csv
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'deploy')
from check_go2_stairs import load_path,trial

def run(job):
    blend, scale, gain, i=job
    def policy(x):
        obs=x.clone()
        obs[38:137]*=scale
        return (1-blend)*strong(obs)+blend*rough(obs)
    x,y,yaw=[(0.,0.,0.),(-.15,.08,.08),(.12,-.1,-.12)][i]
    with torch.inference_mode():
        status,t,far=trial(policy,.20,start_x=x,start_y=y,start_yaw=yaw,swing_gain=gain)
    return blend,scale,gain,i,status,t,far

if __name__=='__main__':
    torch.set_num_threads(1)
    strong=load_path(Path('policies/policy_ascent_range_ft13'))
    rough=load_path(Path('policies/policy_go2_pgtt_level03_run0'))
    writer=csv.writer(sys.stdout)
    writer.writerow('blend map_scale gain case status time peak'.split())
    with Pool(6) as pool:
        for row in pool.imap(run, product([0.,.3,.6,1.],[.5,.8,1.,1.25],[1.,1.5,2.],[0,1,2])):
            writer.writerow(row)
            sys.stdout.flush()
