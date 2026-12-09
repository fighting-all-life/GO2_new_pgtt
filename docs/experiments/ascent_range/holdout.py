import csv
from itertools import product
from pathlib import Path
from multiprocessing import Pool
import sys
import numpy as np
import torch

sys.path.insert(0,'deploy')
from check_go2_stairs import load_path, trial
from observation_stress import ObservationStress


def run(case):
    i, profile = case
    x, y, yaw, tread, edge = poses[i]
    stress = None if profile == 'clean' else ObservationStress(profile, 902+i)
    with torch.inference_mode():
        result,t,peak = trial(policy,float(sys.argv[2]) if len(sys.argv)>2 else .13,start_x=x,start_y=y,start_yaw=yaw,
                             stress=stress,first_edge=edge,tread=tread,swing_gain=1.5)
    return i,profile,x,y,yaw,tread,edge,result,t,peak


if __name__ == '__main__':
    torch.set_num_threads(1)
    rng=np.random.default_rng(78333)
    poses=rng.uniform([-.22,-.15,-.20,.30,.92],[.22,.15,.20,.41,1.22],size=(12,5))
    policy=load_path(Path(sys.argv[1]))
    writer=csv.writer(sys.stdout)
    writer.writerow('case profile start_x start_y yaw tread edge result time max_x'.split())
    with Pool(4) as pool:
        for row in pool.imap(run,product(range(len(poses)),['clean','imu','map','motor'])):
            writer.writerow(row)
