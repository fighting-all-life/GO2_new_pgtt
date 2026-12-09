"""Choose gait settings on random six-step flights and evaluate on stored layouts."""
import argparse
import csv
from functools import partial
from itertools import product
from multiprocessing import Pool
from pathlib import Path
import sys
import numpy as np
import torch
sys.path[:0]=['deploy','../docs/experiments/delay_model']
import evaluate as delayed
from check_go2_stairs import load_path, trial
from observation_stress import ObservationStress


def roll(job):
    freq,gain,i,profile = job
    x,y,yaw,tread,edge = poses[i]
    drive = None
    forecast = None
    if profile == 'motor':
        drive=delayed.Predict()
        drive.frequency=freq
        drive.gain=gain
        forecast=drive.correct
    elif profile != 'clean':
        drive=ObservationStress(profile,902+i)
    with torch.inference_mode():
        result,t,far=trial(policy,.13,start_x=x,start_y=y,start_yaw=yaw,tread=tread,
                           first_edge=edge,stress=drive,frequency=freq,swing_gain=gain,forecast=forecast)
    return freq,gain,i,profile,result,round(t,3),round(far,3)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=2959)
    parser.add_argument('--count',type=int, default=5)
    parser.add_argument('--freq',nargs='+',type=float,default=[1.6,1.8,2.,2.2,2.4,2.6])
    parser.add_argument('--gain',nargs='+',type=float,default=[1.35,1.5,1.65,1.8])
    parser.add_argument('--weights',default='policies/policy_ascent_range_ft13')
    parser.add_argument('--fixed',action='store_true')
    args=parser.parse_args()
    poses=np.random.default_rng(args.seed).uniform([-.22,-.15,-.20,.30,.92],[.22,.15,.20,.41,1.22],size=(args.count,5))
    if args.fixed:
        poses=np.array([[0.,0.,0.,.35,1.],[-.15,.08,.08,.35,1.],[.12,-.10,-.12,.35,1.]])
    torch.set_num_threads(1)
    policy=load_path(Path(args.weights))
    delayed.policy=policy
    delayed.model=delayed.create_replica()
    writer=csv.writer(sys.stdout)
    writer.writerow('freq gain case profile result sim_s peak_x'.split())
    with Pool(8) as pool:
        for row in pool.imap(roll, product(args.freq,args.gain,range(len(poses)),('clean','map','imu','motor'))):
            writer.writerow(row)
            sys.stdout.flush()
