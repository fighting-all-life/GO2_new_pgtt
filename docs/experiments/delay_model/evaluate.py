"""Estimate one tick ahead with a nominal Go2 and the measured local terrain."""
from multiprocessing import Pool
from pathlib import Path
import csv
import sys
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
import torch

sys.path.insert(0,'deploy')
from check_go2_stairs import load_path, trial
from observation_stress import ObservationStress
from sagittal_gain import sagittal_multiplier


from predictive_drive import create_replica, PredictiveDrive


class Predict(PredictiveDrive):
    def __init__(self):
        super().__init__(model, policy)


def run(job):
    i,pose=job
    x,y,yaw,tread,edge=pose
    drive=Predict()
    with torch.inference_mode():
        result,t,far=trial(policy,.13,start_x=x,start_y=y,start_yaw=yaw,tread=tread,
                           first_edge=edge,stress=drive,swing_gain=1.5,forecast=drive.correct)
    return i,result,t,far


if __name__=='__main__':
    model=create_replica()
    torch.set_num_threads(1)
    policy=load_path(Path('policies/policy_ascent_range_ft13'))
    poses=np.random.default_rng(610321).uniform([-.22,-.15,-.20,.30,.92],[.22,.15,.20,.41,1.22],size=(36,5))
    writer=csv.writer(sys.stdout)
    writer.writerow(['case','result','sim_s','max_x'])
    with Pool(4) as pool:
        for item in pool.imap(run,enumerate(poses)):
            writer.writerow(item)
            sys.stdout.flush()
