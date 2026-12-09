from pathlib import Path
import sys
from multiprocessing import Pool
import csv
import numpy as np
import torch
from torch import nn
sys.path.insert(0,'deploy')
from check_go2_stairs import load_path,trial
from observation_stress import ObservationStress

def run(i):
    x,y,yaw,tread,edge=poses[i]
    class Delay(ObservationStress):
        def actuate(self,target,initial):
            return super().actuate(target+.5*self.correction,initial)
    delay=Delay('motor',902+i)
    def predict(obs):
        delay.correction=net((obs-model['mean'])/model['std']).clamp(-.75,.75).numpy()
        return policy(obs)
    with torch.inference_mode():
        result,t,far=trial(predict,.13,start_x=x,start_y=y,start_yaw=yaw,tread=tread,first_edge=edge,stress=delay,swing_gain=1.5)
    return i,result,t,far

if __name__=='__main__':
    torch.set_num_threads(1)
    policy=load_path(Path('policies/policy_ascent_range_ft13'))
    model=torch.load(Path(__file__).with_name('predictor.pt'),weights_only=True)
    net=nn.Sequential(nn.Linear(153,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,12))
    net.load_state_dict(model['net'])
    poses=np.random.default_rng(78333).uniform([-.22,-.15,-.20,.30,.92],[.22,.15,.20,.41,1.22],size=(12,5))
    writer=csv.writer(sys.stdout)
    writer.writerow(['case','result','sim_s','max_x'])
    with Pool(4) as pool:
        writer.writerows(pool.map(run,range(12)))
