"""Fit successive one-tick anticipatory controls on closed-loop delayed rollouts."""
from pathlib import Path
from multiprocessing import Pool
import sys
import argparse
import csv
import numpy as np
import torch
from torch import nn
sys.path.insert(0,'deploy')
from check_go2_stairs import load_path, trial
from observation_stress import ObservationStress
from sagittal_gain import sagittal_multiplier

ROOT = Path(__file__).resolve().parent
net = None


class DelayedDrive(ObservationStress):
    def __init__(self):
        super().__init__('motor', 1)
        self.inputs = []
        self.targets = []
        self.previous_obs = np.zeros(30, np.float32)
        self.queued = np.zeros(12, np.float32)

    def policy(self, observation):
        nominal = teacher(observation)
        obs = observation.numpy()
        target = nominal.numpy()*sagittal_multiplier(obs[38:137].reshape(11,9),1.5)
        state = np.r_[obs, self.previous_obs, self.queued-target].astype(np.float32)
        self.inputs.append(state)
        self.targets.append(target)
        self.previous_obs = obs[:30]
        self.correction = np.zeros(12) if net is None else net((torch.from_numpy(state)-mu)/sd).numpy().clip(-1.,1.)
        return nominal

    def actuate(self, target, initial):
        self.queued = (target-initial)*2 + self.correction
        return super().actuate(target+.5*self.correction,initial)


def sample(job):
    seed, case = job
    rng = np.random.default_rng(seed)
    ctrl = DelayedDrive()
    if case is None:
        h = rng.choice([.04,.07,.10,.12,.13,.135,.15,.17])
        x,y,yaw,tread,edge = rng.uniform([-.25,-.18,-.22,.28,.88],[.25,.18,.22,.45,1.34])
    else:
        h = .13
        x,y,yaw,tread,edge = case
    with torch.inference_mode():
        result,t,far = trial(ctrl.policy,h,start_x=x,start_y=y,start_yaw=yaw,first_edge=edge,tread=tread,stress=ctrl,swing_gain=1.5)
    return np.asarray(ctrl.inputs[:-1]), np.diff(ctrl.targets,axis=0).astype(np.float32), (result,t,far)


def network():
    return nn.Sequential(nn.Linear(195,192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,12))


if __name__=='__main__':
    torch.manual_seed(282)
    torch.set_num_threads(1)
    teacher=load_path(Path('policies/policy_ascent_range_ft13'))
    poses=np.random.default_rng(78333).uniform([-.22,-.15,-.20,.30,.92],[.22,.15,.20,.41,1.22],size=(12,5))
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--rounds',type=int,default=5)
    parser.add_argument('--episodes',type=int,default=100)
    args=parser.parse_args()
    if args.resume is not None:
        state=torch.load(args.resume,weights_only=True)
        net=network()
        net.load_state_dict(state['net'])
        mu,sd=state['mu'],state['sd']
    args.out.mkdir(parents=True,exist_ok=True)
    history=[]
    for iteration in range(args.rounds):
        with Pool(6) as pool:
            trials=pool.map(sample,[(71000+int(args.resume is not None)*50000+iteration*1000+j,None) for j in range(args.episodes)])
        history.extend(trials[:-12])
        def batch(records):
            return [torch.from_numpy(np.concatenate([r[k] for r in records])) for k in (0,1)]
        x,y=batch(history[-700:])
        v,vy=batch(trials[-12:])
        if args.resume is None:
            mu=x.mean(0)
            sd=x.std(0).clamp(min=.02)
        x=(x-mu)/sd
        v=(v-mu)/sd
        if args.resume is None:
            net=network()
        opt=torch.optim.AdamW(net.parameters(),lr=.001 if args.resume is None else .0003)
        lowest=float('inf')
        path=args.out/f'iteration_{iteration}.pt'
        for epoch in range(45):
            for split in torch.randperm(len(x)).split(1024):
                loss=(net(x[split])-y[split]).square().mean()
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                error=(net(v)-vy).square().mean().item()
                if error<lowest:
                    lowest=error
                    torch.save(dict(net=net.state_dict(),mu=mu,sd=sd),path)
        net.load_state_dict(torch.load(path,weights_only=True)['net'])
        net.eval()
        with Pool(4) as pool:
            results=pool.map(sample,list(enumerate(poses)))
        with (args.out/f'iteration_{iteration}.csv').open('w') as stream:
            writer=csv.writer(stream)
            writer.writerow(['case','result','sim_s','max_x'])
            writer.writerows((idx,*r[2]) for idx,r in enumerate(results))
        print(iteration,'heldout_MSE',lowest,'passed',sum(r[2][0]=='passed' for r in results),flush=True)
