"""Predict the next teacher action from one observation for a known 20 ms actuator delay."""
from multiprocessing import Pool
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

sys.path.insert(0,'deploy')
from check_go2_stairs import load_path, trial
from sagittal_gain import sagittal_multiplier

directory=Path(__file__).resolve().parent
def sample(i):
    rng=np.random.default_rng(61000+i)
    inputs=[]; targets=[]
    def teacher(x):
        act=policy(x)
        z=x.numpy()[38:137].reshape(11,9)
        targets.append(act.numpy()*sagittal_multiplier(z,1.5))
        inputs.append(x.numpy())
        return act
    h=float(rng.choice([0.,.07,.10,.13,.15,.18,.20]))
    with torch.inference_mode():
        trial(teacher,h,start_x=rng.uniform(-.25,.25),start_y=rng.uniform(-.15,.15),
              start_yaw=rng.uniform(-.22,.22),first_edge=rng.uniform(.9,1.3),
              tread=rng.uniform(.30,.42),swing_gain=1.5)
    targets=np.array(targets)
    return np.asarray(inputs[:-1]),np.diff(targets,axis=0).astype(np.float32)

if __name__=='__main__':
    torch.manual_seed(712)
    torch.set_num_threads(1)
    policy=load_path(Path('policies/policy_ascent_range_ft13'))
    with Pool(6) as pool:
        samples=pool.map(sample,range(120))
    def batch(trials):
        return [torch.from_numpy(np.concatenate(arr)) for arr in zip(*trials)]
    x,y=batch(samples[:100])
    xt,yt=batch(samples[100:])
    mu=x.mean(0)
    std=x.std(0).clamp(min=.02)
    x=(x-mu)/std
    xt=(xt-mu)/std
    model=nn.Sequential(nn.Linear(153,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,12))
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    best=float('inf')
    for epoch in range(60):
        for k in torch.randperm(len(x)).split(512):
            loss=(model(x[k])-y[k]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            val=(model(xt)-yt).square().mean().item()
            if val<best:
                best=val
                torch.save(dict(net=model.state_dict(),mean=mu,std=std),directory/'predictor.pt')
    print('train_rows',len(x),'validation_rows',len(xt),'uncorrected_mse',yt.square().mean().item(),'validation_mse',best)
