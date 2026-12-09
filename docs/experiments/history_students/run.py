"""Paired, supervised student retraining and closed-loop native MuJoCo evaluation."""
from pathlib import Path
import csv
import json
from multiprocessing import Pool
import sys
import numpy as np
import torch
sys.path.insert(0,'deploy')
from ascent_actor import build_actor
from ascent_config import gait_parameters
from check_go2_stairs import load_path, trial
from predictive_drive import PredictiveDrive, create_replica
from sagittal_gain import sagittal_multiplier
from observation_stress import ObservationStress
from history_student import HistoryStudent, History

root = Path(__file__).resolve().parent
profiles = ('clean','map','imu','motor')
seeds = (531,532,533)


def rollout(job):
    rise,layout,profile,seed,student = job
    x,y,yaw,tread,edge = layout
    frequency,gain = params[profile][:2]
    frames = History()
    features, labels = [], []
    stress = None if profile=='clean' else ObservationStress(profile,seed)
    forecast = None
    mentor = teachers[profile]
    if student is None:
        if profile=='motor':
            stress = PredictiveDrive(replica,mentor)
            stress.frequency,stress.gain = frequency,gain
            def forecast(data,phase,scan,action,pose):
                target = stress.correct(data,phase,scan,action,pose)
                labels.append((target-pose)/(.5*sagittal_multiplier(scan.reshape(11,9),gain)))
                return target
        def actor(obs):
            features.append(frames.pack(obs).numpy())
            action = mentor(obs)
            if profile!='motor':
                labels.append(action.numpy())
            return action
    else:
        def actor(obs):
            return students[student](frames.pack(obs))[0].clamp(-2.,2.)
    with torch.inference_mode():
        result = trial(actor,rise,start_x=x,start_y=y,start_yaw=yaw,tread=tread,first_edge=edge,
                       frequency=frequency,swing_gain=gain,stress=stress,forecast=forecast)
    return result,np.asarray(features,dtype=np.float32),np.asarray(labels,dtype=np.float32)


def evaluate(job):
    index,profile,rise,student,layout,seed = job
    result,_,_ = rollout((rise,layout,profile,seed,student))
    return [index,profile,rise,student,*result]


if __name__=='__main__':
    torch.set_num_threads(1)
    config=json.loads(Path('policies/go2_stair_ascent.json').read_text())
    nets=[load_path(Path('policies')/name) for name in config['policies']]
    params={p:gait_parameters(config,10. if p=='map' else 50.,.02 if p=='motor' else 0.) for p in profiles}
    teachers={p:build_actor(params[p],nets) for p in profiles}
    replica=create_replica()
    rng=np.random.default_rng(913103)
    bounds=([-.22,-.15,-.2,.30,.92],[.22,.15,.2,.41,1.22])
    jobs=[(rng.choice([0.,.07,.10,.13,.13,.15,.17,.20]),rng.uniform(*bounds),profiles[i%4],6700+i,None)
          for i in range(160)]
    with Pool(12) as pool:
        data=pool.map(rollout,jobs)
    def arrays(records):
        return [torch.from_numpy(np.concatenate([row[i] for row in records])) for i in (1,2)]
    x,y=arrays(data[:-24])
    vx,vy=arrays(data[-24:])
    print('training and validation control frames',len(x),len(vx),flush=True)
    students={}
    for seed in seeds:
        for experts in (1,3):
            torch.manual_seed(seed)
            model=HistoryStudent(experts)
            model.mean.copy_(x.mean(0))
            model.scale.copy_(x.std(0).clamp_min(.025))
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
            best=float('inf')
            name=f's{seed}_e{experts}'
            path=root/f'{name}.pt'
            order=torch.Generator().manual_seed(seed)
            for epoch in range(32):
                for batch in torch.randperm(len(x),generator=order).split(512):
                    action,balance=model(x[batch])
                    loss=(action-y[batch]).square().mean()+.002*balance
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                with torch.no_grad():
                    error=(model(vx)[0]-vy).square().mean().item()
                if error<best:
                    best=error
                    torch.save(model.state_dict(),path)
            model.load_state_dict(torch.load(path,weights_only=True))
            students[name]=model.eval()
            print(name,'parameters',sum(p.numel() for p in model.parameters()),'validation MSE',best,flush=True)
    layouts=[(0,0,0,.35,1),(-.15,.08,.08,.35,1),(.12,-.10,-.12,.35,1)]
    tests=[(i,p,h,s,layout,902+i) for s in [None,*students] for h in (.13,.20)
           for i,layout in enumerate(layouts) for p in profiles]
    with Pool(12) as pool,(root/'results.csv').open('w') as stream:
        w=csv.writer(stream)
        w.writerow(['layout','profile','rise','student','result','time','max_x'])
        for row in pool.imap(evaluate,tests):
            w.writerow(row)
            stream.flush()
