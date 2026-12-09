from pathlib import Path
from multiprocessing import Pool
import json
import numpy as np
import torch
import fit_controller as fit

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    torch.set_num_threads(1)
    fit.policies=[fit.load_path(Path('policies')/n) for n in ('policy_ascent_range_ft13','policy_paired_s1_g1.5','policy_focus15')]
    fit.search.delayed.model=fit.search.delayed.create_replica()
    base=json.loads((root/'balance_23.json').read_text())['params']+[0.]*7
    rng=np.random.default_rng(921332)
    mean=np.array([.2,.28,.15,0.])
    std=np.array([.20,.30,.55,.10])
    with Pool(8) as pool:
        for i in range(15):
            candidates=np.clip(mean+std*rng.normal(size=(22,4)),[-.35,-.35,-1.,-.35],[.8,.95,2.,.35])
            candidates[0]=mean
            layouts=rng.uniform([-.22,-.15,-.2,.30,.92,0],[.22,.15,.2,.41,1.22,99000],size=(6,6))
            kinds=('clean','map','imu','motor','map','motor')
            jobs=[(np.r_[base,p],layout,kind) for p in candidates for layout,kind in zip(layouts,kinds)]
            results=pool.map(fit.evaluate,jobs)
            scores=np.array([s for r,s in results]).reshape(len(candidates),len(kinds))
            best=np.argsort(.3*scores.mean(1)+.7*scores.min(1))[::-1][:5]
            mean=.3*mean+.7*candidates[best].mean(0)
            std=np.maximum([.04,.07,.16,.03],.45*std+.55*candidates[best].std(0))
            (root/f'width_{i:02d}.json').write_text(json.dumps(dict(params=np.r_[base,mean].tolist())))
            print(i,sum(r=='passed' for r,s in results),len(results),flush=True)
