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
    base=json.loads((root/'width_14.json').read_text())['params']
    rng=np.random.default_rng(541301)
    mean=np.array([1.4,.15,.40,.12])
    std=np.array([.8,.35,.45,.18])
    with Pool(12) as pool:
        for i in range(12):
            candidates=np.clip(mean+std*rng.normal(size=(22,4)),[0.,-.65,-.4,-.25],[4.,.85,1.5,.65])
            candidates[0]=mean
            layouts=rng.uniform([-.22,-.15,-.2,.30,.92,0],[.22,.15,.2,.41,1.22,99000],size=(6,6))
            kinds=('clean','map','imu','motor','map','motor')
            jobs=[(np.r_[base,p],layout,kind) for p in candidates for layout,kind in zip(layouts,kinds)]
            results=pool.map(fit.evaluate,jobs)
            scores=np.array([s for r,s in results]).reshape(len(candidates),len(kinds))
            best=np.argsort(.3*scores.mean(1)+.7*scores.min(1))[::-1][:5]
            mean=.3*mean+.7*candidates[best].mean(0)
            std=np.maximum([.04,.07,.16,.03],.45*std+.55*candidates[best].std(0))
            (root/f'edge_{i:02d}.json').write_text(json.dumps(dict(params=np.r_[base,mean].tolist())))
            print(i,sum(r=='passed' for r,s in results),len(results),flush=True)
