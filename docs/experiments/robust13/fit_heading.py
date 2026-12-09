from pathlib import Path
import json
from multiprocessing import Pool
import numpy as np
import torch
import fit_controller as fit

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    torch.set_num_threads(1)
    fit.policies=[fit.load_path(Path('policies')/n) for n in ('policy_ascent_range_ft13','policy_paired_s1_g1.5','policy_focus15')]
    fit.search.delayed.model=fit.search.delayed.create_replica()
    base=json.loads((root/'balance_23.json').read_text())['params']
    rng=np.random.default_rng(711337)
    mean=np.array([1.2,.08,.2,.25,.5,.10,.1])
    std=np.array([1.,.22,.60,.35,.9,.15,.25])
    with Pool(10) as pool:
        for i in range(21):
            candidates=np.clip(mean+std*rng.normal(size=(24,len(mean))),[-1,-.4,-2,-1,-3,-.65,-.4],[4.,.8,2,1.5,3,.65,1.])
            candidates[0]=mean
            layouts=rng.uniform([-.23,-.16,-.22,.29,.91,0],[.23,.16,.22,.43,1.24,99000],size=(7,6))
            kinds=('clean','imu','map','motor','clean','map','motor')
            results=pool.map(fit.evaluate,[(np.r_[base,p],layout,kind) for p in candidates for layout,kind in zip(layouts,kinds)])
            scores=np.array([s for r,s in results]).reshape(len(candidates),len(kinds))
            best=np.argsort(.3*scores.mean(1)+.7*scores.min(1))[::-1][:5]
            mean=.25*mean+.75*candidates[best].mean(0)
            std=np.maximum([.14,.035,.09,.055,.15,.035,.04],.45*std+.55*candidates[best].std(0))
            (root/f'heading_{i:02d}.json').write_text(json.dumps(dict(params=np.r_[base,mean].tolist())))
            print(i,sum(r=='passed' for r,s in results),len(results),flush=True)
