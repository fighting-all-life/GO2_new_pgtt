"""Tune shared roll/pitch feedback on random training layouts, with all stress profiles."""
import json
import sys
from pathlib import Path
from multiprocessing import Pool
import torch
import numpy as np
import fit_controller as fit

if __name__=='__main__':
    torch.set_num_threads(1)
    fit.policies=[fit.load_path(Path('policies')/n) for n in ('policy_ascent_range_ft13','policy_paired_s1_g1.5','policy_focus15')]
    fit.search.delayed.model=fit.search.delayed.create_replica()
    out=Path(__file__).resolve().parent
    initial=np.array(json.loads((out/'fit_15.json').read_text())['params'])
    mean=np.r_[initial,np.zeros(8)]
    std=np.array([.14,.08,.07,.3,.3,.05,.025, .9,.12,.9,.12,.55,.07,.3,.15])
    lo=np.r_[[1.7,1.25,-.2,-4,-4,.72,-.15],[-3.,-.5,-3.,-.5,-2.,-.3,-.9,-.5]]
    hi=np.r_[[2.8,1.95,.4,3,3,1.3,.15],[3.,.5,3.,.5,2.,.3,.9,.5]]
    rng=np.random.default_rng(72278)
    with Pool(10) as pool:
        for i in range(24):
            candidates=np.clip(mean+std*rng.normal(size=(28,len(mean))),lo,hi)
            candidates[0]=mean
            layouts=rng.uniform([-.23,-.16,-.21,.295,.915,0],[.23,.16,.21,.415,1.23,99000],size=(6,6))
            kinds=('clean','imu','map','motor','clean','map')
            results=pool.map(fit.evaluate,[(p,layout,kind) for p in candidates for layout,kind in zip(layouts,kinds)])
            scores=np.array([s for r,s in results]).reshape(len(candidates),6)
            best=np.argsort(.5*scores.mean(1)+.5*scores.min(1))[::-1][:6]
            mean=.35*mean+.65*candidates[best].mean(0)
            std=np.maximum(np.array([.045,.025,.02,.10,.10,.012,.008,.18,.03,.18,.03,.10,.02,.08,.05]),.5*std+.5*candidates[best].std(0))
            (out/f'balance_{i:02d}.json').write_text(json.dumps(dict(params=mean.tolist())))
            print(i,sum(r=='passed' for r,s in results),len(results),flush=True)
