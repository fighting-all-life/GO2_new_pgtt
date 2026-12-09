"""Fit symmetry blend and gait parameters on independent training layouts."""
from multiprocessing import Pool
from pathlib import Path
import argparse
import json
import torch
import numpy as np
import fit_controller as fit

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--delay', action='store_true', help='Fit the known 20 ms queued drive')
    args = parser.parse_args()
    prefix = 'mirror_delay' if args.delay else 'mirror'
    root = Path(__file__).resolve().parent
    torch.set_num_threads(1)
    fit.policies = [fit.load_path(Path('policies')/name) for name in
                    ('policy_ascent_range_ft13','policy_paired_s1_g1.5','policy_focus15')]
    fit.search.delayed.model = fit.search.delayed.create_replica()
    base = np.r_[json.loads((root/'width_14.json').read_text())['params'], np.zeros(5)]
    slots = [0,1,2,5,6,30]
    mean = base[slots].copy()
    mean[-1] = .5
    spread = np.array([.18,.13,.07,.08,.03,.20])
    rng = np.random.default_rng(634785 + int(args.delay))
    with Pool(14) as pool:
        for generation in range(15):
            candidates = np.clip(mean + rng.normal(size=(20,6))*spread,
                                 [1.7,1.28,-.15,.65,-.12,0.], [2.85,2.,.45,1.25,.15,1.])
            candidates[0] = mean
            layouts = rng.uniform([-.22,-.15,-.2,.30,.92,0],[.22,.15,.2,.41,1.22,99000],size=(8,6))
            profiles = ['motor']*8 if args.delay else ['clean','map','imu','motor']*2
            jobs = []
            for candidate in candidates:
                params = base.copy()
                params[slots] = candidate
                jobs.extend((params,layout,profile) for layout,profile in zip(layouts,profiles))
            scores = np.array([s for _,s in pool.map(fit.evaluate,jobs)]).reshape(-1,len(layouts))
            ranks = np.argsort(scores.mean(axis=1)+.7*np.sort(scores,axis=1)[:,:2].mean(axis=1))
            winners = candidates[ranks[-5:]]
            mean = .25*mean + .75*winners.mean(axis=0)
            spread = np.maximum([.045,.035,.018,.018,.009,.045], .45*spread+.55*winners.std(axis=0))
            base[slots] = mean
            (root/f'{prefix}_{generation:02d}.json').write_text(json.dumps(dict(params=base.tolist())))
            print(generation,(scores>8).sum(),scores.size,flush=True)
