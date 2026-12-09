"""Fit phase-conditioned swing corrections by elite sampling in native MuJoCo."""
import json
from pathlib import Path
import sys
from multiprocessing import Pool
import numpy as np
import torch
sys.path.insert(0, 'deploy')
from check_go2_stairs import load_path, trial

directory = Path(__file__).resolve().parent
weights = Path('policies/policy_go2_pgtt_level13_run0')


def init_worker():
    global policy
    torch.set_num_threads(1)
    policy = load_path(weights)


def rollout(job):
    params, height, x0, yaw, edge, tread = job
    with torch.inference_mode():
        outcome, t, peak = trial(policy, height, start_x=x0, start_yaw=yaw,
                                 gait_params=params, first_edge=edge, tread=tread)
    # Progress from first edge in tread units comparable across scene dimensions.
    score = (peak-edge)/tread + (2+(12-t)*.15 if outcome == 'passed' else 0)
    if outcome.startswith('tilted'):
        score -= 1.
    return score, outcome


if __name__ == '__main__':
    rng = np.random.default_rng(483)
    mean = np.array([.5, -.18, -.10, 0., .4, -.12, -.03, 0.])
    std = np.tile([.45, .38, .25, .85], 2)
    low = np.tile([-.35, -.9, -.65, -2.], 2)
    high = np.tile([1.5, .65, .65, 2.], 2)
    with Pool(6, initializer=init_worker) as pool:
        for generation in range(15):
            pop = np.clip(mean + rng.normal(size=(24, 8))*std, low, high)
            pop[0] = mean
            # Train on varying flights, reserve the original three poses for evaluation.
            cases = [(rng.uniform(.12,.15), rng.uniform(-.2,.2), rng.uniform(-.10,.10),
                      rng.uniform(.9,1.2),rng.uniform(.31,.42)),
                     (rng.uniform(.17,.20), rng.uniform(-.2,.2), rng.uniform(-.10,.10),
                      rng.uniform(.9,1.2),rng.uniform(.31,.42))]
            results = pool.map(rollout, [(p,*case) for p in pop for case in cases])
            scores = np.array([s for s,_ in results]).reshape(-1,2)
            rank = np.argsort(scores[:,0]*.65+scores[:,1]*.35)[::-1]
            elite = pop[rank[:5]]
            mean = .25*mean + .75*elite.mean(0)
            std = np.maximum(np.tile([.08,.06,.045,.12],2), .4*std+.6*elite.std(0))
            record = dict(generation=generation, cases=cases, params=mean.tolist(),
                          sample_best=pop[rank[0]].tolist(), score=scores[rank[0]].tolist(),
                          passed=sum(r=='passed' for _,r in results))
            (directory/f'generation_{generation:02d}.json').write_text(json.dumps(record))
            print(record,flush=True)
