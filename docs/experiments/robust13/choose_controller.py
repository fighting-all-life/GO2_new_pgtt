"""Select checkpoint trio and gait on independent layouts, then freeze the configuration."""
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import csv
import json
import numpy as np
import torch
import fit_controller as fit

ROOT = Path(__file__).resolve().parent
FIRST = 'policy_ascent_range_ft13'
SECOND = 'policy_paired_s1_g1.5'
ORIGINAL = [FIRST, SECOND, 'policy_focus15']
GROUPS = [ORIGINAL, [FIRST, SECOND, 'policy_robust13_clean'],
          [FIRST, 'policy_robust13_clean', 'policy_robust13_map']]


def rollout(job):
    group, config, layout, profile = job
    fit.policies = [models[name] for name in GROUPS[group]]
    result, score = fit.evaluate((candidates[config], layout, profile))
    return group, config, profile, result == 'passed', score


if __name__ == '__main__':
    torch.set_num_threads(1)
    models = {name: fit.load_path(Path('policies')/name) for names in GROUPS for name in names}
    fit.search.delayed.model = fit.search.delayed.create_replica()
    names = ['mirror_half','mirror_01','mirror_05','mirror_delay_00']
    candidates = [json.loads((ROOT/f'{name}.json').read_text())['params'] for name in names]
    rng = np.random.default_rng(815031)
    layouts = rng.uniform([-.22,-.15,-.2,.30,.92,0],[.22,.15,.2,.41,1.22,99000],size=(32,6))
    jobs = [(g,c,layout,profile) for g in range(len(GROUPS)) for c in range(len(candidates))
            for layout in layouts for profile in ('clean','map','imu','motor')]
    totals = defaultdict(list)
    with Pool(20) as pool, (ROOT/'selection_training.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['group','candidate','profile','passed','score'])
        for g,c,profile,passed,score in pool.imap(rollout,jobs,chunksize=4):
            writer.writerow([g,names[c],profile,int(passed),score])
            totals[g,c,profile=='motor'].append((passed,score))
    def rank(key):
        values = totals[key]
        return sum(p for p,s in values), np.mean([s for p,s in values])
    selections = []
    for g in range(len(GROUPS)):
        plain, delayed = [max(range(len(candidates)),key=lambda c:rank((g,c,drive))) for drive in (False,True)]
        selections.append((rank((g,plain,False))[0]+rank((g,delayed,True))[0],
                           rank((g,plain,False))[1]+rank((g,delayed,True))[1],g,plain,delayed))
    _,_,g,plain,delayed = max(selections)
    cfg = dict(policies=GROUPS[g],params=candidates[plain],params_for_20ms_drive=candidates[delayed])
    (ROOT/'selected.json').write_text(json.dumps(cfg,indent=2))
    print(selections,flush=True)
