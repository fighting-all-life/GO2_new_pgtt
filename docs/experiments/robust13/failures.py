import csv
import json
from pathlib import Path
from multiprocessing import Pool
import sys
import numpy as np
import torch
import fit_controller as fit


def inspect(row):
    i=int(row['layout'])
    records=[]
    tick=0
    def trace(model,data,phase,scan):
        nonlocal tick
        tick+=1
        if tick%4==0:
            r=data.site('imu').xmat.reshape(3,3)
            records.append([i,row['profile'],data.time,*data.qpos[:3],*data.qvel[:3],
                            np.degrees(np.arctan2(r[2,1],r[2,2])),
                            np.degrees(np.arcsin(-r[2,0])),
                            np.degrees(np.arctan2(r[1,0],r[0,0]))])
    fit.evaluate((params,layouts[i],row['profile']),trace)
    return records

if __name__=='__main__':
    base=Path(__file__).parent
    params=json.loads((base/'fit_15.json').read_text())['params']
    poses=lambda seed,n:np.random.default_rng(seed).uniform([-.22,-.15,-.20,.30,.92],[.22,.15,.20,.41,1.22],size=(n,5))
    layouts=np.column_stack([np.vstack([[(0,0,0,.35,1),(-.15,.08,.08,.35,1),(.12,-.1,-.12,.35,1)],poses(78333,12),poses(610321,36)]),np.r_[902+np.arange(3),902+np.arange(12),902+np.arange(36)]])
    torch.set_num_threads(1)
    fit.policies=[fit.load_path(Path('policies')/n) for n in ('policy_ascent_range_ft13','policy_paired_s1_g1.5','policy_focus15')]
    fit.search.delayed.model=fit.search.delayed.create_replica()
    failed=[r for r in csv.DictReader((base/'verified.csv').open()) if r['result']!='passed']
    with Pool(5) as pool:
        writer=csv.writer(sys.stdout)
        writer.writerow('layout profile time x y z vx vy vz roll pitch yaw'.split())
        for records in pool.imap(inspect,failed): writer.writerows(records)
