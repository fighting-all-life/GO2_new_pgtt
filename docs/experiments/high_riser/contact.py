from pathlib import Path
import sys
import csv
import numpy as np
import torch
sys.path.insert(0, 'deploy')
from check_go2_stairs import load_path,trial

def inspect(model,data,phase,z):
    row=[round(data.time,3),*data.qpos[:3]]
    for leg in ('FR','FL','RR','RL'):
        foot=data.site(leg+'_foot').xpos
        row.extend((foot[0],foot[2]))
        touched=[]
        for c in data.contact:
            a,b=[model.geom(i).name for i in c.geom]
            if leg in (a,b):
                touched.append((a if b==leg else b)+'@'+str(round(abs(c.frame[2]),2)))
        row.append('|'.join(touched))
    writer.writerow(row)

if __name__=='__main__':
    torch.set_num_threads(1)
    writer=csv.writer(sys.stdout)
    writer.writerow(['time','x','y','z']+[leg+'_'+v for leg in ('FR','FL','RR','RL') for v in ('x','z','contacts')])
    with torch.inference_mode():
        trial(load_path(Path('policies/policy_ascent_range_ft13')),.20,trace=inspect,swing_gain=1.5)
