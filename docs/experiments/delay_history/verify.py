"""Evaluate the frozen final delay compensator on new staircase layouts."""
from pathlib import Path
import sys, csv
from multiprocessing import Pool
import numpy as np
import torch
import fit

if __name__=='__main__':
    torch.set_num_threads(1)
    fit.teacher=fit.load_path(Path('policies/policy_ascent_range_ft13'))
    if sys.argv[1] != 'uncorrected':
        state=torch.load(Path(sys.argv[1]),weights_only=True)
        fit.net=fit.network()
        fit.net.load_state_dict(state['net'])
        fit.net.eval()
        fit.mu=state['mu']
        fit.sd=state['sd']
    poses=np.random.default_rng(610321).uniform([-.22,-.15,-.20,.30,.92],[.22,.15,.20,.41,1.22],size=(36,5))
    writer=csv.writer(sys.stdout)
    writer.writerow(['case','x0','y0','yaw','tread','edge','result','time','max_x'])
    with Pool(4) as pool:
        for index,(_,_,result) in enumerate(pool.imap(fit.sample,enumerate(poses))):
            writer.writerow([index,*poses[index],*result])
