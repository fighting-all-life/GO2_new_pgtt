from pathlib import Path
import sys
from itertools import product
from multiprocessing import Pool
sys.path.insert(0, 'deploy')
import torch
from check_go2_stairs import load_path, trial


def run(pair):
    h, f = pair
    with torch.inference_mode():
        outcome, t, x = trial(policy, h/100, swing_gain=f)
    return h, f, outcome, round(t, 3), round(x, 3)


if __name__ == '__main__':
    torch.set_num_threads(1)
    policy = load_path(Path('policies/policy_go2_pgtt_level03_run0'))
    print('rise_cm,sagittal_gain,result,time_s,peak_x')
    with Pool(4) as pool:
        for row in pool.imap(run, product((13,20), (0.75,1.,1.25,1.5,1.75,2.,2.5,3.))):
            print(*row, sep=',', flush=True)
