from pathlib import Path
import csv
import sys
import multiprocessing as mp
import torch
sys.path.insert(0, 'deploy')
from check_go2_stairs import load_path, trial


def run(pair):
    path, cm = pair
    with torch.inference_mode():
        outcome,t,x = trial(load_path(path),cm/100)
    return path.name,cm,outcome,round(t,3),round(x,3)


if __name__ == '__main__':
    torch.set_num_threads(1)
    candidates=sorted(Path('policies').glob('policy_go2_pgtt_level*_run*'))+[Path('policies/pgtt')]
    writer=csv.writer(sys.stdout)
    writer.writerow(['name','rise_cm','outcome','time','max_x'])
    with mp.Pool(4) as pool:
        for row in pool.imap(run, [(p,h) for p in candidates for h in (13,20)]):
            writer.writerow(row)
            sys.stdout.flush()
