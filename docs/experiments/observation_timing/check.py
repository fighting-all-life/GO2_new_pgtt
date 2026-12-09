import csv
from itertools import product
from pathlib import Path
from multiprocessing import Pool
import sys
import torch
sys.path.insert(0,'deploy')
from check_go2_stairs import load_path,trial

poses=[(0,0,0),(-.15,.08,.08),(.12,-.10,-.12)]
def run(pair):
    cm,i=pair
    x,y,yaw=poses[i]
    with torch.inference_mode():
        result,t,far=trial(policy,cm/100,start_x=x,start_y=y,start_yaw=yaw,swing_gain=float(sys.argv[2]),training_timing=True)
    return cm,i,result,round(t,3),round(far,3)

if __name__=='__main__':
    torch.set_num_threads(1)
    policy=load_path(Path(sys.argv[1]))
    writer=csv.writer(sys.stdout)
    writer.writerow(['rise_cm','case','result','sim_s','max_x_m'])
    with Pool(4) as pool:
        writer.writerows(pool.map(run,product((0,7,13,15,17,20), range(3))))
