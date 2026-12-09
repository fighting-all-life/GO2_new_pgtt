from itertools import product
from pathlib import Path
from multiprocessing import Pool
import sys,csv,torch
sys.path.insert(0,'deploy')
from check_go2_stairs import load_path,trial


def run(case):
    h, terrain, pose=case
    with torch.inference_mode():
        result,t,x=trial(policy,h/100,terrain_profile=terrain,
                         start_x=pose[0],start_y=pose[1],start_yaw=pose[2],swing_gain=gain)
    return h,terrain,*pose,result,round(t,3),round(x,3)


if __name__=='__main__':
    torch.set_num_threads(1)
    policy=load_path(Path(sys.argv[1]))
    gain=float(sys.argv[2])
    poses=((0,0,0),(-.15,.08,.08),(.12,-.1,-.12))
    writer=csv.writer(sys.stdout)
    writer.writerow('rise_cm terrain x0 y0 yaw result t max_x'.split())
    with Pool(4) as pool:
        for row in pool.imap(run,product((7,13),('downsteps','uphill','downhill'),poses)):
            writer.writerow(row)
