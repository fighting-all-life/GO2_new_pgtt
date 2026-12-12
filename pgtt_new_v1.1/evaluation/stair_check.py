"""Matched native Go2 tests: ascending, descending, oblique and pure sidestep."""
import argparse
import csv
from itertools import product
from multiprocessing import Pool

import numpy as np

import paired_stairs as sim
from deploy.deploy_new.controller import Controller

MODES = {
    # (tuned, speed assist, heading assist)
    'direct': (False, False, False), 'speed': (False, True, False),
    'heading': (False, False, True), 'stable': (False, True, True),
    'direct_tuned': (True, False, False), 'speed_tuned': (True, True, False),
    'heading_tuned': (True, False, True), 'tuned': (True, True, True),
}


def trial(case):
    mode, height, direction, angle, layout, condition, speed = case
    tuned, speed_assist, heading_assist = MODES[mode]
    policy = Controller(50, stabilized=True, fine_tune=tuned,
                        speed_assist=speed_assist, heading_assist=heading_assist)
    sim.policy_hashes = {mode: sim.hashlib.sha256(sim.Path(
        sim.REPO/'policies/new_policies/go2_stair_ascent_high.json').read_bytes()).hexdigest()}
    side = abs(angle) == 90
    start, ticks, peak_y, peak_pitch = None, 0, 0., 0.
    first_yaw = None
    _, edge, tread, y0, _, _ = sim.scene(height,direction,layout)
    force = {'left':60.,'right':-60.}.get(condition,0.)
    def observe(model, data, edge, feet):
        nonlocal start, ticks, peak_y, peak_pitch, first_yaw
        peak_y = max(peak_y,abs(data.qpos[1]-y0))
        peak_pitch = max(peak_pitch,abs(np.degrees(np.arcsin(np.clip(data.site('imu').xmat[6],-1,1)))))
        if first_yaw is None and data.geom_xpos[feet,0].max() >= edge:
            rot = data.site('imu').xmat
            first_yaw = np.degrees(np.arctan2(rot[3],rot[0]))
            if force:
                start = data.time
        active = start is not None and ticks < 20
        data.xfrc_applied[model.jnt_bodyid[0],1] = force if active else 0.
        ticks += int(active)
    deadline = max(12.,2+(edge+5*tread+.25)/speed)
    row = sim.run((mode,None,height,direction,angle,layout),observe,controller=policy,
                  speed=0. if side else speed, lateral_speed=-np.sign(angle)*speed if side else 0.,
                  friction=.35 if condition=='low' else None, deadline=deadline)
    return [*case[:6], row[10],row[11],row[12],row[13],row[14],peak_pitch,peak_y,row[16],
            row[17]-y0,deadline,force*ticks*.005,row[1],row[2],speed,first_yaw]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output')
    p.add_argument('--modes',nargs='+',default=['direct','direct_tuned'],
                   choices=MODES)
    p.add_argument('--speeds',nargs='+',type=float,default=[.2])
    p.add_argument('--layouts',nargs='+',type=int,default=[0])
    p.add_argument('--angles',nargs='+',type=int,default=[0,-20,20,-90,90])
    p.add_argument('--heights',nargs='+',default=['7','13'])
    p.add_argument('--conditions',nargs='+',default=['clean'],choices=['clean','low','left','right'])
    p.add_argument('--workers',type=int,default=12)
    args=p.parse_args()
    if not all(np.isfinite(v) and v>0 for v in args.speeds):
        p.error('speeds must be positive and finite')
    cases=product(args.modes,args.heights,['up','down'],args.angles,args.layouts,args.conditions,args.speeds)
    with open(args.output,'x') as stream, Pool(args.workers) as pool:
        writer=csv.writer(stream)
        writer.writerow('mode cm direction angle layout condition status first_s last_s end_s roll_deg pitch_deg peak_y_m x_m dy_m deadline_s impulse_Ns config_sha scene_sha speed_mps first_yaw_deg'.split())
        for row in pool.imap_unordered(trial,cases):
            writer.writerow(row)
            stream.flush()
