"""Paired frozen-actor comparison. No DDS or live LiDAR involved."""
import argparse
import csv
import hashlib
import itertools
import tempfile
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / 'go2_perception'))
import compare
from compare import sim, Controller

# (stabilized, fill radius, robust mapper, heading, speed, tuned)
MODES = {
    'legacy': (False, .50, False, False, False, False),
    'control': (True, .50, False, False, False, False),
    'v11': (True, .13, False, False, False, False),
    'experimental': (True, .13, True, False, False, False),
    'heading': (True, .13, False, True, False, False),
    'speed': (True, .13, False, False, True, False),
    'both': (True, .13, False, True, True, False),
    'tuned': (True, .13, False, False, False, True),
}


@lru_cache(None)
def policy(mode):
    stable, _, _, heading, speed, tuned = MODES[mode]
    return Controller(50, stabilized=stable, fine_tune=tuned,
                      heading_assist=heading, speed_assist=speed)


def run(task):
    mode, cm, way, angle, layout, condition = task
    seed = layout*100000 + (angle+90)*100 + int(cm) + 50000*(way == "up")
    _, radius, robust, *_ = MODES[mode]
    scan = compare.Scanner('new' if robust else 'old', seed, condition != 'clean', radius=radius)
    _, edge, tread, y0, _, sha = sim.scene(cm, way, layout)
    side = abs(angle) == 90
    speed = .30
    normal = speed if side else speed*np.cos(np.deg2rad(angle))
    deadline = max(12., 2+(edge+5*tread+.35)/normal)
    ticks = 0
    started = False
    force = (-60. if layout%2 else 60.) if condition=='push' else 0.

    def push(model, data, edge, feet):
        nonlocal ticks, started
        if not started and data.geom_xpos[feet,0].max() >= edge:
            started = True
        active = started and ticks < 20
        data.xfrc_applied[model.jnt_bodyid[0],1] = force if active else 0.
        ticks += int(active)

    try:
        r = sim.run((mode,None,cm,way,angle,layout), observe=push if force else None,
                    controller=policy(mode), speed=0 if side else speed,
                    lateral_speed=-np.sign(angle)*speed if side else 0,
                    friction=.35 if condition=='slip' else None, deadline=deadline, scan=scan)
        metrics = [*r[10:17],r[17]-y0]
    except compare.LostMap:
        metrics = ['lost_map']+[np.nan]*7
    return [*task,*metrics,force*ticks*.005,scan.observed,scan.rejected,seed,sha,sim.policy_hashes[mode]]


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--workers',type=int,default=16)
    p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES)[:4])
    p.add_argument('--cm',nargs='+',default=['7','13','15','17','20'])
    p.add_argument('--angles',nargs='+',type=int,default=[0,-20,20,-45,45,-90,90])
    p.add_argument('--layouts',nargs='+',type=int,default=[321,322])
    p.add_argument('--conditions',nargs='+',choices=['clean','noise','push','slip'],
                   default=['clean','noise','push','slip'])
    args = p.parse_args()
    digest = hashlib.sha256()
    for line in (sim.REPO/'SHA256SUMS').read_text().splitlines():
        expected, filename = line.split()
        data = (sim.REPO/filename).read_bytes()
        if hashlib.sha256(data).hexdigest()!=expected:
            raise ValueError(filename)
        digest.update(data)
    sim.policy_hashes = dict.fromkeys(args.modes,digest.hexdigest())
    cases = itertools.product(args.cm,['up','down'],args.angles,args.layouts,args.conditions)
    tasks = ((mode,*case) for case in cases for mode in args.modes)
    with tempfile.TemporaryDirectory() as tmp:
        compare.replay = compare.native(tmp)
        with args.output.open('x') as stream, get_context('fork').Pool(args.workers) as pool:
            writer = csv.writer(stream)
            writer.writerow(('mode cm way angle layout condition status first_s last_s end_s '
                             'roll_deg contact_ticks x dy impulse_Ns scans rejected seed scene_sha bundle_sha').split())
            for row in pool.imap_unordered(run,tasks):
                writer.writerow(row)
                stream.flush()
