"""Paired six-riser tests using the live five-checkpoint controller."""
import argparse
import csv
import hashlib
import numpy as np
from itertools import product
from multiprocessing import Pool

import paired_stairs as stairs
from deploy.deploy_new.controller import Controller, CONFIG


def run(case):
    mode, height, angle, layout, sign = case
    actor = Controller(50, stabilized=mode == 'stable', speed_assist=True, heading_assist=True)
    stairs.policy_hashes = {mode: hashlib.sha256(CONFIG.read_bytes()).hexdigest()}
    start = None
    ticks = 0
    force = sign * np.random.default_rng(3100+layout).uniform(30., 90.)
    def push(model, data, edge, feet):
        nonlocal start, ticks
        if start is None and data.geom_xpos[feet, 0].max() >= edge:
            start = data.time
        active = start is not None and ticks < 20
        data.xfrc_applied[model.jnt_bodyid[0], 1] = force if active else 0.
        ticks += int(active)
    row = stairs.run((mode, None, height, 'up', angle, layout), push if sign else None,
                     controller=actor, speed=.2)
    return row + [start, ticks*.005*force]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('--layouts', type=int, default=1)
    parser.add_argument('--push', action='store_true')
    args = parser.parse_args()
    cases = product(['original','stable'], ['13'] if args.push else ['7','13'],
                    [0] if args.push else [-20,0,20], range(args.layouts), [-1,1] if args.push else [0])
    with open(args.output,'x') as f, Pool(8) as pool:
        writer = csv.writer(f)
        writer.writerow('mode config_sha256 scene_sha256 profile direction angle layout edge tread y_start status first_edge_s last_edge_s end_s peak_roll_deg riser_contact_ticks end_x end_y end_z push_start_s applied_Ns'.split())
        for row in pool.imap(run, cases):
            writer.writerow(row)
            f.flush()
