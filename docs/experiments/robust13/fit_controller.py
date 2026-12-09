"""Fit a shared blend of trained PPO policies and a tracking correction on random flights."""
import json
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import torch

import search
from check_go2_stairs import load_path,trial
from observation_stress import ObservationStress


def evaluate(job, trace=None, rise=.13, recovery=False):
    parameters, layout, profile = job
    from ascent_actor import build_actor
    actor = build_actor(parameters, policies)
    frequency, gain = parameters[:2]
    search.delayed.policy=actor
    stress=None
    forecast=None
    if profile=='motor':
        stress=search.delayed.Predict()
        stress.frequency=frequency
        stress.gain=gain
        forecast=stress.correct
    elif profile!='clean':
        stress=ObservationStress(profile, int(layout[-1]))
    x,y,yaw,tread,edge=layout[:5]
    command_filter=None
    if len(parameters) > 15:
        yaw_p, yaw_d, side_p, side_v, roll_p, roll_d, speed_p = parameters[15:22]
        forward=np.array([np.cos(yaw),np.sin(yaw)])
        left=np.array([-forward[1],forward[0]])
        initial=np.array([x,y])
        def command_filter(data, angle, gyro, gravity, scan):
            # Stabilize the initial travel heading using current base odometry.
            yaw_error=np.arctan2(np.sin(yaw-angle),np.cos(yaw-angle))
            side_error=(initial-data.qpos[:2]) @ left
            velocity=data.sensor('local_linvel').data
            lateral=side_p*side_error - side_v*velocity[1] + roll_p*gravity[1] + roll_d*gyro[0]
            cmd=np.array([np.clip(.6+speed_p*(.6-velocity[0]),.3,.95),
                          np.clip(lateral,-.65,.65),np.clip(yaw_p*yaw_error-yaw_d*gyro[2],-1.,1.)])
            if len(parameters) >= 30:
                align, side, brake, damping = parameters[26:30]
                grid = scan.reshape(11, 9)
                # The front and left edges of the measured grid have smaller indices.
                forward_slope = np.mean(grid[:3] - grid[-3:]) / .8
                left_slope = np.mean(grid[:, :3] - grid[:, -3:]) / .6
                if forward_slope > .07:
                    error = np.clip(np.arctan2(left_slope, forward_slope), -.65, .65)
                    cmd[2] = np.clip(cmd[2] + align*error - damping*gyro[2], -1., 1.)
                    cmd[1] = np.clip(cmd[1] + side*np.sin(error), -.4, .4)
                    cmd[0] = np.clip(cmd[0] - brake*abs(gravity[1]), .25, .95)
            if profile == 'motor':
                stress.command=cmd
            return cmd
    if recovery:
        from recovery import Recovery
        planner = Recovery(search.delayed.model, actor, frequency, gain, profile == 'motor')
        base_filter, base_forecast = command_filter, forecast
        def command_filter(data, angle, gyro, gravity, scan):
            cmd = (.6,0.,0.) if base_filter is None else base_filter(data, angle, gyro, gravity, scan)
            planner.sensor = (gyro, gravity, cmd)
            return cmd
        def forecast(data, phase, scan, action, pose):
            if base_forecast is None:
                target = pose + .5*action*search.delayed.sagittal_multiplier(scan.reshape(11,9), gain)
            else:
                target = base_forecast(data, phase, scan, action, pose)
            return planner.correct(data, phase, scan, action, pose, target, *planner.sensor)
    with torch.inference_mode():
        result,t,far=trial(actor,rise,trace=trace,start_x=x,start_y=y,start_yaw=yaw,tread=tread,first_edge=edge,
                           stress=stress,frequency=frequency,swing_gain=gain,forecast=forecast,command_filter=command_filter)
    end=edge+tread*5+.7
    score=4*min(1.,(far-x)/(end-x))+(6.+(12.-t)*.16 if result=='passed' else 0.)-(1. if result.startswith('tilted') else 0.)
    return result,score


if __name__=='__main__':
    torch.set_num_threads(1)
    policies=[load_path(Path('policies')/n) for n in ('policy_ascent_range_ft13','policy_paired_s1_g1.5','policy_focus15')]
    search.delayed.model=search.delayed.create_replica()
    root=Path(__file__).resolve().parent
    rng=np.random.default_rng(8291)
    mean=np.array([2.10,1.55,.05,-1.,-1.,1.,0.])
    std=np.array([.25,.17,.12,1.1,1.1,.13,.05])
    with Pool(10) as pool:
        for gen in range(16):
            samples=np.clip(mean+rng.normal(size=(24,len(mean)))*std,[1.7,1.25,-.2,-4,-4,.72,-.15],[2.75,1.9,.4,3,3,1.3,.15])
            samples[0]=mean
            layouts=rng.uniform([-.22,-.15,-.20,.30,.92,0],[.22,.15,.20,.41,1.22,99000],size=(4,6))
            jobs=[(p,layout,kind) for p in samples for layout,kind in zip(layouts,('clean','map','imu','motor'))]
            results=pool.map(evaluate,jobs)
            scores=np.array([s for _,s in results]).reshape(len(samples),4)
            ranks=np.argsort(scores.mean(1)+.3*scores.min(1))[::-1]
            elite=samples[ranks[:6]]
            mean=.3*mean+.7*elite.mean(0)
            std=np.maximum([.08,.045,.035,.22,.22,.035,.014],.45*std+.55*elite.std(0))
            (root/f'fit_{gen:02d}.json').write_text(json.dumps(dict(params=mean.tolist(),elite=elite[0].tolist(),mean_score=scores.mean().item())))
            print(gen,mean.tolist(),sum(r=='passed' for r,s in results),flush=True)
