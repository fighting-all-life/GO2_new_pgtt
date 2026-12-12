"""Build the trained Go2 ascent actor from frozen parameters and PPO networks."""
import numpy as np
import torch


def build_actor(parameters, policies, *, forward_only=False, speed_assist=True):
    frequency, gain, speed, mix1, mix2, height_scale, lean = parameters[:7]
    weights=np.exp([0,mix1,mix2])
    weights/=weights.sum()
    def raw_actor(x):
        obs=x.clone()
        # Pitch trim (gravity x component) and requested forward speed feedforward.
        severity=torch.clamp(torch.max((x[38:137].reshape(11,9)[:-1]-x[38:137].reshape(11,9)[1:])),0,.13)/.13
        obs[3]+=lean*severity
        obs[38:137]*=height_scale
        if speed_assist and (not forward_only or x[-3] > 0):
            obs[-3]+=speed*severity
        base_action = sum(w*p(obs) for w,p in zip(weights,policies))
        if len(parameters) < 15:
            return base_action
        roll_k, roll_d, pitch_k, pitch_d, lateral, yaw_d, lift, crouch = parameters[7:15]
        # Match the actuator order used by the gait phases (FR, FL, RR, RL).
        roll = -x[4]*roll_k + x[0]*roll_d
        pitch = x[3]*pitch_k + x[1]*pitch_d
        extension = roll*x.new_tensor([1,-1,1,-1]) + pitch*x.new_tensor([1,1,-1,-1])
        swing = (-x[34:38]).clamp(0.,1.)
        knee = ((1.-swing)*extension - swing*lift + crouch).clamp(-.75,.75)
        abduction = (lateral*x[4] + yaw_d*x[2]*x.new_tensor([1,1,-1,-1])).clamp(-.35,.35)
        if len(parameters) >= 26:
            stance_width, swing_width, roll_width, lateral_speed = parameters[22:26]
            width = (1-swing)*stance_width + swing*swing_width + roll_width*torch.abs(x[4])
            abduction = abduction + width*x.new_tensor([-1,1,-1,1]) + lateral_speed*x[0]*swing
        residual = torch.stack([abduction,-.5*knee,knee],dim=1).flatten()
        return base_action + severity*residual
    actor = raw_actor
    if len(parameters) >= 31:
        from sagittal_symmetry import reflect_observation, reflect_joints
        mirror_weight = parameters[30]
        def actor(x):
            reflected_action = reflect_joints(raw_actor(reflect_observation(x)))
            return (1.-mirror_weight)*raw_actor(x) + mirror_weight*reflected_action
    return actor
