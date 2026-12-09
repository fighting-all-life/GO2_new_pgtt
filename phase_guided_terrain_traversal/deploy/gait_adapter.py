"""Apply a learned Go2 gait style using the deployment height map and phase."""
import numpy as np


def gait_offset(scan, phase, params):
    height = scan.reshape(11, 9)
    # Positive forward differences capture ascending edges in robot coordinates.
    rise = np.max(height[:-1] - height[1:])
    activation = np.clip((rise - .065) / .07, 0., 1.)
    if activation == 0:
        return np.zeros(12)
    leg_group = np.repeat(params.reshape(2, 4), 2, axis=0)
    swing = np.maximum(-np.sin(phase + leg_group[:, 3]), 0.)
    lift = leg_group[:, 0] * swing
    out = np.zeros((4, 3))
    # Knee flexion shortens the leg. Hip compensation offsets the shift of the foot.
    out[:, 1] = .5 * lift + leg_group[:, 1] * swing + leg_group[:, 2]
    out[:, 2] = -lift
    return activation * out.ravel()


def high_step_offset(scan, phase, params):
    """Pitch-plane style terms for a high riser, in actuator order FR/FL/RR/RL."""
    height = scan.reshape(11, 9)
    rise = np.max(height[:-1] - height[1:])
    activation = np.clip((rise - .14) / .04, 0., 1.)
    if activation == 0:
        return np.zeros(12)
    style = np.repeat(np.reshape(params, (2, 5)), 2, axis=0)
    swing = np.maximum(-np.sin(phase + style[:, 4]), 0.)
    stance = 1 - swing
    out = np.zeros((4, 3))
    out[:, 1] = style[:, 0]*stance + style[:, 1]*swing
    out[:, 2] = style[:, 2]*stance + style[:, 3]*swing
    return activation*out.ravel()
