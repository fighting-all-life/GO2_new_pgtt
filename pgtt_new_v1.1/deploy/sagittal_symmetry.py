"""Reflect Go2 actor observations and actions across the forward vertical plane."""
import torch

# qpos and actuator arrays use different first legs, but each stores L/R pairs.
PAIR = [1, 0, 3, 2]


def reflect_joints(joints):
    reflected = joints.reshape(4, 3)[PAIR].clone()
    reflected[:, 0] *= -1
    return reflected.flatten()


def reflect_observation(obs):
    reflected = obs.clone()
    reflected[[0, 2, 4, -2, -1]] *= -1
    for start in (6, 18, 138):
        reflected[start:start+12] = reflect_joints(obs[start:start+12])
    for start in (30, 34):
        reflected[start:start+4] = obs[start:start+4][PAIR]
    reflected[38:137] = obs[38:137].reshape(11, 9).flip([1]).flatten()
    return reflected
