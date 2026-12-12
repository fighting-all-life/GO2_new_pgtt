"""Blend the standard ascent policy with the retrained high-riser PPO policies."""
import torch
from ascent_actor import build_actor
from ascent_config import gait_parameters


def build_riser_policy(config, load_network, map_hz, latency, *, forward_only=False, speed_assist=True):
    base = gait_parameters(config, map_hz, latency)
    nominal = build_actor(base, [load_network(name) for name in config['policies']],
                          forward_only=forward_only, speed_assist=speed_assist)
    if 'high_riser' not in config:
        return nominal, base
    alternative = config['high_riser']
    params = gait_parameters(alternative, map_hz, latency)
    high = build_actor(params, [load_network(name) for name in alternative['policies']],
                       forward_only=forward_only, speed_assist=speed_assist)
    def policy(observation):
        grid = observation[38:137].reshape(11, 9)
        # A column median requires support across the robot's width.
        rise = (grid[:-1]-grid[1:]).amax(dim=0).median().item()
        weight = max(0., min(1., (rise-.145)/.035))
        if weight == 0.:
            return nominal(observation)
        action = high(observation)
        if weight == 1.:
            return action
        return torch.lerp(nominal(observation),action,weight)
    return policy, base
