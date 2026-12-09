import pickle
import torch
from policy_net import MLP


class Statistics:
    pass


def restore_numpy(build, args, state, metadata):
    array = build(*args)
    array.__setstate__(state)
    return array


class WeightsReader(pickle.Unpickler):
    """Read the repository checkpoints without importing the training stack."""
    def find_class(self, module, name):
        if (module, name) == ('brax.training.agents.ppo.losses', 'PPONetworkParams'):
            return Statistics
        if (module, name) == ('jax._src.array', '_reconstruct_array'):
            return restore_numpy
        if (module, name) == ('brax.training.acme.running_statistics', 'RunningStatisticsState'):
            return Statistics
        return super().find_class(module, name)


def load_path(path):
    with path.open('rb') as stream:
        params = WeightsReader(stream).load()
    network = params[1] if isinstance(params[1], dict) else params[1].policy
    layers = network['params'].values()
    return MLP([v['kernel'] for v in layers], [v['bias'] for v in layers],
               torch.nn.SiLU(), params[0].mean['state'], params[0].std['state']).eval()
