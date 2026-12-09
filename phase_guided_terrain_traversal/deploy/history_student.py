"""Go2 student policy with current terrain and three previous control frames."""
import torch
from torch import nn


class HistoryStudent(nn.Module):
    def __init__(self, experts):
        super().__init__()
        width = 64 if experts == 3 else 168
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(216, width), nn.SiLU(), nn.Linear(width, 64))
            for _ in range(experts)])
        self.gate = nn.Linear(216, experts) if experts > 1 else None
        self.head = nn.Sequential(nn.Linear(163, 192), nn.SiLU(), nn.Linear(192, 12))
        self.register_buffer('mean', torch.zeros(315))
        self.register_buffer('scale', torch.ones(315))

    def forward(self, observation):
        state = (observation-self.mean)/self.scale
        history, terrain = state.split([216, 99], dim=-1)
        if self.gate is None:
            feature = self.experts[0](history)
            balance = feature.new_zeros(())
        else:
            weights = self.gate(history).softmax(-1)
            features = torch.stack([expert(history) for expert in self.experts], dim=-2)
            feature = (features*weights.unsqueeze(-1)).sum(-2)
            balance = (weights.mean(0)-1./len(self.experts)).square().mean()
        return self.head(torch.cat((feature,terrain),dim=-1)), balance


class History:
    def __init__(self):
        self.frames = []

    def pack(self, observation):
        frame = torch.cat((observation[:38], observation[137:]))
        if not self.frames:
            self.frames = [frame]*3
        inputs = torch.cat((*self.frames, frame, observation[38:137]))
        self.frames = [*self.frames[1:],frame]
        return inputs
