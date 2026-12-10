import torch
from torch import nn


def step_inputs(next_obs, actions):
    return torch.cat((torch.as_tensor(next_obs), torch.as_tensor(actions)), dim=-1).float()


class RewardModel(nn.Module):
    # MLP reward model with normalization
    def __init__(self, input_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.zeros(input_dim), requires_grad=False)
        self.std = nn.Parameter(torch.ones(input_dim), requires_grad=False)
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, inputs):
        inputs = (inputs - self.mean) / self.std
        return self.network(inputs).squeeze(-1)


def load_reward_model(path):
    # save reward model to checkpoint
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = RewardModel(checkpoint["input_dim"])
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint["env_id"]
