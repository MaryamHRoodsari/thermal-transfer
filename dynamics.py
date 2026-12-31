"""One 30-minute forecast from 12 historical ten-minute sensor observations."""

import numpy as np
import torch
from torch import nn

FIELDS = ["T1", "T2", "T3", "T6", "RH_1"]
HISTORY = 12
LEAD = 3


def sequence(x):
    """Fixed units keep normalization independent of future or test values."""
    scaled = x / np.array([0.15, 0.15, 0.15, 0.5, 2.0])
    changes = np.diff(scaled, axis=1, prepend=scaled[:, :1])
    gaps = (x[:, :, 1:4] - x[:, :, :1]) / np.array([3.0, 3.0, 15.0])
    return np.concatenate([changes, gaps, (x[:, :, 4:5] - 40) / 10], axis=-1).astype(
        "float32"
    )


class Dynamics(nn.Module):
    """Positive heat exchange branch plus a bounded recurrent disturbance."""

    def __init__(self, hybrid=True):
        super().__init__()
        self.gru = nn.GRU(9, 12, batch_first=True)
        self.head = nn.Linear(12, 1)
        self.hybrid = hybrid
        if hybrid:
            self.rates = nn.Parameter(torch.tensor([-4.0, -4.0, -6.0]))
            self.bias = nn.Parameter(torch.tensor(0.03))

    def forward(self, history, gaps):
        _, state = self.gru(history)
        disturbance = 0.65 * torch.tanh(self.head(state[-1]).squeeze(-1))
        if not self.hybrid:
            return disturbance
        # The unassigned mass stays in the room. Passive mixing is convex.
        mix = torch.softmax(torch.cat([self.rates, self.rates.new_zeros(1)]), dim=0)[:3]
        return gaps @ mix + self.bias + disturbance


def tensors(x):
    return torch.from_numpy(sequence(x)), torch.tensor(
        x[:, -1, 1:4] - x[:, -1, :1], dtype=torch.float32
    )


def restore(weights):
    model = Dynamics()
    model.load_state_dict(
        {k: torch.tensor(v, dtype=torch.float32) for k, v in weights.items()}
    )
    return model.eval()


@torch.inference_mode()
def predict(members, x):
    seq, gaps = tensors(x)
    return torch.stack([model(seq, gaps) for model in members]).mean(0).numpy()
