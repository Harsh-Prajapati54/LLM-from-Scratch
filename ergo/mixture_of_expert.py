"""

    in this file i have implemented the mixture of expert

"""
from config import config
import torch
import torch.nn as nn
from Activation import ReLU2

# Expert - a single network

class Expert(nn.Module):
    """
        One expert: Linear -> ReLU² -> Linear -> Dropout

    x: (..., hidden_size) -> y: same shape
    """
    def __init__(self, config):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size, bias=False),
            ReLU2(),
            nn.Linear(config.intermediate_size, config.hidden_size, bias=False),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":
    # small sizes so the check runs fast; the real config uses the same code
    class small_config(config):
        hidden_size = 64
        intermediate_size = 32

    expert = Expert(small_config)
    x = torch.randn(2, 10, 64)

    print(expert(x).shape == x.shape)                      # shape is kept
    expert.eval()
    print(torch.equal(expert(x), expert(x)))               # eval: no dropout, same output every time
    expert.train()
    print((expert(x) == 0).float().mean().item() > 0)      # train: dropout zeroes some values
