"""
    feed forward neural networks with the Mixter of experts 

"""
import torch
import torch.nn as nn
from Activation import ReLU2

class ffn(nn.Module):
    def __init__(self, config, intermediate_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.hidden_size, intermediate_size, bias=False),
            ReLU2(),
            nn.Linear(intermediate_size, config.hidden_size, bias=False))
        
    def forward(self,x):
        return self.net(x)