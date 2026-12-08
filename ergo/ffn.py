"""
    feed forward neural networks with the Mixter of experts 

"""
import torch
import torch.nn as nn


class ffn(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim , emb_dim * 4),
            nn.ReLU(),
            nn.Linear(emb_dim * 4,emb_dim))
        
    def forward(self,x):
        return self.net(x)