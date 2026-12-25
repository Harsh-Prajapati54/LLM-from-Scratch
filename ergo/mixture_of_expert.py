"""

    in this file i have implemented the mixture of expert

"""
from config import config
import torch
import torch.nn as nn
import torch.nn.functional as F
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

# First define the top k router module 
class TopkRouter(nn.Module):
    def __init__(self, config):
        super(TopkRouter, self).__init__()
        self.num_experts_per_token = config.num_experts_per_token
        self.linear =nn.Linear(config.hidden_size, config.num_experts, bias= False)
    
    def forward(self, mh_output):
        # mh_output is the output tensor from multihead self attention block
        logits = self.linear(mh_output)
        top_k_logits, indices = logits.topk(self.num_experts_per_token, dim=-1)
        zeros = torch.full_like(logits, float('-inf'))
        sparse_logits = zeros.scatter(-1, indices, top_k_logits)
        router_output = F.sigmoid(sparse_logits)
        return router_output, indices


if __name__ == "__main__":
    # small sizes so the check runs fast; the real config uses the same code
    class small_config(config):
        hidden_size = 64
        intermediate_size = 32
        num_experts = 4
        
    expert = Expert(small_config)
    x = torch.randn(2, 10, 64)

    print(expert(x).shape == x.shape)                      # shape is kept
    expert.eval()
    print(torch.equal(expert(x), expert(x)))               # eval: no dropout, same output every time
    expert.train()
    print((expert(x) == 0).float().mean().item() > 0)      # train: dropout zeroes some values
