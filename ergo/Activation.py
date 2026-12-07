"""
    this file contain the activation functions needed in transformer 

"""
import torch
import torch.nn as nn

class ReLU(nn.Module):
    """
        This is the ReLU activation function

    Args:
        y = max(0, x)
    """
    def __init__(self):
        super().__init__()
        
        
    def forward(self,x):
        return  torch.where(x > 0, x, torch.zeros_like(x))
    
class ReLU2(nn.Module):
    """

    y = max(0, x)²    x: (..., dim) → y: same shape
    Ergo's expert activation (non-gated)
    
    """
    def __init__(self):
        super().__init__()
        self.relu = ReLU()
    
    def forward(self,x):
        return self.relu(x) ** 2

if __name__ == "__main__":
    x = torch.randn(2,10,512)
    y = ReLU()(x)
    print((y >= 0).all())                       # no negatives left
    print(torch.equal(y[x > 0], x[x > 0]))      # positives pass through unchanged
    print(torch.equal(y[x <= 0], torch.zeros_like(y[x <= 0])))  # the rest are 0
    print(torch.allclose(y, torch.relu(x)))     # matches PyTorch
    print(torch.allclose(ReLU2()(x), torch.relu(x) ** 2))
    print((ReLU2()(x)[x <= 0] == 0).all())   # negatives are exactly 0