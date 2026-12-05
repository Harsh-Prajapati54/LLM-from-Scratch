# In this file there are  the diffrent type of the Normailzation functioons are there 
import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """ 
        y_i = ( x_i / RMS(x) ) · γ_i

        RMS(x) = sqrt( (1/n) · Σ x_j² + ε )
        
    """
    def __init__(self,dim,eps = 1e-6):
        super().__init__()
        self.eps = eps
        self.weights = nn.Parameter(torch.ones(dim))
        
    def forward(self,x):
        sq = x.pow(2).mean(dim = -1,keepdim = True)
        rms = torch.sqrt(sq + self.eps)
        y_i = x / rms
        return y_i * self.weights



class LayerNorm(nn.Module):
    """
    y_i = ( (x_i − μ) / sqrt(σ² + ε) ) · γ_i + β_i
    μ  = (1/n) · Σ x_j                 ← mean
    σ² = (1/n) · Σ (x_j − μ)²          ← variance
    Args:
        nn (_type_): _description_
    """
    def __init__(self,dim,eps = 1e-6):
        super().__init__()
        self.eps = eps
        self.weights = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
    
    def forward(self,x):
        mean = x.mean(dim = -1,keepdim = True)
        var = ((x - mean).pow(2)).mean(dim = -1,keepdim = True)
        y_i = (x - mean)/torch.sqrt(var + self.eps)
        
        return y_i * self.weights + self.bias



if __name__  == "__main__":
    x = torch.randn(2, 10, 512) * 5      # big random values
    # norm = RMSNorm(512)
    # y = norm(x)
    # print(y.shape)                                   # 1. same shape as input? (2, 10, 512)
    # print(y.pow(2).mean(-1).sqrt()[0, :3])           # 2. RMS ≈ 1 per token?
    # print(torch.allclose(y, nn.RMSNorm(512, eps=1e-6)(x), atol=1e-5))  # 3. matches PyTorch's own?      

    print(x)
    ln = LayerNorm(512)
    y = ln(x)
    print(y.mean(-1)[0, :3])                      # about 0
    print(y.std(-1, unbiased=False)[0, :3])       # about 1
    print(torch.allclose(y, nn.LayerNorm(512, eps=1e-6)(x), atol=1e-5))   # True