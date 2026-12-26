"""

    in this file i have implemented the mixture of expert

"""
from config import config
import torch
import torch.nn as nn
import torch.nn.functional as F
from Activation import ReLU2
from NORM import RMSNorm

# Expert - a single network

class Expert(nn.Module):
    """
        One expert: Linear -> ReLU² -> Linear -> (Output RMSNorm) -> Dropout

    x: (..., hidden_size) -> y: same shape
    intermediate_size: middle layer size; defaults to config.intermediate_size (a routed expert)
    """
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        if intermediate_size is None:
            intermediate_size = config.intermediate_size

        layers = [
            nn.Linear(config.hidden_size, intermediate_size, bias=False),
            ReLU2(),
            nn.Linear(intermediate_size, config.hidden_size, bias=False),
        ]
        if config.moe_expert_output_rms_norm:
            layers.append(RMSNorm(config.hidden_size, eps=config.rms_norm_eps))
        layers.append(nn.Dropout(config.dropout))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# Router - picks k experts for each token and how much each one counts

class Router(nn.Module):
    """
        Sigmoid top-k router with a balancing bias (DeepSeek-V3 style)

    x: (B, T, hidden_size) -> weights (B, T, k), idx (B, T, k)
    """
    def __init__(self, config):
        super().__init__()
        self.k = config.num_experts_per_token
        self.num_experts = config.num_experts
        self.scaling_factor = config.moe_routed_scaling_factor
        self.bias_update_speed = config.bias_updates_speed      # gamma
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        # balancing bias: only used to choose experts, changed by update_bias, never by gradients
        self.register_buffer("expert_bias", torch.zeros(config.num_experts))
        # tokens each expert received since the last update_bias (a running count, not saved with the model)
        self.register_buffer("tokens_per_expert", torch.zeros(config.num_experts), persistent=False)

    def forward(self, x):
        scores = torch.sigmoid(self.gate(x))                 # (B, T, N) each expert scored 0 to 1
        choice = scores + self.expert_bias                   # (B, T, N) bias only affects who is chosen
        idx = choice.topk(self.k, dim=-1).indices            # (B, T, k) which experts
        picked = torch.gather(scores, -1, idx)               # (B, T, k) their scores, without the bias
        weights = picked / picked.sum(dim=-1, keepdim=True)  # each token's weights add up to 1
        weights = weights * self.scaling_factor              # then scale by lambda

        # count each expert's load, only while training
        if self.training:
            with torch.no_grad():
                self.tokens_per_expert += torch.bincount(idx.flatten(), minlength=self.num_experts)
        return weights, idx

    @torch.no_grad()
    def update_bias(self):
        """
            Call after optimizer.step(): busy experts get -gamma, quiet ones +gamma, average ones 0
        """
        load = self.tokens_per_expert
        if load.sum() == 0:
            return                                           # no training tokens seen since the last update
        average = load.mean()
        self.expert_bias += self.bias_update_speed * torch.sign(average - load)
        self.tokens_per_expert.zero_()                       # start counting again for the next step


# MoE - one shared expert for every token, plus routed experts chosen by the router

class MoE(nn.Module):
    """
        y = shared_expert(x) + sum over the chosen experts of weight * expert(x)

    x: (B, T, hidden_size) -> y: same shape
    """
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts

        # always on: holds the common knowledge every token needs
        self.shared_expert = Expert(config, config.shared_intermediate_size)

        # the specialists; nn.ModuleList so PyTorch registers and trains all of them
        self.experts = nn.ModuleList([Expert(config) for _ in range(config.num_experts)])

        # decides which k experts each token goes to, and their weights
        self.router = Router(config)

    def forward(self, x):
        B, T, H = x.shape
        x_flat = x.reshape(B * T, H)                         # (n_tokens, H) one row per token

        # 1. shared expert: every token, always
        shared_out = self.shared_expert(x_flat)             # (n_tokens, H)

        # 2. router: which k experts each token goes to, and their weights
        weights, idx = self.router(x_flat)                  # (n_tokens, k) each

        # 3. routed experts: each one runs only on the tokens that chose it
        routed_out = torch.zeros_like(x_flat)               # (n_tokens, H) starts empty
        for e, expert in enumerate(self.experts):
            token_ids, slot = torch.where(idx == e)          # which tokens chose e, and in which of their k slots
            if token_ids.numel() == 0:
                continue                                     # nobody chose this expert: skip it
            out = expert(x_flat[token_ids])                  # (n_e, H) full token vectors in, full vectors out
            w = weights[token_ids, slot].unsqueeze(-1)       # (n_e, 1) each token's weight for this expert
            routed_out.index_add_(0, token_ids, out * w)     # add into those tokens' rows

        # 4. add both parts, back to (B, T, H)
        return (shared_out + routed_out).reshape(B, T, H)

    def update_bias(self):
        self.router.update_bias()


if __name__ == "__main__":
    # small sizes so the checks run fast; the real config uses the same code
    class small_config(config):
        hidden_size = 64
        intermediate_size = 32
        num_experts = 8
        num_experts_per_token = 2
        shared_intermediate_size = 48

    x = torch.randn(2, 10, 64)

    # Expert
    expert = Expert(small_config)
    print(expert(x).shape == x.shape)                      # shape is kept
    expert.eval()
    print(torch.equal(expert(x), expert(x)))               # eval: no dropout, same output every time
    expert.train()
    print((expert(x) == 0).float().mean().item() > 0)      # train: dropout zeroes some values

    # Router
    router = Router(small_config)
    weights, idx = router(x)
    lam = small_config.moe_routed_scaling_factor
    print(weights.shape == idx.shape == (2, 10, 2))                                # 1. shapes
    print(torch.allclose(weights.sum(-1), torch.full((2, 10), lam)))              # 2. weights add up to lambda
    print(all(p is not router.expert_bias for p in router.parameters()))          # 3. bias is not trained
    router.expert_bias[5] = 100.0
    print((router(x)[1] == 5).any(-1).all().item())                               # 4. busy sign forces expert 5

    # MoE (parts only, forward comes in block 4)
    moe = MoE(small_config)
    count = lambda m: sum(p.numel() for p in m.parameters())
    print(len(moe.experts) == small_config.num_experts)                           # 1. one Expert per routed expert
    print(moe.shared_expert.network[0].out_features == 48)                        # 2. shared expert uses the bigger size
    print(count(moe) == count(moe.shared_expert) + count(moe.experts) + count(moe.router))  # 3. every part is registered

    # MoE forward
    moe.eval()                                                                    # no dropout, so results are exact
    y = moe(x)
    print(y.shape == x.shape)                                                     # 4. shape is kept

    # 5. same answer as the slow way: one token at a time, one chosen expert at a time
    weights, idx = moe.router(x)
    slow = torch.zeros_like(x)
    for b in range(2):
        for t in range(10):
            slow[b, t] = moe.shared_expert(x[b, t])
            for j in range(small_config.num_experts_per_token):
                slow[b, t] += weights[b, t, j] * moe.experts[idx[b, t, j]](x[b, t])
    print(torch.allclose(y, slow, atol=1e-5))                                     # float32 rounding is ~1e-6

    # 6. gradients reach the router and the chosen experts
    moe.zero_grad()
    moe(x).sum().backward()
    print(moe.router.gate.weight.grad is not None and moe.shared_expert.network[0].weight.grad is not None)

    # update_bias
    moe.router.tokens_per_expert.zero_()
    moe.eval()
    moe(x)
    print(moe.router.tokens_per_expert.sum().item() == 0)                         # 7. eval: nothing is counted

    moe.train()
    moe(x)
    load = moe.router.tokens_per_expert.clone()
    print(load.sum().item() == 2 * 10 * small_config.num_experts_per_token)       # 8. train: every choice is counted (20 tokens x k)

    before = moe.router.expert_bias.clone()
    moe.update_bias()
    step = moe.router.expert_bias - before
    gamma = small_config.bias_updates_speed
    print(torch.allclose(step, gamma * torch.sign(load.mean() - load)))          # 9. busy -gamma, quiet +gamma, average 0
    print(moe.router.tokens_per_expert.sum().item() == 0)                         # 10. counts reset for the next step

