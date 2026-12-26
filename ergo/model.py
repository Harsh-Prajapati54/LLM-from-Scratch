"""
    The full Ergo model

    tokens -> embedding -> 64 x ErgoBlock -> final RMSNorm -> linear output layer -> logits

    ErgoBlock (the orange box in the diagram):
        x = x + gate_1 * PostNorm1( Attention( PreNorm1(x) ) )     local (RoPE, window) or global (NoPE)
        x = x + gate_2 * PostNorm2( FFN or MoE( PreNorm2(x) ) )   block 1 dense, blocks 2-64 MoE
"""
import torch
import torch.nn as nn

from config import config
from NORM import RMSNorm
from attention import GroupedQueryAttention
from mixture_of_expert import Expert, MoE


class ErgoBlock(nn.Module):
    """
    x: (B, T, hidden_size) -> same shape
    layer_idx decides the kind of block: local or global attention, dense FFN or MoE
    """
    def __init__(self, config, layer_idx):
        super().__init__()
        H, eps = config.hidden_size, config.rms_norm_eps

        # 3 local layers, then 1 global: layers 4, 8, 12, ... (counting from 1) are global
        self.is_global = (layer_idx + 1) % config.global_attention_every_n_layers == 0
        # the first num_dense_blocks blocks use one big dense FFN, the rest use MoE
        self.is_moe = layer_idx >= config.num_dense_blocks

        # attention half
        self.pre_attn_norm = RMSNorm(H, eps=eps)
        self.attention = GroupedQueryAttention(config, is_global=self.is_global)
        self.post_attn_norm = RMSNorm(H, eps=eps)

        # feed-forward half
        self.pre_ffn_norm = RMSNorm(H, eps=eps)
        if self.is_moe:
            self.ffn = MoE(config)
        else:
            self.ffn = Expert(config, config.first_dense_intermediate_size)
        self.post_ffn_norm = RMSNorm(H, eps=eps)

        # learned residual gates ("gated blend"): one number per channel, starts at 1 = a plain residual
        self.attn_gate = nn.Parameter(torch.ones(H))
        self.ffn_gate = nn.Parameter(torch.ones(H))

    def forward(self, x):
        x = x + self.attn_gate * self.post_attn_norm(self.attention(self.pre_attn_norm(x)))
        x = x + self.ffn_gate * self.post_ffn_norm(self.ffn(self.pre_ffn_norm(x)))
        return x


class Ergo(nn.Module):
    """
    token ids (B, T) -> logits (B, T, vocab_size)
    """
    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList([ErgoBlock(config, i) for i in range(config.num_hidden_layers)])
        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # not tied to the embedding ("tie_word_embeddings": false)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, token_ids):
        x = self.token_embedding(token_ids)          # (B, T, hidden_size)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))      # (B, T, vocab_size)

    def update_bias(self):
        """Call after optimizer.step(): balances the experts in every MoE block"""
        for block in self.blocks:
            if block.is_moe:
                block.ffn.update_bias()


def parameter_counts(model, config):
    """total parameters, and active parameters (what one token actually uses)"""
    count = lambda m: sum(p.numel() for p in m.parameters())
    total = count(model)
    unused = 0
    for block in model.blocks:
        if block.is_moe:
            one_expert = count(block.ffn.experts[0])
            unused += (config.num_experts - config.num_experts_per_token) * one_expert
    return total, total - unused


if __name__ == "__main__":
    import torch.nn.functional as F

    # tiny Ergo: same code, small numbers, runs on a CPU
    class tiny_config(config):
        vocab_size = 100
        hidden_size = 64
        num_hidden_layers = 4                # layers 1-3 local, layer 4 global
        num_attention_heads = 4
        num_key_value_heads = 2
        head_dim = 16                        # 4 heads * 16 = 64
        local_attention_window = 4
        context_length = 32
        first_dense_intermediate_size = 128
        intermediate_size = 32
        shared_intermediate_size = 48
        num_experts = 8
        num_experts_per_token = 2

    torch.manual_seed(0)
    model = Ergo(tiny_config)
    model.eval()
    tokens = torch.randint(0, 100, (2, 16))

    # the blocks it built
    print([("global" if b.is_global else "local") + "+" + ("MoE" if b.is_moe else "dense") for b in model.blocks])

    # 1. shape
    logits = model(tokens)
    print(logits.shape == (2, 16, 100))

    # 2. causal: changing the last token must not change any earlier prediction
    changed = tokens.clone()
    changed[:, -1] = (changed[:, -1] + 1) % 100
    print(torch.allclose(model(changed)[:, :-1], logits[:, :-1], atol=1e-6))

    # 3. sliding window: in a local layer, token 0 is invisible to positions >= window
    attn = model.blocks[0].attention
    x = torch.randn(1, 10, 64)
    x2 = x.clone()
    x2[:, 0] += 1.0
    print(torch.allclose(attn(x)[:, 4:], attn(x2)[:, 4:], atol=1e-6))
    print(not torch.allclose(attn(x)[:, :4], attn(x2)[:, :4]))      # ...but positions 0-3 do see it

    # 4. training step: loss goes backward into the embedding, the gates and the router
    model.train()
    loss = F.cross_entropy(model(tokens[:, :-1]).reshape(-1, 100), tokens[:, 1:].reshape(-1))
    loss.backward()
    print(model.token_embedding.weight.grad is not None and model.blocks[1].ffn_gate.grad is not None
          and model.blocks[1].ffn.router.gate.weight.grad is not None)

    # 5. update_bias changes the MoE biases after a training step
    before = model.blocks[1].ffn.router.expert_bias.clone()
    model.update_bias()
    print(not torch.equal(before, model.blocks[1].ffn.router.expert_bias))

    total, active = parameter_counts(model, tiny_config)
    print(f"tiny Ergo: {total:,} parameters, {active:,} active per token")
