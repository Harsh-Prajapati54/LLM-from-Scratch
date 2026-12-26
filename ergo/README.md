# Ergo from scratch

A from-scratch PyTorch implementation of the architecture of **Amazon's Ergo**, a 1.1-trillion-parameter Mixture-of-Experts language model that uses about 55 billion parameters per token.

I built it one block at a time to understand how a modern frontier-scale LLM is put together: grouped-query attention, a hybrid local/global attention pattern, RoPE and NoPE, and DeepSeek-style MoE routing with auxiliary-loss-free load balancing.

> **Scope:** this is an architecture study, not a trained model. There are no pretrained weights, and a few details are inferred (see [What is inferred](#what-is-inferred)).

![Ergo architecture diagram](../docs/architecture/ergo_architecture_light.svg)

The diagram shows the whole model, one Ergo block, grouped-query attention, the MoE layer and the inside of an expert, with tensor shapes and parameter counts. A dark version and PNG copies are in [`docs/architecture`](../docs/architecture/).

## Highlights

- **Full model in under 100 lines** of `model.py`, assembled from small modules that each have their own tests.
- **Exact size, no GPU needed:** building the real configuration on PyTorch's `meta` device gives **1.11 T total and 56.9 B active parameters** (54.8 B without the input embedding lookup), matching the published 1.1T-A55B.
- **Checked against slow reference versions:** the vectorised attention matches a hand-written softmax attention, and the MoE dispatch matches a token-by-token loop.

## Architecture

| Part | Ergo | Where |
|---|---|---|
| Blocks | 64, each = attention + feed-forward, with pre- and post-RMSNorm and learned residual gates | `model.py` |
| Attention | grouped-query: 64 query heads, 8 KV heads, head size 128, Q/K RMSNorm | `attention.py` |
| Attention pattern | 3 local blocks then 1 global, 48 local + 16 global | `model.py` |
| Local attention | sliding window of 512 tokens, RoPE (θ = 1,000,000) | `attention.py`, `RoPE.py` |
| Global attention | full causal attention, no positional encoding (NoPE) | `attention.py` |
| Feed-forward | block 1: dense ReLU² FFN, width 32,768 · blocks 2–64: MoE | `model.py` |
| MoE | 256 routed experts (width 4,096), top 8 per token, plus 1 shared expert (width 8,192) | `mixture_of_expert.py` |
| Router | sigmoid scores, top-k with a balancing bias, weights normalised and scaled by √8 ≈ 2.83 | `mixture_of_expert.py` |
| Load balancing | per-expert bias nudged by ±γ after each step, no auxiliary loss | `mixture_of_expert.py` |
| Vocabulary · width | 262,144 tokens · 8,192, untied input and output embeddings | `model.py` |

## Files

| File | Contents |
|---|---|
| [`config.py`](config.py) | every setting of the real model, grouped by part |
| [`model.py`](model.py) | `ErgoBlock`, the full `Ergo` model, parameter counting, and tests on a tiny configuration |
| [`attention.py`](attention.py) | `GroupedQueryAttention`: GQA, Q/K norm, sliding window, RoPE or NoPE |
| [`mixture_of_expert.py`](mixture_of_expert.py) | `Expert`, `Router`, `MoE` and `update_bias`, with tests |
| [`RoPE.py`](RoPE.py), [`NORM.py`](NORM.py), [`Activation.py`](Activation.py) | rotary embeddings, RMSNorm and LayerNorm, ReLU and ReLU² |
| [`MOE.md`](MOE.md), [`Attention.md`](Attention.md), [`RoPE_README.md`](RoPE_README.md) | my notes explaining the maths behind each part |
| [`PLAN.md`](PLAN.md) | the learning plan this project follows |
| [`docs/architecture`](../docs/architecture/) | the architecture diagram, light and dark, as SVG and PNG |

## Run it

Needs Python 3 and PyTorch.

```bash
cd ergo
python model.py               # builds a tiny 4-block Ergo and runs the model tests
python mixture_of_expert.py   # expert, router, MoE and load-balancing tests
```

`model.py` prints the blocks it built, then one `True` per check:

```
['local+dense', 'local+MoE', 'local+MoE', 'global+MoE']
True   output shape
True   causal: changing the last token leaves earlier predictions unchanged
True   sliding window: later positions cannot see a token outside the window
True   ...but positions inside the window can
True   a training loss reaches the embedding, the residual gates and the router
True   update_bias changes the expert biases after a training step
```

To count the parameters of the full 1.1T model without allocating any memory:

```python
import torch
from config import config
from model import Ergo, parameter_counts

with torch.device("meta"):          # shapes only, no weights in memory
    model = Ergo(config)

total, active = parameter_counts(model, config)
print(f"{total:,} total, {active:,} active per token")
# 1,105,550,925,824 total, 56,914,042,880 active per token
```

## What is inferred

The public config and architecture overviews do not specify these, so I made a reasonable choice:

1. **Residual gates.** I use one learned scale per channel, initialised to 1, so each block starts as a plain residual connection.
2. **Output RMSNorm.** The config enables it for MoE experts. I also apply it to the shared expert and to the dense FFN in block 1.
3. **Window edge.** Each local token sees itself and the 511 tokens before it.

## Not included

Training, a KV cache for generation, MXFP4 quantisation and multi-GPU expert parallelism.

## References

- Ergo model config: [Amazon-FMR/Ergo on Hugging Face](https://huggingface.co/Amazon-FMR/Ergo)
- Sebastian Raschka, [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison): the architecture overview I learned from
- DeepSeek-V3 technical report ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)) and DeepSeekMoE ([arXiv:2401.06066](https://arxiv.org/abs/2401.06066)): sigmoid routing, shared experts, bias-based load balancing
- Auxiliary-loss-free load balancing ([arXiv:2408.15664](https://arxiv.org/abs/2408.15664))
- GQA ([arXiv:2305.13245](https://arxiv.org/abs/2305.13245)), RoFormer / RoPE ([arXiv:2104.09864](https://arxiv.org/abs/2104.09864)), NoPE ([arXiv:2305.19466](https://arxiv.org/abs/2305.19466))
- Primer, the origin of ReLU² ([arXiv:2109.08668](https://arxiv.org/abs/2109.08668))

The architecture diagram was drawn for this project from the code in this folder: every size on it comes from `config.py`.
