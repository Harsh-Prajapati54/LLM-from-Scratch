# Amazon Ergo (1.1T MoE) — Learn-by-Building Plan

**Goal:** understand every mechanism inside Amazon Ergo by writing a *tiny, runnable* version of it
myself. Not training it, not running the real weights: building the architecture piece by piece
until I can explain each line.

**Rule:** no copying. For each component: read the source, close it, write my version, then test it.

---

## 1. Ergo at a glance (what I'm rebuilding)

| Property | Value | What it means for my code |
|---|---|---|
| Total / active params | ~1.1T / ~55B per token | Sparse **Mixture-of-Experts** (MoE) |
| Layers | 64 = 1 dense + 63 MoE | First block uses a normal FFN, the rest use MoE |
| Hidden size (d_model) | 8192 | |
| Attention | **GQA**: 64 query heads, 8 KV heads, head_dim 128 | Grouped-Query Attention |
| QK-norm | Yes | Normalize q and k per head before the dot product |
| Attention pattern | 48 local **sliding-window (512)** layers + 16 **global NoPE** layers (every 4th layer) | Hybrid local/global attention; global layers use *no* positional encoding |
| Routed experts | 256, top-8 per token, intermediate 4096 | Fine-grained experts |
| Shared expert | 1, intermediate 8192 | Always active for every token |
| Dense first layer | intermediate 32768 | |
| Expert activation | **ReLU²**, non-gated (not SwiGLU) | `relu(x) ** 2` |
| Router | **sigmoid top-k with bias**, routed scaling 2.828 (= √8) | DeepSeek-V3-style routing |
| Context / max output | 1M tokens / 128K tokens | Why SWA + few global layers matters |
| Native precision | MXFP4 (MXFP8 variant also published) | Microscaling block formats |

> ⚠️ Most of these numbers come from the HF `config.json` as quoted by vLLM/SGLang pages and blogs.
> **Phase 0 step 1 is to open the real `config.json` and correct this table.** Things to confirm:
> RoPE on the local layers (theta?), vocab size, tied embeddings, norm type, and how the router bias is used.

### Sanity check: these numbers really add up to 1.1T and 55B
(Do this yourself in `param_count.py`, then compare.)
- Attention per layer: Q + O = 2 × 8192 × 8192, K + V = 2 × 8192 × 1024 → ~151M × 64 layers ≈ **9.7B**
- One routed expert (non-gated = 2 matrices): 2 × 8192 × 4096 ≈ 67M → × 256 × 63 layers ≈ **1.08T**
- Shared expert: 2 × 8192 × 8192 ≈ 134M × 63 ≈ **8.5B**
- Dense layer FFN: 2 × 8192 × 32768 ≈ **0.5B**
- **Total ≈ 1.1T** ✅. **Active** = attention + 8 experts × 63 + shared + dense + embeddings ≈ **~55B** ✅

### Why a 1M context is affordable: KV cache math
Only the 16 global layers cache all tokens (the SWA layers keep just 512):
`16 layers × 8 KV heads × 128 dim × 2 (K,V) × 2 bytes × 1M tokens ≈ 64 GiB`.
With full attention in all 64 layers it would be ~256 GiB. **This is the main idea behind the hybrid design.**

---

## 2. What I already have vs. what's new

| Already built in `src/` (GPT-2 style, Raschka book) | Ergo replacement I need to learn |
|---|---|
| `LayerNormalization` ([src/model.py](../src/model.py)) | **RMSNorm** (+ QK-norm) |
| Learned absolute positional embedding | **RoPE** on local layers, **NoPE** on global layers |
| `Attention_Mechanism`, MHA ([src/attention_mech.py](../src/attention_mech.py)) | **GQA** + **sliding-window** mask + **KV cache** |
| `FeedForward` with GELU | **ReLU²** FFN, **MoE** layer (router + 256 experts + shared expert) |
| `TransformerBlock` | Two block types: dense block and MoE block, local vs. global attention |
| `generate_text` ([src/utils.py](../src/utils.py)) | Generation with a **mixed KV cache** (ring buffer for SWA + full cache for global) |

---

## 3. Learning roadmap (in order)

Each phase has: **Learn**, **Read from**, **Build** (file I'll write), **Done when** (my own check).

### Phase 0: Read the primary sources (½ day)
- **Learn:** what Ergo actually is, according to its own files.
- **Read from:**
  - HF config: https://huggingface.co/Amazon-FMR/Ergo/blob/main/config.json (map every key to a concept)
  - The model's implementation in **vLLM** (recipe: https://recipes.vllm.ai/Amazon-FMR/Ergo) and **SGLang**
    (https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo). Find the model file in their GitHub repos (search "ergo").
    This is the closest thing to the real forward pass.
  - Sebastian Raschka, *"The Big LLM Architecture Comparison"* (blog), to see how Ergo relates to DeepSeek-V3, Gemma 3, Llama 4 and Qwen3.
- **Build:** `notes/config_annotated.md`: every config key → one-line explanation.
- **Done when:** I can draw one Ergo block from memory.

### Phase 1: Modern block basics (1 day)
- **Learn:** RMSNorm vs. LayerNorm, pre-norm residuals, bias-free linear layers.
- **Read from:** RMSNorm paper (Zhang & Sennrich 2019, arXiv:1910.07467). Raschka's
  `LLMs-from-scratch` repo, bonus folder *"Converting GPT to Llama"* (ch05).
- **Build:** `norms.py` → `RMSNorm`.
- **Done when:** my output matches `torch.nn.RMSNorm` to within 1e-6.

### Phase 2: Positional information: RoPE and NoPE (1–2 days)
- **Learn:** rotary embeddings (rotate q/k pairs by position-dependent angles); why relative
  position falls out of the dot product; NoPE = causal mask alone gives implicit position;
  why Ergo uses RoPE locally and NoPE globally (long-context extrapolation).
- **Read from:** RoFormer (Su et al., arXiv:2104.09864). EleutherAI blog *"Rotary Embeddings: A Relative Revolution"*.
  NoPE: Kazemnejad et al. 2023 (arXiv:2305.19466). Llama 4 "iRoPE" (interleaved NoPE layers) for the same idea in another model.
- **Build:** `rope.py` → `precompute_freqs(head_dim, max_len, theta)` and `apply_rope(q, k, positions)`.
- **Done when:** test that `dot(rope(q, m), rope(k, n))` depends only on `m − n`.

### Phase 3: Attention: GQA, QK-norm, sliding window (2–3 days)
- **Learn:**
  1. **GQA**: 64 query heads share 8 KV heads (groups of 8), `repeat_interleave` of K/V, and why this shrinks the KV cache 8×.
  2. **QK-norm**: RMSNorm on q and k per head, which keeps attention logits from blowing up.
  3. **Sliding-window attention**: causal mask that also blocks tokens more than W back.
  4. **Global layer**: plain causal attention, no RoPE.
- **Read from:** GQA (Ainslie et al., arXiv:2305.13245). QK-norm (ViT-22B, arXiv:2302.05442; also OLMo 2).
  SWA: Mistral 7B (arXiv:2310.06825), Longformer (arXiv:2004.05150), Gemma 3 report (5:1 local:global).
  Raschka repo bonus folders on **GQA**, **SWA**, **KV cache** (ch04), plus *Gemma 3 from scratch* (ch05).
- **Build:** `attention.py` → `GroupedQueryAttention(cfg, layer_type="local"|"global")`.
  Start by modifying my own `Attention_Mechanism`.
- **Done when:**
  - with `n_kv_heads == n_heads` the output equals my old MHA
  - visualize the mask for W=4, T=10 (a band below the diagonal)
  - compare against `F.scaled_dot_product_attention` with the same mask

### Phase 4: Feed-forward variants (½ day)
- **Learn:** GELU (have it) → **ReLU²** (Primer) and why it's cheap and sparse; contrast with SwiGLU
  (3 matrices, gated), which Ergo deliberately does *not* use.
- **Read from:** Primer (So et al., arXiv:2109.08668). GLU Variants (Shazeer, arXiv:2002.05202).
- **Build:** `ffn.py` → `ReLU2FFN(d_model, d_ff)`, used for the dense layer, the experts and the shared expert.
- **Done when:** param count = `2 × d_model × d_ff` (no bias).

### Phase 5: Mixture-of-Experts, the heart of Ergo (4–5 days)
- **Learn, in this order:**
  1. Classic sparse MoE: router → softmax → top-k → weighted sum of expert outputs.
  2. Switch/GShard: capacity, token dropping, auxiliary load-balancing loss.
  3. **Fine-grained experts + shared expert** (DeepSeekMoE): many small experts, plus one always-on expert for common knowledge.
  4. **Sigmoid router + bias** (DeepSeek-V3): sigmoid scores; a per-expert bias added *only for choosing* top-k
     (aux-loss-free load balancing, bias nudged up/down by load); weights normalized over the chosen k;
     **routed scaling factor** (2.828) multiplies the routed output.
  5. Dispatch efficiency: naive Python loop over experts → sort tokens by expert / grouped matmul (MegaBlocks idea).
- **Read from:** Shazeer et al. 2017 (arXiv:1701.06538). Switch Transformer (arXiv:2101.03961).
  DeepSeekMoE (arXiv:2401.06066). DeepSeek-V3 report (arXiv:2412.19437), sections on routing.
  Aux-loss-free balancing (Wang et al., arXiv:2408.15664). MegaBlocks (arXiv:2211.15841).
  Raschka repo bonus **MoE** folder (ch04) and *Qwen3 MoE from scratch* (ch05).
- **Build:** `moe.py` → `Router` (sigmoid, bias, top-k, normalize, scale), `MoELayer`
  (n_experts × `ReLU2FFN` + shared expert), plus a `load_stats()` that returns tokens per expert.
- **Done when:**
  - loop version and vectorized version give identical outputs
  - with 1 expert and top-1 it reduces to a plain FFN
  - I can plot the tokens-per-expert histogram on a random batch

### Phase 6: Assemble the tiny Ergo (2 days)
- **Build:**
  - `config.py`: `ErgoConfig` dataclass with two presets:
    - `ERGO_FULL`: real numbers (64 layers, 8192, 256 experts…)
    - `ERGO_TINY`: e.g. 8 layers, d_model 256, 8 heads / 2 KV heads, 16 experts top-2, window 64, global every 4th
  - `block.py`: `ErgoBlock(cfg, layer_idx)` picks local vs. global attention and dense vs. MoE FFN from `layer_idx`
  - `model.py`: `ErgoModel`: embedding → blocks → final RMSNorm → LM head
  - `param_count.py`: total vs. active parameters
- **Key trick:** build `ERGO_FULL` on `torch.device("meta")`. That gives full-size shapes with zero memory,
  so I can count the real 1.1T without a GPU.
- **Done when:** the meta-device count gives ≈1.1T total / ≈55B active, and `ERGO_TINY` runs forward on CPU with correct output shape.

### Phase 7: Inference mechanics (2 days)
- **Learn:** KV caching; **ring-buffer cache** for SWA layers (keep the last 512 only) vs. growing cache for global layers;
  prefill vs. decode; why MoE decode is memory-bandwidth bound.
- **Read from:** Raschka repo **KV cache** bonus (ch04). vLLM PagedAttention paper (arXiv:2309.06180), concepts only.
- **Build:** `kv_cache.py`; extend my `generate_text` to use it.
- **Done when:** cached generation gives exactly the same tokens as uncached generation, and I can
  compute the 64 GiB @ 1M figure from `ERGO_FULL` in code.

### Phase 8: Scale and precision, understand only (1–2 days)
- **Learn:**
  - **MXFP4/MXFP8**: blocks of 32 values share one 8-bit power-of-two scale; FP4 = E2M1.
    1.1T × ~4.25 bits ≈ ~585 GB of weights, which is why it needs a multi-GPU node.
  - **Expert parallelism** (experts spread across GPUs, all-to-all token exchange) vs. tensor parallelism.
- **Read from:** OCP Microscaling spec / *"Microscaling Data Formats for Deep Learning"* (arXiv:2310.10537).
  Switch/GShard sections on expert parallelism. The vLLM/SGLang Ergo deployment pages (what TP/EP sizes they use and why).
- **Build (optional):** `quant_mx.py`: quantize/dequantize a tensor to MXFP4 and measure the error.
- **Done when:** I can explain why Ergo is "1.1T but runs like 55B" and why it still needs ~600 GB of memory.

### Phase 9 (optional): Watch it learn
- Train `ERGO_TINY` for a few hundred steps on my existing `Data/` with my `Trainer`.
- Log expert load, router bias drift, and loss vs. a same-active-params dense GPT. Look for expert specialization.

---

## 4. Folder layout (files I will write myself)

```text
ergo/
├── PLAN.md              ← this file
├── notes/               ← my explanations, diagrams, config annotations
├── config.py            ← ErgoConfig, ERGO_FULL, ERGO_TINY            (Phase 6)
├── norms.py             ← RMSNorm                                      (Phase 1)
├── rope.py              ← RoPE                                         (Phase 2)
├── attention.py         ← GQA + QK-norm + SWA/global                   (Phase 3)
├── ffn.py               ← ReLU² FFN                                    (Phase 4)
├── moe.py               ← Router + MoELayer + shared expert            (Phase 5)
├── block.py             ← ErgoBlock                                    (Phase 6)
├── model.py             ← ErgoModel                                    (Phase 6)
├── param_count.py       ← total vs. active params, meta device         (Phase 6)
├── kv_cache.py          ← ring-buffer + global KV cache                (Phase 7)
├── quant_mx.py          ← MXFP4 toy (optional)                         (Phase 8)
└── tests/               ← one test file per component ("Done when" checks)
```

## 5. Progress checklist
- [ ] Phase 0: config annotated, block drawn from memory
- [ ] Phase 1: RMSNorm
- [ ] Phase 2: RoPE (+ relative-position test), NoPE understood
- [ ] Phase 3: GQA + QK-norm + sliding window + global
- [ ] Phase 4: ReLU² FFN
- [ ] Phase 5: Router + MoE + shared expert (loop & vectorized)
- [ ] Phase 6: tiny Ergo runs; full Ergo counted on meta device (1.1T / 55B)
- [ ] Phase 7: KV cache matches uncached generation
- [ ] Phase 8: MX formats + parallelism explained in my notes
- [ ] Phase 9: (optional) tiny training run

**Estimated total:** ~3 weeks at a steady pace.
