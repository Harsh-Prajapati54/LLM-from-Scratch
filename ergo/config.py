"""
    Configuration for the ergo model

"""

class config:
    # ---------------- Model ----------------
    vocab_size: int = 262144
    hidden_size: int = 8192                    # size of each token vector, used everywhere
    num_hidden_layers: int = 64                # number of transformer blocks
    num_dense_blocks: int = 1                  # the first block uses a dense FFN, the rest use MoE
    context_length: int = 1048576                 # sequence length used for training and tests
    max_position_embeddings: int = 1048576     # longest context the full model supports (1M tokens)

    # ---------------- Attention ----------------
    num_attention_heads: int = 64              # query heads
    num_key_value_heads: int = 8               # K/V heads (GQA): each one is shared by 64 / 8 = 8 query heads
    head_dim: int = 128                        # size of each head; 64 heads * 128 = 8192
    qkv_bias: bool = False                     # no bias on the Q, K, V projections
    attention_dropout: float = 0.0             # large pretrained models use no dropout in attention
    local_attention_window: int = 512          # local layers only look back this many tokens
    global_attention_every_n_layers: int = 4   # every 4th layer is global (sees the whole context)

    # ---------------- RoPE ----------------
    rope_theta: float = 1000000.0              # RoPE base frequency (used on local layers)

    # ---------------- Normalization ----------------
    rms_norm_eps: float = 1e-12                # small number in RMSNorm to avoid dividing by zero

    # ---------------- Feed forward ----------------
    first_dense_intermediate_size: int = 32768 # hidden size of the dense FFN in the first block
    intermediate_size: int = 4096              # hidden size of each routed expert's FFN
    shared_intermediate_size: int = 8192       # hidden size of the shared expert's FFN (bigger)

    # ---------------- Mixture of experts ----------------
    num_experts: int = 256
    num_experts_per_token: int = 8
    moe_routing_method: str = "sigmoid_topk"
    moe_routed_scaling_factor: float = 2.8284271247461903
    bias_updates_speed: float = 0.001
    moe_expert_output_rms_norm: bool = True    # each FFN ends with an RMSNorm ("Output RMSNorm" in the diagram)

    # ---------------- Dropout ----------------
    dropout: float = 0.1                       # chance of zeroing each value during training; 0.0 turns it off
