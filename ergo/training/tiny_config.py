"""
    Settings for training a small Ergo (about 250M parameters) on Kaggle

    model_config:  the model's sizes (same code as the full 1.1T model, smaller numbers)
    train_config:  optimizer, learning-rate schedule, evaluation and checkpoints
    loader_config: where the token shards are and how batches are made

    in train.py:
        from tiny_config import model_config, train_config, loader_config
"""
from config import config


class model_config(config):
    """252.8M parameters in total, 131.4M used per token (top-4 of 32 experts)"""
    vocab_size = 50257                         # GPT-2 tokenizer, the one the FineWeb shards were made with
    hidden_size = 768
    num_hidden_layers = 12                     # block 1 dense FFN, blocks 2-12 MoE; blocks 4, 8, 12 global
    context_length = 1024                      # training sequence length
    max_position_embeddings = 1024

    # attention
    num_attention_heads = 12                   # 12 heads * 64 = 768
    num_key_value_heads = 4                    # each K/V head is shared by 3 query heads
    head_dim = 64
    local_attention_window = 256               # local layers look back 256 tokens

    # feed forward
    first_dense_intermediate_size = 3072       # 4 * hidden_size
    intermediate_size = 256                    # each routed expert
    shared_intermediate_size = 768             # the shared expert

    # mixture of experts
    num_experts = 32
    num_experts_per_token = 4

    # one pass over 5B tokens: the model never sees the same text twice, so dropout is not needed
    dropout = 0.0


class train_config:
    seed = 123
    n_epochs = 1
    # stop after this many steps (None: the whole epoch, ~305,000 steps on 2 GPUs); the lr schedule ends here
    # 200,000 steps * 2 GPUs * 4 * 1024 tokens = 1.6B tokens.
    # The first eval prints show the real s/step and the hours left: change this number then, before the long run.
    max_steps = 200_000

    # AdamW
    peak_lr = 5e-4
    initial_lr = 3e-5                          # warmup starts here
    min_lr = 1e-6                              # cosine decay ends here
    weight_decay = 0.1
    warmup_steps = 2000

    # evaluation
    eval_freq = 500                            # evaluate every 500 steps
    eval_iter = 20                             # batches used for each evaluation

    # checkpoints
    checkpoint_path = "checkpoints/ergo_tiny.pt"   # saved here (on Kaggle: inside /kaggle/working)
    checkpoint_every = 1000                    # steps between saves
    resume_from = None                         # a checkpoint to continue from; None: checkpoint_path, if it exists
    time_limit_hours = 11.5                    # save and stop before Kaggle ends the session (12 hours)


class loader_config:
    data_dir = "fineweb"                       # folder with fineweb_train_*.npy and fineweb_val_000000.npy
    # 4 * 1024 = 4,096 tokens a step on each GPU. Each sequence needs about 1.7 GB of activations
    # (measured), so 8 runs out of memory on a 16 GB T4; if 4 does too, use 2.
    batch_size = 4
    max_length = model_config.context_length
    num_workers = 2
    seed = train_config.seed                   # the shuffle order; the same seed gives the same order after resuming
