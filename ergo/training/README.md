# Ergo training tools

These scripts pre-tokenize FineWeb and train a small Ergo on it. The model code they train is in [`ergo/`](..); this folder holds only the tools around it.

The small Ergo uses the same code as the full 1.1 T model, with smaller numbers: 252.8 M parameters, 131.4 M of them used per token (top 4 of 32 experts).

## Files

| File | What it does |
|---|---|
| [`prepare_data.py`](prepare_data.py) | Downloads FineWeb `sample-10BT` one Parquet file at a time and tokenizes it with [gigatoken](https://github.com/marcelroed/gigatoken) (GPT-2 BPE, in Rust, on every CPU core). Writes `uint16` shards of 100 M tokens, with `<\|endoftext\|>` before every document. The first shard is the validation set. Only one Parquet file is on disk at a time. |
| [`dataloader.py`](dataloader.py) | Memory-maps the shards, so tokens are read from disk as needed. Each sample is 1,025 consecutive tokens, split into an input and a target shifted by one; a sample never crosses two shards. `ResumableSampler` shuffles from the seed and epoch, can start partway through an epoch, and splits the data between GPUs. |
| [`tiny_config.py`](tiny_config.py) | All settings in one place: model sizes, optimizer and schedule, evaluation, checkpoints, and batch size. |
| [`train.py`](train.py) | The training loop. See below. |

`train.py` also uses [`ergo/ddp.py`](../ddp.py) for multi-GPU training.

### What `train.py` does

- **Optimizer:** AdamW, with weight decay on the weight matrices only. RMSNorm weights and the residual gates get none, so the gates aren't pulled toward 0.
- **Schedule:** linear warmup for 2,000 steps, then cosine decay to `max_steps`.
- **Mixed precision:** fp16 autocast with a gradient scaler (the T4 has no bf16). Gradients are clipped to norm 1.0 on every step.
- **MoE balancing:** after every optimizer step it calls `update_bias()`, which nudges each router's expert bias toward equal load. With several GPUs, the token counts are added up across GPUs first, so every GPU keeps the same bias.
- **Checkpoints:** model, optimizer, scaler, step, history and RNG state, written atomically every 1,000 steps. A resumed run skips the batches already trained and ends with the same weights as a run that never stopped.
- **Time limit:** saves and stops after 11.5 hours, before a 12-hour Kaggle session ends. With several GPUs, GPU 0 decides, so all of them stop on the same step.
- **Multi-GPU:** runs under `torchrun` with `DistributedDataParallel`. Plain `python train.py` runs on one GPU or the CPU.

## How to run

The scripts import the model files by name, so `ergo/` must be on the Python path:

```bash
pip install torch numpy gigatoken huggingface_hub
cd ergo/training
export PYTHONPATH=..                  # model files and ddp.py are in ergo/

python prepare_data.py                # once: 5 B tokens into fineweb/ (~10 GB)
torchrun --standalone --nproc_per_node=2 train.py    # 2 GPUs
python train.py                       # 1 GPU or the CPU
```

To continue a run, set `resume_from` in `tiny_config.py` to a checkpoint, or leave it as `None` to pick up `checkpoints/ergo_tiny.pt` if it exists.

## Training on Kaggle (2 × T4)

On Kaggle, copy every `.py` file from `ergo/` and `ergo/training/` into `/kaggle/working`. With everything in one folder, `PYTHONPATH` isn't needed.

| Item | Value |
|---|---|
| Data preparation | 5 B tokens, 50 shards, about 3 minutes |
| Batch | 4 × 1,024 tokens per GPU, 8,192 per step. Each sequence needs about 1.7 GB of activations, so 8 runs out of memory on a 16 GB T4. |
| Speed | about 1.22 s per step |
| Session | up to 12 hours; `train.py` saves and stops at 11.5 |
| Checkpoint | about 2.8 GB |

Run training with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which reduces memory lost to fragmentation. To continue in a new session, attach the previous session's output and point `resume_from` at its `checkpoints/ergo_tiny.pt`.

### Progress

| Session | Steps | Tokens | Train loss | Val loss |
|---|---|---|---|---|
| 1 | 0 → 33,803 | 0.28 B | 3.966 | 3.914 |

The loss at step 0 was 10.68, close to ln(50,257) ≈ 10.8 for an untrained model.
