"""
    Pre-tokenize FineWeb for Ergo, with gigatoken

    FineWeb's sample-10BT folder is 15 parquet files (2.15 GB each, about 0.7B GPT-2 tokens each).
    File by file, until --tokens tokens are kept (default 5 billion):
        1. download the file from the Hugging Face Hub
        2. gigatoken reads and tokenizes the whole file in Rust, on every CPU core
        3. each document -> <|endoftext|> + its GPT-2 tokens, saved in shards of --shard-size uint16 tokens (.npy)
        4. delete the file, so only one is ever on disk
    shard 0 is the validation set, every later shard is training data

    5B tokens: about 8 files to download (~16 GB) and 50 shards of 100M tokens (~10 GB on disk)

    needs: pip install gigatoken huggingface_hub
    run it once before training:
        python prepare_data.py
        python prepare_data.py --tokens 10_000_000 --shard-size 1_000_000 --out fineweb_test   # quick test (still downloads one file)
"""
import argparse
import os
import shutil
import time

import awkward as ak
import gigatoken as gt
import numpy as np
from huggingface_hub import HfApi, hf_hub_download


class ShardWriter:
    """
        collects tokens and saves them in shards of shard_size uint16 tokens
        shard 0 is the validation set, every later shard is training data
    """
    def __init__(self, out_dir, shard_size):
        self.out_dir = out_dir
        self.shard = np.empty(shard_size, dtype=np.uint16)     # GPT-2 ids go up to 50,256, so 2 bytes each is enough
        self.filled = 0                                         # tokens in the current shard
        self.index = 0

    def add(self, tokens):
        # a document can be split between two shards
        pos = 0
        while pos < len(tokens):
            take = min(len(tokens) - pos, len(self.shard) - self.filled)
            self.shard[self.filled : self.filled + take] = tokens[pos : pos + take]
            self.filled += take
            pos += take
            if self.filled == len(self.shard):
                self.save()

    def save(self):
        """saves the current shard, even if it is only partly full"""
        if self.filled == 0:
            return
        split = "val" if self.index == 0 else "train"
        path = os.path.join(self.out_dir, f"fineweb_{split}_{self.index:06d}.npy")
        np.save(path, self.shard[: self.filled])
        print(f"  saved {path}: {self.filled:,} tokens", flush=True)
        self.index += 1
        self.filled = 0


def tokenize_file(tokenizer, path, eot):
    """one parquet file -> one uint16 array: <|endoftext|> doc 1 <|endoftext|> doc 2 ..."""
    docs = tokenizer.encode_files(gt.ParquetFileSource([path], column="text"))   # one row of token ids per document
    lengths = ak.to_numpy(ak.num(docs))
    tokens = ak.to_numpy(ak.flatten(docs)).astype(np.uint16)
    starts = np.cumsum(lengths) - lengths                                        # where each document begins in tokens
    return np.insert(tokens, starts, eot)                                        # <|endoftext|> before every document


def pretokenize(out_dir, total_tokens, shard_size, dataset, folder):
    os.makedirs(out_dir, exist_ok=True)
    download_dir = os.path.join(out_dir, "_download")

    # the GPT-2 tokenizer: the same ids as tiktoken's "gpt2"; one difference: a literal "<|endoftext|>"
    # written inside a document becomes the special token here, where tiktoken's encode_ordinary keeps it as text
    tokenizer = gt.Tokenizer("openai-community/gpt2")
    eot = 50256
    assert tokenizer.decode([eot]) == b"<|endoftext|>"

    files = sorted(f.path for f in HfApi().list_repo_tree(dataset, path_in_repo=folder, repo_type="dataset")
                   if f.path.endswith(".parquet"))
    writer = ShardWriter(out_dir, shard_size)
    total, start = 0, time.time()

    for name in files:
        t = time.time()
        path = hf_hub_download(dataset, name, repo_type="dataset", local_dir=download_dir)
        download_s = time.time() - t

        t = time.time()
        stream = tokenize_file(tokenizer, path, eot)
        tokenize_s = time.time() - t
        os.remove(path)

        stream = stream[: total_tokens - total]                 # the last file is cut off at total_tokens
        writer.add(stream)
        total += len(stream)
        print(f"{name}: download {download_s:.0f} s, tokenize {tokenize_s:.0f} s | "
              f"{total:,} / {total_tokens:,} tokens | {(time.time() - start) / 60:.1f} min so far", flush=True)
        if total == total_tokens:
            break

    writer.save()                                               # the last shard, maybe only partly full
    shutil.rmtree(download_dir, ignore_errors=True)
    if total < total_tokens:
        print(f"the folder ran out early: {total:,} tokens. For more, use a bigger one such as sample/100BT")
    print(f"done: {total:,} tokens in {writer.index} shards, {(time.time() - start) / 60:.1f} min")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download FineWeb, tokenize it with gigatoken, save GPT-2 token shards")
    parser.add_argument("--tokens", type=lambda s: int(float(s)), default=5_000_000_000, help="tokens to keep, e.g. 5e9")
    parser.add_argument("--shard-size", type=lambda s: int(float(s)), default=100_000_000, help="tokens per shard")
    parser.add_argument("--out", default="fineweb", help="folder for the shards (on Kaggle: under /kaggle/working)")
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb")
    parser.add_argument("--folder", default="sample/10BT", help="folder of parquet files; sample/10BT has about 10B tokens")
    # parse_known_args: also works when pasted into a notebook cell, where Jupyter adds its own "-f <kernel file>"
    args, _ = parser.parse_known_args()

    pretokenize(args.out, args.tokens, args.shard_size, args.dataset, args.folder)
