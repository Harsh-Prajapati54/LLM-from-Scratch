"""
    Loads the pre-tokenized FineWeb shards for training

    shards: fineweb_val_000000.npy (validation), fineweb_train_000001.npy, ... (training)
            each is 100M GPT-2 token ids (uint16), <|endoftext|> before every document

    in train.py:
        from dataloader import create_loaders
        train_loader, val_loader = create_loaders("fineweb", batch_size, max_length)

    resuming: the training order depends only on the seed and the epoch, and
              train_loader.sampler.set_epoch(epoch, start) starts partway through an epoch
"""
import glob
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


class ErgoDataset(Dataset):
    """
        Cuts the token shards into input-target sequences.

        Input:
                [t1, t2, t3, t4]

        Target:
                [t2, t3, t4, t5]

        The target is shifted by one token because the model
        learns to predict the next token.
        A new sequence starts every `stride` tokens; a sequence never crosses from one shard into the next.
    """
    def __init__(self, paths, max_length, stride):
        self.paths = paths
        self.max_length = max_length
        self.stride = stride
        # sequences in each shard, and the index of the first sequence of each shard
        lengths = [len(np.load(p, mmap_mode="r")) for p in paths]
        counts = [len(range(0, n - max_length, stride)) for n in lengths]
        self.first = np.cumsum([0] + counts)
        # shards are memory-mapped (read from disk only as needed), opened on first use
        self.shards = [None] * len(paths)

    def __len__(self):
        return int(self.first[-1])

    def __getitem__(self, idx):
        s = int(np.searchsorted(self.first, idx, side="right")) - 1          # which shard
        if self.shards[s] is None:
            self.shards[s] = np.load(self.paths[s], mmap_mode="r")
        start = (idx - int(self.first[s])) * self.stride
        chunk = torch.from_numpy(self.shards[s][start : start + self.max_length + 1].astype(np.int64))
        return chunk[:-1], chunk[1:]

    def __getstate__(self):
        # DataLoader workers on Windows get a copy of the dataset: send the file paths, not the open shards
        state = self.__dict__.copy()
        state["shards"] = [None] * len(self.paths)
        return state


class ResumableSampler(Sampler):
    """
        Gives the dataset indices in the order to read them.

        shuffle:     a new random order every epoch, made from seed + epoch, so it is the same
                     order every time the training runs (or resumes)
        rank, world_size: with more than one GPU, each one gets a different part of the order
        set_epoch(epoch, start): which epoch's order to use, and how many of this GPU's sequences
                     to skip (the ones already trained on before the checkpoint)

        len() is always the full epoch, also after skipping, so the number of steps does not change
    """
    def __init__(self, n, shuffle=True, seed=0, rank=0, world_size=1):
        self.n = n
        self.shuffle = shuffle
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.num_samples = n // world_size          # the same number for every GPU; the few left over are dropped
        self.epoch = 0
        self.start = 0

    def set_epoch(self, epoch, start=0):
        self.epoch = epoch
        self.start = start

    def __iter__(self):
        if self.shuffle:
            order = np.random.default_rng(self.seed + self.epoch).permutation(self.n)
        else:
            order = np.arange(self.n)
        mine = order[self.rank : self.num_samples * self.world_size : self.world_size]
        for idx in mine[self.start:]:
            yield int(idx)

    def __len__(self):
        return self.num_samples


def dataloader(data_dir,
                split,
                batch_size = 8,
                max_length = 256,
                stride = 256,
                drop_last = True,
                shuffle = True,
                num_workers = 0,
                rank = 0,
                world_size = 1,
                seed = 0):

        paths = sorted(glob.glob(os.path.join(data_dir, f"fineweb_{split}_*.npy")))
        assert paths, f"no {split} shards in {data_dir}"
        dataset = ErgoDataset(paths, max_length, stride)    # Creates dataset

        # the sampler does the shuffling, splits the data between GPUs, and can start partway through an epoch
        sampler = ResumableSampler(len(dataset), shuffle=shuffle, seed=seed, rank=rank, world_size=world_size)

        return DataLoader(dataset,
                        batch_size=batch_size,
                        sampler=sampler,
                        drop_last=drop_last,   # Drops the last batch if it is smaller than the specified batch size to prevent loss spike
                        num_workers=num_workers)


def create_loaders(data_dir, batch_size, max_length, num_workers = 0, rank = 0, world_size = 1, seed = 0):
        """the training and validation loaders; rank and world_size only matter with more than one GPU"""
        train_loader = dataloader(data_dir, "train",
                        batch_size=batch_size,
                        max_length=max_length,
                        stride=max_length,
                        shuffle=True,
                        drop_last=True,
                        num_workers=num_workers,
                        rank=rank, world_size=world_size, seed=seed)

        val_loader = dataloader(data_dir, "val",
                        batch_size=batch_size,
                        max_length=max_length,
                        stride=max_length,
                        shuffle=False,
                        drop_last=False,
                        num_workers=num_workers,
                        rank=rank, world_size=world_size)
        return train_loader, val_loader


if __name__ == "__main__":
        # quick check: run it from the folder that holds fineweb/ (on Kaggle: /kaggle/working)
        train_loader, val_loader = create_loaders("fineweb", batch_size=8, max_length=256)
        print(f"train: {len(train_loader.dataset):,} sequences, {len(train_loader):,} batches | "
              f"val: {len(val_loader.dataset):,} sequences, {len(val_loader):,} batches")
        x, y = next(iter(train_loader))
        print("batch:", tuple(x.shape), x.dtype, "| target is the input shifted by one:", torch.equal(x[:, 1:], y[:, :-1]))
