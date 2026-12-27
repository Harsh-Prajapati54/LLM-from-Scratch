import math
import os
import time
import torch
import torch.nn as nn
from pathlib import Path

from model import Ergo, parameter_counts
from dataloader import create_loaders
from tiny_config import model_config, train_config, loader_config
import ddp

initial_lr = 3e-05
min_lr = 1e-6
class Trainer:
    def calc_loss_batch(input_batch,target_batch,model,device):
        input_batch = input_batch.to(device)
        target_batch = target_batch.to(device)
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=(device.type == "cuda")):
            logits = model(input_batch)
            loss = torch.nn.functional.cross_entropy(logits.flatten(0,1),target_batch.flatten())
    
        return loss
    
    def calc_loss_loader(data_loader, model, device, num_batches=None):
            total_loss = 0.
            if len(data_loader) == 0:
                return float("nan")
            elif num_batches is None:
                num_batches = len(data_loader)
            else:
                num_batches = min(num_batches, len(data_loader))  
            for i, (input_batch, target_batch) in enumerate(data_loader):
                if i < num_batches:
                    loss = Trainer.calc_loss_batch(
                        input_batch, target_batch, model, device
                    )
                    total_loss += loss.item()
                else:
                    break
            
            return total_loss / num_batches
    def evaluate_model(model, train_loader, val_loader, device, eval_iter):
            model.eval()
            with torch.no_grad():
                train_loss = Trainer.calc_loss_loader(
                    train_loader, model, device, num_batches=eval_iter
                )
                val_loss = Trainer.calc_loss_loader(
                    val_loader, model, device, num_batches=eval_iter
                )
            model.train()
    
            return train_loss, val_loss

    def save_checkpoint(path, model, optimizer, scaler, global_step, tokens_seen, history):
        """everything needed to continue: the weights (expert_bias included), the AdamW state, the step and the logs"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "global_step": global_step,              # the last step finished
            "tokens_seen": tokens_seen,
            "history": history,
            "scaler":scaler.state_dict(),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }, tmp)
        # write a new file, then swap it in: if the session stops while saving, the old checkpoint is still whole
        os.replace(tmp, path)

    def load_checkpoint(path, model, optimizer,scaler):
        """puts the saved state back into model and optimizer; returns the step, tokens seen and the logs"""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)   # load_state_dict moves it to the model's device
        model.load_state_dict(ckpt["model"])
        scaler.load_state_dict(ckpt["scaler"])
        optimizer.load_state_dict(ckpt["optimizer"])
        torch.set_rng_state(ckpt["rng"])
        if ckpt["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        return ckpt["global_step"], ckpt["tokens_seen"], ckpt["history"]
    
    
    def train_model(model,train_loader,val_loader,optimizer,device,n_epochs,eval_freq,eval_iter,warmup_steps,initial_lr = initial_lr,min_lr = min_lr,
                    max_steps = None, checkpoint_path = None, checkpoint_every = 1000, resume_from = None, time_limit_hours = None,
                    master = True, world_size = 1):
        """
            max_steps:        stop after this many steps (None: all epochs); the lr schedule ends there
            checkpoint_path:  save a checkpoint here every checkpoint_every steps, and when training stops
            resume_from:      a checkpoint to continue from (None: start from step 0)
            time_limit_hours: save and stop after this long (Kaggle ends a session after 12 hours)
            master:           True on GPU 0 only: it prints and saves
            world_size:       number of GPUs; each one trains on its own batch every step
        """
        train_losses, val_losses, track_tokens_seen, track_lrs = [], [], [], []
        tokens_seen, global_step = 0, -1
        
        # read before loading a checkpoint: the loaded optimizer has the lr of its last step, not the peak
        peak_lr = optimizer.param_groups[0]["lr"]
        steps_per_epoch = len(train_loader)
        total_training_step = steps_per_epoch * n_epochs
        if max_steps is not None:
            total_training_step = min(total_training_step, max_steps)
        scaler = torch.amp.GradScaler("cuda",enabled=(device.type == "cuda"))
        lr_increment = (peak_lr - initial_lr) / warmup_steps

        if resume_from is not None:
            global_step, tokens_seen, history = Trainer.load_checkpoint(resume_from, ddp.unwrap(model), optimizer,scaler)
            train_losses, val_losses = history["train_losses"], history["val_losses"]
            track_tokens_seen, track_lrs = history["tokens_seen"], history["lrs"]
            if master:
                print(f"resumed from {resume_from}: step {global_step:,} done, {tokens_seen:,} tokens seen")

        def save():
            if checkpoint_path is None or not master:       # only GPU 0 writes the file
                return
            history = {"train_losses": train_losses, "val_losses": val_losses,
                        "tokens_seen": track_tokens_seen, "lrs": track_lrs}
            Trainer.save_checkpoint(checkpoint_path, ddp.unwrap(model), optimizer,scaler, global_step, tokens_seen, history)
            print(f"saved {checkpoint_path} at step {global_step:,}")

        start_step = global_step + 1                  # the first step still to do
        if start_step >= total_training_step:
            if master:
                print("training already finished")
            return train_losses, val_losses, track_tokens_seen, track_lrs
        start_time = time.time()
        last_print_time, last_print_step = start_time, global_step

        # training loop 
        for epoch in range(start_step // steps_per_epoch, n_epochs):
            # the same order as before the checkpoint, without the batches already trained on
            skip = max(0, start_step - epoch * steps_per_epoch)
            train_loader.sampler.set_epoch(epoch, skip * train_loader.batch_size)
            model.train()
            for input_batch , target_batch in train_loader:
                optimizer.zero_grad()
                global_step += 1
                
                if global_step < warmup_steps:
                    lr = initial_lr + global_step * lr_increment
                else :
                    progress = ((global_step - warmup_steps) / (total_training_step - warmup_steps))
                    lr = min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
                    
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr
                
                track_lrs.append(lr)
                
                loss = Trainer.calc_loss_batch(input_batch, target_batch, model, device)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                
                # applying gradient clipping, from step 0: the first fp16 steps have the largest gradients
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0)

                scaler.step(optimizer)          # skips the step if a gradient is inf or nan
                scaler.update()                 # adjusts the scale for the next step
                ddp.sync_expert_counts(model)                 # add up every GPU's expert counts
                ddp.unwrap(model).update_bias()
                tokens_seen += input_batch.numel() * world_size    # every GPU trained on a batch
                if global_step % eval_freq == 0:
                    train_loss, val_loss = Trainer.evaluate_model(
                    model, train_loader, val_loader,
                    device, eval_iter)
                    
                    train_losses.append(train_loss)
                    val_losses.append(val_loss)
                    track_tokens_seen.append(tokens_seen)
                    
                    if master:
                        # speed since the last print, the time left until max_steps, and the fp16 loss scale
                        # (a scale that keeps falling means fp16 overflow: inf or nan in the model)
                        now = time.time()
                        sec_per_step = (now - last_print_time) / max(1, global_step - last_print_step)
                        hours_left = sec_per_step * (total_training_step - global_step - 1) / 3600
                        last_print_time, last_print_step = now, global_step
                        print(f"Ep {epoch+1} (Iter {global_step:06d}): "
                        f"Train loss {train_loss:.3f}, "
                        f"Val loss {val_loss:.3f} | "
                        f"{sec_per_step:.2f} s/step, {hours_left:.1f} h left, scale {scaler.get_scale():.0f}")

                if global_step + 1 >= total_training_step:                      # max_steps reached
                    save()
                    return train_losses, val_losses, track_tokens_seen, track_lrs

                if checkpoint_path is not None and (global_step + 1) % checkpoint_every == 0:
                    save()

                out_of_time = time_limit_hours is not None and time.time() - start_time > time_limit_hours * 3600
                if ddp.agree(out_of_time, device):              # GPU 0 decides, so all GPUs stop on the same step
                    if master:
                        print(f"time limit of {time_limit_hours} hours reached")
                    save()
                    return train_losses, val_losses, track_tokens_seen, track_lrs

        save()
        return train_losses, val_losses, track_tokens_seen, track_lrs


def build_optimizer(model, lr, weight_decay):
    """
        AdamW with two groups:
            2-D weights (linear layers, embedding)        -> weight decay
            1-D weights (RMSNorm weights, residual gates) -> no weight decay, so the gates are not pulled toward 0
        expert_bias is a buffer, not a parameter, so the optimizer never sees it
        lr is the peak learning rate: train_model reads it, warms up to it, then decays
    """
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr)



if __name__ == "__main__":
    # run from the folder that holds fineweb/ (on Kaggle: /kaggle/working); settings are in tiny_config.py
    # with torchrun: one copy of this script per GPU; without: a normal run on one GPU or the CPU
    rank, world_size, device, master = ddp.setup()
    torch.manual_seed(train_config.seed)          # same seed on every GPU: same starting weights

    # model
    model = Ergo(model_config).to(device)
    total, active = parameter_counts(model, model_config)
    if master:
        print(f"Ergo (tiny): {total:,} parameters, {active:,} active per token, on {device}, {world_size} process(es)")

    # optimizer
    optimizer = build_optimizer(model, lr=train_config.peak_lr, weight_decay=train_config.weight_decay)
    model = ddp.wrap(model, device)               # DDP: averages the gradients of all GPUs after backward()

    # data
    train_loader, val_loader = create_loaders(loader_config.data_dir, loader_config.batch_size, loader_config.max_length,
                                                num_workers=loader_config.num_workers, seed=loader_config.seed,
                                                rank=rank, world_size=world_size)
    if master:
        print(f"train: {len(train_loader):,} batches | val: {len(val_loader):,} batches per GPU | "
                f"{loader_config.batch_size} x {loader_config.max_length} tokens each")

    # resume: the checkpoint in train_config.resume_from, or else the last one saved at checkpoint_path
    resume_from = train_config.resume_from
    if resume_from is None and os.path.exists(train_config.checkpoint_path):
        resume_from = train_config.checkpoint_path

    # train (the checkpoint saved at the end holds the final weights: torch.load(path)["model"])
    train_losses, val_losses, tokens_seen, lrs = Trainer.train_model(
        model, train_loader, val_loader, optimizer, device,
        n_epochs=train_config.n_epochs, eval_freq=train_config.eval_freq, eval_iter=train_config.eval_iter,
        warmup_steps=train_config.warmup_steps, initial_lr=train_config.initial_lr, min_lr=train_config.min_lr,
        max_steps=train_config.max_steps,
        checkpoint_path=train_config.checkpoint_path, checkpoint_every=train_config.checkpoint_every,
        resume_from=resume_from, time_limit_hours=train_config.time_limit_hours,
        master=master, world_size=world_size)

    ddp.cleanup()
