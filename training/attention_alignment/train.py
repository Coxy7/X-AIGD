"""Train a DINOv2 detector with or without attention alignment."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from configs import attention_alignment as config
from dataset import MANIFEST_DIR, PreparedDataset
from grad_rollout import (
    attention_gradients, combine_attention, historical_attention_gradients,
    normalize_rollout, patch_targets,
)
from model import Detector


def underlying(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def loss_terms(model, images, masks, labels, *, use_alignment, benign_weight,
               score_gradients=attention_gradients):
    """Compute detection BCE loss, optional attention-alignment loss, and their weighted sum.

    When use_alignment=True, computes gradient-weighted attention rollout and compares it
    against patch-level mask coverage via MSE, scaling zero-coverage (benign) patches
    by `benign_weight` (lambda) and foreground patches by 1.0.
    """
    logits = model(images)
    detection = nn.functional.binary_cross_entropy_with_logits(logits.squeeze(-1), labels.float())
    alignment = detection.new_zeros(())
    if use_alignment:
        maps = [b.attn.get_attention_map() for b in underlying(model).backbone.blocks]
        gradients = score_gradients(model, logits, maps)
        rollout = normalize_rollout(combine_attention(maps, gradients))
        targets = patch_targets(masks)
        error = (rollout - targets).square()
        alignment = (error * (targets == 0) * benign_weight + error * (targets > 0)).mean()
    return logits, detection, alignment, detection + config.ALIGNMENT_WEIGHT * alignment


def set_backbone_trainable(model, optimizer):
    backbone = underlying(model).backbone
    backbone.requires_grad_(True)
    optimizer.add_param_group({"params": backbone.parameters(), "lr": config.LEARNING_RATE})


def run_epoch(model, loader, optimizer, device, *, train, use_alignment, benign_weight, score_gradients):
    model.train(train)
    # loss sums, sample count, correct real, real count, correct fake, fake count
    stats = torch.zeros(8, device=device)
    with torch.set_grad_enabled(train or use_alignment):
        for _, _, images, masks, labels in loader:
            images, masks, labels = images.to(device), masks.to(device), labels.to(device)
            optimizer.zero_grad()
            logits, detection, alignment, total = loss_terms(
                model, images, masks, labels, use_alignment=use_alignment, benign_weight=benign_weight,
                score_gradients=score_gradients)
            if not torch.isfinite(total):
                phase = "training" if train else "checkpoint validation"
                raise FloatingPointError(f"Non-finite total loss during {phase}: "
                                         f"detection={detection.item()}, alignment={alignment.item()}")
            if train or use_alignment:
                # Clear any parameter gradients left by historical_attention_gradients before total.backward().
                optimizer.zero_grad()
                total.backward()
            if train:
                nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM, error_if_nonfinite=True)
                optimizer.step()
            with torch.no_grad():
                decisions = logits.flatten().sigmoid() > 0.5
                fake = labels.bool()
                batch_size = len(labels)
                stats[:3] += torch.stack((detection, alignment, total)).detach() * batch_size
                stats[3] += batch_size
                stats[4] += ((~decisions) & (~fake)).sum()
                stats[5] += (~fake).sum()
                stats[6] += (decisions & fake).sum()
                stats[7] += fake.sum()
            del logits, detection, alignment, total
    optimizer.zero_grad()
    if dist.is_initialized():
        dist.all_reduce(stats)
    det, align, total, n, cr, nr, cf, nf = stats.tolist()
    if not n:
        raise ValueError("Empty loader; check the prepared split and per-worker batch size")
    return dict(detection_loss=det/n, alignment_loss=align/n, total_loss=total/n,
                balanced_accuracy=((cr/nr if nr else 0) + (cf/nf if nf else 0)) / 2)


def save_checkpoint(path, model, optimizer, epoch, recipe, *, checkpoint_format="weights"):
    """Atomically save a checkpoint with a 0-based epoch index and recipe metadata."""
    state = dict(model=underlying(model).state_dict(), epoch=epoch, recipe=recipe)
    if checkpoint_format == "full":
        state["opt"] = optimizer.state_dict()
    elif checkpoint_format != "weights":
        raise ValueError(f"Unknown checkpoint format: {checkpoint_format}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as stream:
        tmp = Path(stream.name)
    try:
        torch.save(state, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def make_loaders(args, device, rank, world):
    loaders = {}
    for role in ("train", "checkpoint_validation"):
        train = role == "train"
        data = PreparedDataset(args.data_dir, role, seed=args.seed, manifest_dir=args.manifest_dir,
                               mask_manifest=getattr(args, "mask_manifest", None))
        sampler = DistributedSampler(data, num_replicas=world, rank=rank, shuffle=train, drop_last=train)
        loaders[role] = DataLoader(data, batch_size=args.batch_size, sampler=sampler,
                                   num_workers=args.workers, pin_memory=device.type == "cuda",
                                   drop_last=train)
    return loaders


def train_model(args, device, rank, world, score_gradients, gradient_policy):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cv2.setNumThreads(1)
    loaders = make_loaders(args, device, rank, world)
    model = Detector(weights=args.weights).to(device)
    if world > 1:
        model = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                        find_unused_parameters=True)
    core = underlying(model)
    core.backbone.requires_grad_(False)
    optimizer = torch.optim.AdamW(core.detection_head.parameters(), lr=config.LEARNING_RATE,
                                  weight_decay=config.WEIGHT_DECAY)
    recipe = dict(method=args.method, seed=args.seed, benign_weight=args.benign_weight,
                  world_size=world, batch_size_per_worker=args.batch_size, epochs=args.epochs,
                  frozen_epochs=config.FROZEN_EPOCHS, gradient_policy=gradient_policy,
                  mask_source="none" if args.method == "baseline" else args.method)
    if getattr(args, "mask_manifest", None) is not None:
        with args.mask_manifest.open("rb") as stream:
            recipe["mask_manifest_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    checkpoint_format = getattr(args, "checkpoint_format", "weights")
    best = -math.inf
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if any((args.output_dir / name).exists() for name in ("best_model.pth", "final_model.pth")):
            raise FileExistsError(f"Existing checkpoint in {args.output_dir}; choose a fresh run directory")
        with (args.output_dir / "metrics.jsonl").open("x"):
            pass
        print(json.dumps(recipe), flush=True)
    for epoch in range(args.epochs):
        if epoch == config.FROZEN_EPOCHS:
            set_backbone_trainable(model, optimizer)
        loaders["train"].sampler.set_epoch(epoch)
        kwargs = dict(use_alignment=args.method != "baseline" and epoch >= config.FROZEN_EPOCHS,
                      benign_weight=args.benign_weight, score_gradients=score_gradients)
        training = run_epoch(model, loaders["train"], optimizer, device, train=True, **kwargs)
        validation = run_epoch(model, loaders["checkpoint_validation"], optimizer, device, train=False, **kwargs)
        if rank == 0:
            if validation["balanced_accuracy"] > best:
                best = validation["balanced_accuracy"]
                save_checkpoint(args.output_dir / "best_model.pth", model, optimizer, epoch, recipe,
                                checkpoint_format=checkpoint_format)
            if getattr(args, "save_final", True) and epoch + 1 == args.epochs:
                save_checkpoint(args.output_dir / "final_model.pth", model, optimizer, epoch, recipe,
                                checkpoint_format=checkpoint_format)
            # Checkpoints store 0-based epoch indices; metrics.jsonl and evaluate.py report 1-based epochs.
            record = json.dumps(dict(epoch=epoch + 1, train=training, validation=validation))
            with (args.output_dir / "metrics.jsonl").open("a") as stream:
                print(record, file=stream)
            print(record, flush=True)
        if world > 1:
            dist.barrier()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="prepared data directory created by prepare_data.py")
    parser.add_argument("--manifest-dir", type=Path, default=MANIFEST_DIR,
                        help="directory containing split manifests (default: bundled manifests/)")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="new directory for checkpoints (best_model.pth, final_model.pth) and metrics.jsonl")
    parser.add_argument("--weights", type=Path,
                        help="local pretrained DINOv2 ViT-B/14 backbone weights (downloads automatically if omitted)")
    parser.add_argument("--method", choices=["baseline", "artifact", "saliency", "custom"], required=True,
                        help="training method: 'baseline' (detection loss only) or an attention-alignment method")
    parser.add_argument("--mask-manifest", type=Path,
                        help="CSV with generator,uid,mask_path (and optional mask_sha256) for every generated image "
                             "in the training pool; paths must be relative to the CSV directory with no '..' "
                             "components (required for saliency/custom; artifact defaults to prepared masks)")
    parser.add_argument("--checkpoint-format", choices=["full", "weights"], default="weights",
                        help="checkpoint contents: 'full' saves model weights, metadata, and AdamW state; "
                             "'weights' saves model weights and metadata only (default: %(default)s)")
    parser.add_argument("--save-final", action=argparse.BooleanOptionalAction, default=True,
                        help="save final_model.pth at the last epoch in addition to best_model.pth (default: enabled)")
    parser.add_argument("--seed", type=int, choices=range(1, 11), required=True,
                        help="experiment seed (1-10) selecting the recorded train/checkpoint_validation split and RNG seed")
    parser.add_argument("--benign-weight", type=float, choices=config.BENIGN_WEIGHTS,
                        help="benign-region weight lambda scaling alignment loss on zero-coverage patches "
                             "(required for attention-alignment methods; invalid for baseline)")
    parser.add_argument("--gradient-policy", choices=["synchronized", "historical"],
                        help="attention-alignment methods only: 'synchronized' (default) uses autograd.grad for proper DDP "
                             "reduction; 'historical' reproduces the archived two-backward behavior for comparison")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS,
                        help="total training epochs, including 5 frozen-backbone epochs (default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_PER_WORKER,
                        help="images per training process (default: %(default)s). For a global batch of 8, "
                             "use 4 per GPU on two GPUs or 8 on one GPU.")
    parser.add_argument("--workers", type=int, default=4,
                        help="DataLoader worker processes per rank (default: %(default)s)")
    args = parser.parse_args()
    if args.method == "baseline":
        if any(v is not None for v in (args.benign_weight, args.mask_manifest, args.gradient_policy)):
            parser.error("--benign-weight, --mask-manifest and --gradient-policy apply to attention-alignment methods")
    else:
        if args.benign_weight is None:
            parser.error("alignment requires --benign-weight")
        if args.method in {"saliency", "custom"} and args.mask_manifest is None:
            parser.error(f"--method {args.method} requires --mask-manifest")
        args.gradient_policy = args.gradient_policy or "synchronized"
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch size must be positive; workers must be non-negative")
    return args


def launch(args, score_gradients, gradient_policy):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        train_model(args, device, rank, world, score_gradients, gradient_policy)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    args = parse_args()
    score_gradients = historical_attention_gradients if args.gradient_policy == "historical" else attention_gradients
    launch(args, score_gradients, args.gradient_policy or "baseline")
