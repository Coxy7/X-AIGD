"""Gradient attention rollout for ViT-B/14 with no attention weights discarded."""
# Adapted from: https://github.com/jacobgil/vit-explain/blob/main/vit_grad_rollout.py

import torch
from torch.nn import functional as F

from configs.attention_alignment import PATCH_SIZE


def patch_targets(masks):
    """Convert pixel-level binary masks (B, H, W) to patch-level foreground ratios (B, N_patches)."""
    if masks.ndim != 3 or any(s % PATCH_SIZE for s in masks.shape[-2:]):
        raise ValueError("Masks must be B x H x W with H and W divisible by 14")
    return F.avg_pool2d(masks.float().unsqueeze(1), PATCH_SIZE, PATCH_SIZE).flatten(1)


def normalize_rollout(rollout):
    """Min-max normalize each sample's rollout vector to [0, 1], keeping flat maps at zero."""
    lo = rollout.min(dim=1, keepdim=True).values
    span = rollout.max(dim=1, keepdim=True).values - lo
    return (rollout - lo) / torch.where(span > 0, span, torch.ones_like(span))


def attention_gradients(model, logits, maps):
    """Compute gradients of logits with respect to attention maps via autograd.grad.

    Unlike a full .backward() call, this does not populate parameter gradients or
    trigger DistributedDataParallel reduction before the optimizer-loss backward pass.
    The `model` argument is unused and kept for signature parity with
    `historical_attention_gradients`.
    """
    return torch.autograd.grad(logits.sum(), maps, retain_graph=True)


def historical_attention_gradients(model, logits, maps):
    """Reproduce the archived two-backward gradient pass for comparison."""
    model.zero_grad()
    logits.sum().backward(retain_graph=True)
    core = getattr(model, "module", model)
    return [block.attn.get_attn_gradients() for block in core.backbone.blocks]


def combine_attention(maps, gradients):
    """Compute gradient-weighted attention rollout across ViT blocks and return CLS-to-patch weights."""
    batch, _, tokens, _ = maps[0].shape
    identity = torch.eye(tokens, device=maps[0].device, dtype=maps[0].dtype)
    result = identity.expand(batch, -1, -1)
    for attention, gradient in zip(maps, gradients):
        fused = (attention * gradient).mean(dim=1).clamp_min(0)
        step = (fused + identity) / 2
        result = (step / step.sum(dim=-1, keepdim=True)) @ result
    return result[:, 0, 1:]
