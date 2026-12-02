from datetime import timedelta
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook
from torch import nn
from torch.multiprocessing import spawn
from torch.nn.parallel import DistributedDataParallel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import attention_alignment as config
from grad_rollout import attention_gradients, normalize_rollout, patch_targets
from train import loss_terms, run_epoch, set_backbone_trainable
from dinov2.models.vision_transformer import DinoVisionTransformer


class SmallDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = DinoVisionTransformer(
            img_size=28, patch_size=14, embed_dim=24, depth=2, num_heads=3, mlp_ratio=2,
            block_chunks=0,
        )
        self.detection_head = nn.Linear(24, 1)

    def forward(self, images):
        features = self.backbone.forward_features(images)
        return self.detection_head(features["x_norm_clstoken"])


def count_reduction(state, bucket):
    state["reductions"] += 1
    return allreduce_hook(None, bucket)


def check_ddp_step(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        torch.manual_seed(1306)
        model = DistributedDataParallel(SmallDetector(), find_unused_parameters=True)
        state = {"reductions": 0}
        model.register_comm_hook(state, count_reduction)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE,
                                      weight_decay=config.WEIGHT_DECAY)
        images = torch.randn(1, 3, 28, 28, generator=torch.Generator().manual_seed(30 + rank))
        masks = torch.zeros(1, 28, 28, dtype=torch.uint8)
        if rank == 1:
            masks[0, 4:18, 7:21] = 1
        _, _, alignment, total = loss_terms(
            model, images, masks, torch.tensor([rank]), use_alignment=True, benign_weight=0.6,
            score_gradients=attention_gradients,
        )
        assert torch.isfinite(alignment)
        assert state["reductions"] == 0
        assert all(parameter.grad is None for parameter in model.parameters())

        total.backward()
        assert state["reductions"] > 0
        qkv = model.module.backbone.blocks[0].attn.qkv.weight
        head = model.module.detection_head.weight
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
        optimizer.step()
        for tensor in (qkv.grad, head.grad, qkv, head):
            from_rank_zero = tensor.detach().clone()
            dist.broadcast(from_rank_zero, src=0)
            torch.testing.assert_close(tensor.detach(), from_rank_zero, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class TrainingStepTests(unittest.TestCase):
    def test_mask_targets_are_row_major_patch_fractions(self):
        masks = torch.zeros(1, 28, 28, dtype=torch.uint8)
        masks[0, :14, :14] = 1
        masks[0, :7, 14:] = 1
        masks[0, 15, 16] = 1
        expected = torch.tensor([[1.0, 0.5, 0.0, 1.0 / 196]])
        torch.testing.assert_close(patch_targets(masks), expected, rtol=0, atol=0)

    def test_flat_rollout_has_finite_output_and_gradient(self):
        scores = torch.tensor([[2.0, 2.0, 2.0], [2.0, 3.0, 4.0]], requires_grad=True)
        scaled = normalize_rollout(scores)
        torch.testing.assert_close(scaled, torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.5, 1.0]]))
        scaled.square().sum().backward()
        self.assertTrue(torch.isfinite(scores.grad).all())

    @unittest.skipUnless(dist.is_gloo_available(), "Gloo is required for the two-rank training test")
    def test_only_optimizer_loss_reduces_ddp_gradients(self):
        with TemporaryDirectory() as temporary:
            rendezvous = (Path(temporary) / "rendezvous").as_uri()
            spawn(check_ddp_step, args=(rendezvous,), nprocs=2, join=True)

    def test_backbone_updates_only_after_unfreezing_and_validation_keeps_weights(self):
        with torch.random.fork_rng():
            torch.manual_seed(1306)
            model = SmallDetector()
        model.backbone.requires_grad_(False)
        optimizer = torch.optim.AdamW(
            model.detection_head.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY
        )
        images = torch.randn(1, 3, 28, 28, generator=torch.Generator().manual_seed(30))
        masks = torch.zeros(1, 28, 28, dtype=torch.uint8)
        masks[0, 4:18, 7:21] = 1
        batch = (["fake-uid"], ["SD_1.4-raw"], images, masks, torch.tensor([1]))
        device = torch.device("cpu")
        qkv = model.backbone.blocks[0].attn.qkv.weight
        backbone_before = qkv.detach().clone()
        head_before = model.detection_head.weight.detach().clone()
        kwargs = {"benign_weight": 0.6, "score_gradients": attention_gradients}

        frozen = run_epoch(model, [batch], optimizer, device, train=True, use_alignment=False, **kwargs)
        self.assertEqual(frozen["alignment_loss"], 0.0)
        self.assertTrue(torch.equal(backbone_before, qkv))
        self.assertFalse(torch.equal(head_before, model.detection_head.weight))

        set_backbone_trainable(model, optimizer)
        unfrozen = run_epoch(model, [batch], optimizer, device, train=True, use_alignment=True, **kwargs)
        self.assertGreater(unfrozen["alignment_loss"], 0.0)
        self.assertTrue(all(math.isfinite(value) for value in unfrozen.values()))
        self.assertFalse(torch.equal(backbone_before, qkv))
        before_validation = [parameter.detach().clone() for parameter in model.parameters()]

        validation = run_epoch(model, [batch], optimizer, device, train=False, use_alignment=True, **kwargs)
        self.assertGreater(validation["alignment_loss"], 0.0)
        for before, after in zip(before_validation, model.parameters(), strict=True):
            self.assertTrue(torch.equal(before, after))
            self.assertIsNone(after.grad)


if __name__ == "__main__":
    unittest.main()
