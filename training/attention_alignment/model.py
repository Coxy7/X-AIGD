"""DINOv2 ViT-B/14 classifier for real and AI-generated images."""

import os
from pathlib import Path
import sys

import torch
from torch import nn

# The pinned ViT uses the eager attention forward to expose the rollout tensors.
os.environ["XFORMERS_DISABLED"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "dinov2"))
from dinov2.hub.backbones import dinov2_vitb14
from dinov2.layers.attention import Attention, XFORMERS_AVAILABLE


class LinearHead(nn.Module):
    """Single linear classification layer wrapped to preserve checkpoint key names."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(768, 1)

    def forward(self, embedding):
        return self.fc(embedding)


class Detector(nn.Module):
    """DINOv2 ViT-B/14 binary detector outputting a single logit per image (generated > 0)."""

    def __init__(self, *, weights=None, pretrained=True):
        super().__init__()
        if XFORMERS_AVAILABLE or not hasattr(Attention, "get_attn_gradients"):
            raise RuntimeError("Use the bundled DINOv2 with eager attention.")
        self.backbone = dinov2_vitb14(pretrained=pretrained and weights is None)
        if weights is not None:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            self.backbone.load_state_dict(state, strict=True)
        self.detection_head = LinearHead()

    def forward(self, images):
        features = self.backbone.forward_features(images)
        return self.detection_head(features["x_norm_clstoken"])


def load_checkpoint(path):
    """Load a trained Detector checkpoint and return (model, zero_based_epoch)."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model = Detector(pretrained=False)
    model.load_state_dict(state["model"], strict=True)
    return model, state["epoch"]
