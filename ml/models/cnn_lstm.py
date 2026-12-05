"""CNN frame encoder + LSTM temporal classifier (Branch B baseline).

A pretrained ImageNet backbone encodes each frame; an LSTM summarises the
sequence; a linear head outputs a single fall logit for the clip.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CnnLstmClassifier(nn.Module):
    def __init__(
        self,
        backbone: str = "mobilenet_v3_small",
        hidden_size: int = 128,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        if backbone == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            net = models.mobilenet_v3_small(weights=weights)
            feat_dim = net.classifier[0].in_features
            net.classifier = nn.Identity()
        elif backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            net = models.resnet18(weights=weights)
            feat_dim = net.fc.in_features
            net.fc = nn.Identity()
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        self.encoder = net
        if freeze_backbone:
            for p in self.encoder.parameters():
                p.requires_grad = False
        self.lstm = nn.LSTM(feat_dim, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        """clips: (B, T, 3, H, W) normalised float -> logits (B,)."""
        b, t = clips.shape[:2]
        feats = self.encoder(clips.flatten(0, 1)).view(b, t, -1)
        _, (h_n, _) = self.lstm(feats)
        return self.head(self.dropout(h_n[-1])).squeeze(-1)
