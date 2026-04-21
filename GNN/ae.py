#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple window autoencoder for target-channel reconstruction.
"""
import torch
from torch import nn


class WindowAE(nn.Module):
    def __init__(self, in_channels: int = 1, hidden_channels: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=(1, 3), padding=(0, 1)),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=(1, 3), padding=(0, 1)),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=(1, 3), padding=(0, 1)),
            nn.GELU(),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=(1, 3), padding=(0, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)
