"""Controlled deep FCN heads for decoder-gain ablations.

Matches the no-skip U-Net DoubleConv depth/channel schedule
(512 -> 256 -> 128 -> 64) while changing only where upsampling happens:

- low_res: refine at the deepest encoder length (~79), then EncoderDecoder
  interpolates to the full signal length.
- high_res: one upsample to the no-skip U-Net output length (default 625),
  refine there, then EncoderDecoder interpolates 625 -> 2500.
"""

from __future__ import annotations

from typing import Callable, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.decode_heads.unet_head import _DoubleConv


class DeepFCNHead(nn.Module):
    def __init__(
        self,
        in_channels: int,
        channels: Sequence[int],
        num_classes: int,
        mode: str = "low_res",
        in_index: int = -1,
        kernel_size: int = 3,
        dropout_ratio: float = 0.1,
        align_corners: bool = False,
        high_res_length: int = 625,
        norm_layer: Callable[..., nn.Module] = nn.BatchNorm1d,
        act_layer: Callable[..., nn.Module] = nn.ReLU,
    ):
        super().__init__()
        channels = list(channels)
        if mode not in ("low_res", "high_res"):
            raise ValueError(f"mode must be 'low_res' or 'high_res', got {mode!r}")
        if not channels:
            raise ValueError("channels must be a non-empty sequence")
        if high_res_length <= 0:
            raise ValueError("high_res_length must be positive")

        self.in_channels = int(in_channels)
        self.channels = channels
        self.num_classes = num_classes
        self.mode = mode
        self.in_index = in_index
        self.align_corners = align_corners
        self.high_res_length = int(high_res_length)

        blocks = nn.ModuleList()
        prev = self.in_channels
        for out_ch in channels:
            blocks.append(
                _DoubleConv(
                    in_channels=prev,
                    out_channels=out_ch,
                    kernel_size=kernel_size,
                    norm_layer=norm_layer,
                    act_layer=act_layer,
                )
            )
            prev = out_ch
        self.decoder_blocks = blocks
        self.dropout = nn.Dropout(dropout_ratio) if dropout_ratio > 0 else None
        self.cls_seg = nn.Conv1d(prev, num_classes, 1)

    def _select(self, inputs: Union[torch.Tensor, Sequence[torch.Tensor]]) -> torch.Tensor:
        if isinstance(inputs, (list, tuple)):
            return inputs[self.in_index]
        return inputs

    def forward(self, inputs: Union[torch.Tensor, Sequence[torch.Tensor]]) -> torch.Tensor:
        x = self._select(inputs)
        if self.mode == "high_res":
            x = F.interpolate(
                x,
                size=self.high_res_length,
                mode="linear",
                align_corners=self.align_corners,
            )
        for block in self.decoder_blocks:
            x = block(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.cls_seg(x)
