"""Tests for DeepFCNHead and UNetHead use_skips (no GPU required)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

SRC = Path(__file__).resolve().parents[1] / "semi-seg-ecg" / "src"
sys.path.insert(0, str(SRC))

import models.backbones as backbones  # noqa: E402
from models.decode_heads import DeepFCNHead, UNetHead  # noqa: E402
from models.encoder_decoder import EncoderDecoder  # noqa: E402

SIGNAL_LEN = 2500
NUM_CLASSES = 4
CHANNELS = [256, 128, 64]


def _n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def test_encoder_lengths_match_audit():
    backbone = backbones.resnet18(
        num_leads=1, num_stages=4, out_indices=[0, 1, 2, 3], strides=[1, 2, 2, 2]
    )
    feats = backbone(torch.randn(1, 1, SIGNAL_LEN))
    lengths = [f.shape[-1] for f in feats]
    assert lengths == [625, 313, 157, 79]


def test_deep_fcn_low_res_shape():
    head = DeepFCNHead(
        in_channels=512,
        channels=CHANNELS,
        num_classes=NUM_CLASSES,
        mode="low_res",
        in_index=3,
    )
    feats = (
        torch.randn(2, 64, 625),
        torch.randn(2, 128, 313),
        torch.randn(2, 256, 157),
        torch.randn(2, 512, 79),
    )
    out = head(feats)
    assert out.shape == (2, NUM_CLASSES, 79)


def test_deep_fcn_high_res_shape_at_625():
    head = DeepFCNHead(
        in_channels=512,
        channels=CHANNELS,
        num_classes=NUM_CLASSES,
        mode="high_res",
        high_res_length=625,
        in_index=3,
    )
    feats = (
        torch.randn(2, 64, 625),
        torch.randn(2, 128, 313),
        torch.randn(2, 256, 157),
        torch.randn(2, 512, 79),
    )
    out = head(feats)
    assert out.shape == (2, NUM_CLASSES, 625)


def test_deep_fcn_param_parity_with_noskip_unet():
    deep = DeepFCNHead(
        in_channels=512,
        channels=CHANNELS,
        num_classes=NUM_CLASSES,
        mode="low_res",
    )
    noskip = UNetHead(
        in_channels=[64, 128, 256, 512],
        channels=CHANNELS,
        num_classes=NUM_CLASSES,
        use_skips=False,
    )
    n_deep = _n_params(deep)
    n_noskip = _n_params(noskip)
    assert abs(n_deep - n_noskip) / n_noskip < 0.01


def test_unet_noskip_does_not_concat():
    head = UNetHead(
        in_channels=[64, 128, 256, 512],
        channels=CHANNELS,
        num_classes=NUM_CLASSES,
        use_skips=False,
    )
    # First block input channels should be 512 (no skip concat), not 512+256.
    first = head.decoder_blocks[0].block[0]
    assert isinstance(first, nn.Conv1d)
    assert first.in_channels == 512


def test_encoder_decoder_end_to_end_high_res():
    backbone = backbones.resnet18(
        num_leads=1, num_stages=4, out_indices=[0, 1, 2, 3], strides=[1, 2, 2, 2]
    )
    head = DeepFCNHead(
        in_channels=512,
        channels=CHANNELS,
        num_classes=NUM_CLASSES,
        mode="high_res",
        high_res_length=625,
        in_index=3,
    )
    model = EncoderDecoder(
        backbone=backbone,
        decode_head=head,
        decode_head_loss=nn.CrossEntropyLoss(),
    )
    model.eval()
    out = model(torch.randn(2, 1, SIGNAL_LEN), return_loss=False)
    assert out["seg_logits"].shape == (2, NUM_CLASSES, SIGNAL_LEN)


def test_invalid_mode():
    with pytest.raises(ValueError):
        DeepFCNHead(
            in_channels=512,
            channels=CHANNELS,
            num_classes=NUM_CLASSES,
            mode="mid_res",
        )
