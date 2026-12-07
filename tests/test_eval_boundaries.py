"""Unit tests for baseline/eval_boundaries.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "baseline"))

from eval_boundaries import (  # noqa: E402
    detection_rates,
    evaluate_run,
    load_pred_gt_arrays,
    mask_to_segments,
    match_segments,
    samples_to_ms,
)


def _paint(length: int, spans: list[tuple[int, int, int]]) -> np.ndarray:
    mask = np.zeros(length, dtype=np.int64)
    for cls, start, end in spans:
        mask[start : end + 1] = cls
    return mask


def test_samples_to_ms_at_250hz():
    assert samples_to_ms(3.0) == pytest.approx(12.0)
    assert samples_to_ms(2.0) == pytest.approx(8.0)


def test_mask_to_segments_extracts_waves():
    mask = _paint(40, [(1, 5, 9), (2, 12, 18), (3, 22, 30)])
    segs = mask_to_segments(mask)
    assert segs == [(1, 5, 9), (2, 12, 18), (3, 22, 30)]


def test_match_and_mae_known_offsets():
    gt = _paint(50, [(1, 10, 20)])
    pred = _paint(50, [(1, 13, 22)])  # onset +3, offset +2
    report = evaluate_run(pred[None, :], gt[None, :], match_iou=0.1)
    p = report["boundary_mae"]["P"]
    assert p["onset"]["n"] == 1
    assert p["onset"]["mae_samples"] == pytest.approx(3.0)
    assert p["onset"]["mae_ms"] == pytest.approx(12.0)
    assert p["offset"]["mae_samples"] == pytest.approx(2.0)
    assert p["offset"]["mae_ms"] == pytest.approx(8.0)
    assert report["detection_per_class"]["P"]["f1"] == pytest.approx(1.0)


def test_miss_and_false_positive_f1():
    gt = _paint(40, [(2, 5, 10), (2, 20, 25)])
    pred = _paint(40, [(2, 5, 10)])  # miss second QRS
    pairs, unmatched_gt, unmatched_pred = match_segments(
        mask_to_segments(gt), mask_to_segments(pred), 2, 0.1
    )
    assert len(pairs) == 1
    assert len(unmatched_gt) == 1
    assert len(unmatched_pred) == 0

    report = evaluate_run(pred[None, :], gt[None, :])
    qrs = report["detection_per_class"]["QRS"]
    assert qrs["n_tp"] == 1
    assert qrs["n_fn"] == 1
    assert qrs["n_fp"] == 0
    assert qrs["recall"] == pytest.approx(0.5)
    assert qrs["precision"] == pytest.approx(1.0)
    assert qrs["f1"] == pytest.approx(2 / 3)

    # Extra pred segment -> FP
    pred_fp = _paint(40, [(2, 5, 10), (2, 20, 25), (2, 30, 34)])
    report_fp = evaluate_run(pred_fp[None, :], gt[None, :])
    assert report_fp["detection_per_class"]["QRS"]["n_fp"] == 1


def test_detection_rates_helper():
    rates = detection_rates(2, 1, 1)
    assert rates["precision"] == pytest.approx(2 / 3)
    assert rates["recall"] == pytest.approx(2 / 3)
    assert rates["f1"] == pytest.approx(2 / 3)


def test_load_pred_gt_arrays(tmp_path: Path):
    pred = np.zeros((2, 16), dtype=np.uint8)
    gt = np.zeros((2, 16), dtype=np.uint8)
    pred[0, 2:5] = 1
    gt[0, 2:6] = 1
    pred_path = tmp_path / "pred.npy"
    gt_path = tmp_path / "gt.npy"
    np.save(pred_path, pred)
    np.save(gt_path, gt)
    p, g = load_pred_gt_arrays(pred_path, gt_path)
    assert p.shape == (2, 16)
    assert g.dtype == np.int64
