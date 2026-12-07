# LUDB 1/16 boundary localization metrics

Complementary to pixel Mean IoU: how accurately each model places P / QRS / T
**onsets and offsets**.

## Protocol

- Dataset / split: LUDB label fraction **1/16**, seed **0**, 474 test windows.
- Sampling rate: **250 Hz** → 1 sample = 4 ms.
- Segment extraction: contiguous non-background runs labeled P (1), QRS (2), T (3).
- Matching: within each class, greedy max temporal IoU; accept if IoU ≥ **0.1**.
- Onset / offset error: mean absolute error on matched pairs only,
  `error_ms = |t_hat - t| * 1000 / 250`.
- Detection: per-class precision / recall / F1 from matched (TP), unmatched
  predictions (FP), and unmatched ground truth (FN). Table reports macro F1
  and overall match rate vs GT segments.

No retraining: metrics are computed from saved test predictions.

## How to regenerate

```bash
# Supervised FCN (from prediction export)
python baseline/eval_boundaries.py \
  --pred predictions_groundtruths/predicted_labels/supervised_fcn.npy \
  --gt predictions_groundtruths/ground_truth_labels.npy \
  --out baseline/results/resnet18_scratch_fcn_ludb_1over16/boundary_metrics.json

# Supervised U-Net / MT / Boundary MT (from run dirs)
python baseline/eval_boundaries.py \
  --run-dir baseline/exps/resnet18/scratch_unet/ludb/1over16 \
  --out baseline/results/resnet18_scratch_unet_ludb_1over16/boundary_metrics.json
python baseline/eval_boundaries.py \
  --run-dir baseline/exps/resnet18/mean_teacher_unet/ludb/1over16 \
  --out baseline/results/resnet18_mean_teacher_unet_ludb_1over16/boundary_metrics.json
python baseline/eval_boundaries.py \
  --run-dir baseline/exps/resnet18/mean_teacher_boundary_unet/ludb/1over16 \
  --out baseline/results/resnet18_mean_teacher_boundary_unet_ludb_1over16/boundary_metrics.json

python baseline/build_boundary_localization_table.py
```

## Outputs

- `ludb_1over16_boundary_localization.csv`
- `ludb_1over16_boundary_localization.md`

## Notes

- FCN metrics come from `predictions_groundtruths/` (no local FCN run dir).
- Supervised U-Net / MT / Boundary MT metrics come from `baseline/exps/.../test_outputs.npy`.
  Export `supervised_unet.npy` differs slightly from the local scratch U-Net run
  (decoder/checkpoint lineage); the table uses the exps run so MT and Boundary MT
  share the same evaluation path.
- Seed-0 sanity check (recomputed): T onset MAE 16.78 → 15.16 ms (−1.62);
  T offset MAE 13.90 → 12.70 ms (−1.20), matching the Phase-2 README deltas.
