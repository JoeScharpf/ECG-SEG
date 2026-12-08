# Decoder gain audit (FCN → U-Net on LUDB 1/16)

Explain the supervised jump **FCN ~0.666 → U-Net ~0.818** MeanIoU under
matched training. Goal: separate **skip features**, **decoder depth**,
**high-resolution convolution**, and **progressive multi-resolution refinement**.

All ablation numbers below are **seed 0** unless noted. Paper Table 2 may show
rounded or multi-seed averages (e.g. FCN 67.3 vs seed-0 66.61); keep seed-0
rows comparable when adding new cells.

## Protocol checklist (static)

| Check | Status |
|-------|--------|
| Same MeanIoU metric (`num_classes: 4`, `include_background: true`) | OK |
| Same LUDB 1/16 labeled / valid / test CSVs | OK |
| Same filters, `random_resize_crop`, standardize | OK |
| Same optimizer / epochs / LR / batch | OK |
| Checkpoint = `best-MeanIoU` on validation | OK |
| Paper FCN reproduce | OK — this repo **0.6661** vs SemiSegECG Scratch ~**67.3%** |
| U-Net seed robustness | OK — **0.8178 ± 0.0024** (3-seed) |
| Final logit length | OK — both `(B, 4, 2500)` |
| Pre-interpolate resolution | Differs (see below) |
| Param-matched / no-skip / deep / high-res controls | OK (seed 0 deep + highres complete) |

## Locked baselines (do not re-run)

| Cell | Config | Best valid MeanIoU | Test MeanIoU |
|------|--------|-------------------:|-------------:|
| FCN (paper-style) | `scratch.yaml` | 0.6672 | **0.6661** |
| U-Net full | `scratch_unet.yaml` | 0.8171 (seed0) | **0.8197** / 3-seed **0.8178±0.0024** |

## Encoder feature lengths (T=2500 input)

Verified: `[625, 313, 157, 79]` for stages 0..3. No-skip U-Net ends at **625**
before `EncoderDecoder` interpolates to 2500.

## Structural differences

| | FCN | U-Net full |
|--|-----|------------|
| Encoder maps used | deepest only (`in_index: 3`) | all four + skips |
| Raw head length (T=2500 input) | 79 | 625 |
| Upsample to full length | ~32× | ~4× |
| Head params | ~0.20M | ~1.03M |
| Total trainable | ~4.04M | ~4.88M (~1.21×) |

## Diagnostic cells (seed 0)

| Cell | Config | Intent |
|------|--------|--------|
| U-Net no-skip | `scratch_unet_noskip.yaml` (`use_skips: false`) | Progressive upsample 79→157→313→625; no skip concat |
| Wide FCN | `scratch_fcn_wide.yaml` | Head params ≈ full U-Net head; still deepest-only |
| Deep FCN | `scratch_fcn_deep.yaml` | Same 3× DoubleConv (512→256→128→64) all at T=79 |
| High-res Deep FCN | `scratch_fcn_highres_deep.yaml` | Same DoubleConvs after one upsample to **T=625** |

All three of Deep FCN / High-res Deep FCN / no-skip share depth and channel
schedule; only **where** upsampling happens differs. Parameter matching does
not match FLOPs or receptive field; acknowledge that when interpreting.

Launcher:

```bash
bash scripts/run_decoder_audit.sh --variant noskip --gpus 0
bash scripts/run_decoder_audit.sh --variant fcn_wide --gpus 0
bash scripts/run_decoder_audit.sh --variant deep_fcn --gpus 0
bash scripts/run_decoder_audit.sh --variant highres_fcn --gpus 0
```

## Pre-registered interpretation (valid MeanIoU first)

Locked thresholds before looking at test:

- **≈** = within **0.01** of the reference cell
- **≫ gap closed** = within **0.02** of full U-Net seed0 valid (0.8171)
- **failed to close** = within **0.02** of FCN valid (0.6672)

| If… | Conclude… |
|-----|-----------|
| Full U-Net ≫ no-skip ≈ FCN | **Skip features** drive most of the gain |
| Full U-Net ≈ no-skip ≫ FCN | **Progressive upsample / decoder depth**, not skip content |
| Wide FCN ≈ full U-Net | Original FCN was **underpowered**; U-Net less “special” |
| Wide FCN mid; U-Net still clearly higher | Capacity helps some; **multi-scale path still matters** |
| Deep FCN ≈ no-skip | Extra depth at coarse T explains most of the gain |
| High-res Deep FCN ≈ no-skip; Deep FCN fails | Higher-resolution refinement matters more than depth at T=79 |
| Both Deep and High-res fail vs no-skip | **Progressive** multi-resolution refinement appears important |

## Results (gpu2 seed 0)

| Cell | Head params | Conv length(s) | Best valid MeanIoU | Test MeanIoU |
|------|------------:|----------------|-------------------:|-------------:|
| FCN | ~197k | 79 | 0.6672 | 0.6661 |
| Wide FCN | 1,035,268 | 79 | **0.6718** @ ep 66 | **0.6741** |
| Deep FCN | 776,196 | 79 | **0.6691** @ ep 96 | **0.6728** |
| High-res Deep FCN | 776,196 | 625 | **0.6824** @ ep 72 | **0.6846** |
| U-Net no-skip | 776,196 | 79→157→313→625 | **0.7986** @ ep 95 | **0.8009** |
| U-Net full | ~1,034k | progressive + skips | 0.8171 | 0.8197 |


## Interpretation so far (pre-registered thresholds)

| Observation | Conclusion |
|-------------|------------|
| No-skip **0.799** vs FCN **0.666** (+~0.13) | Progressive upsample + deeper decoder closes most of the FCN→U-Net gap |
| Full U-Net **0.818** vs no-skip **0.799** (−~0.018 valid) | Skip features add the remaining ~2 MeanIoU points |
| Wide FCN **0.674** vs FCN **0.666** (+~0.008) | Head capacity alone at the coarsest grid does not explain the jump |
| Wide FCN still **~0.13** below no-skip | Coarse prediction length (79 vs 625) matters, not just param count |
| Deep FCN **0.673** ≈ Wide FCN | Extra depth at T=79 does not explain the jump |
| High-res Deep FCN **0.685** still ~0.12 below no-skip | Convolving at T=625 alone is not enough |
| No-skip **0.801** ≫ Deep / High-res | Progressive multi-resolution refinement appears necessary |

**Claim:** On LUDB 1/16 supervised, SemiSegECG’s lightweight deepest-only FCN head
underperforms because it predicts on a very coarse temporal grid (79 samples)
with a single upsample. Matching decoder depth at T=79 (Deep FCN) or refining
at T=625 after one upsample (High-res Deep FCN) stays near ~0.67–0.69. A
U-Net-style progressive decoder recovers most of the gain (~0.67→~0.80) even
without skip connections; encoder skip features account for the remaining
~0.02 MeanIoU to the full U-Net (~0.82). Widening the FCN head to match U-Net
decoder params does not close the gap. Parameter matching does not imply
matched FLOPs or receptive fields.
