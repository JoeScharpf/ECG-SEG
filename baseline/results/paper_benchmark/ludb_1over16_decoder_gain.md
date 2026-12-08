# LUDB 1/16 supervised decoder-gain ablation (seed 0)

Comparable seed-0 test MeanIoU. Do not mix with multi-seed paper averages in this table.

| Architecture | Head params | Conv length(s) | Test mIoU | Status |
| --- | ---: | --- | ---: | --- |
| FCN | ~197k | 79 | 0.6661 | locked |
| Wide FCN | 1,035,268 | 79 | 0.6741 | locked |
| Deep FCN | 776,196 | 79 | 0.6728 | seed 0 done |
| High-res Deep FCN | 776,196 | 625 | 0.6846 | seed 0 done |
| U-Net no-skip | 776,196 | 79 to 157 to 313 to 625 | 0.8009 | locked |
| Full U-Net | ~1,034k | progressive + skips | 0.8197 | locked |

Protocol: ResNet-18 encoder, supervised LUDB 1/16, 100 epochs, best-MeanIoU on validation.
Deep / High-res Deep FCN use the same 3x DoubleConv channel schedule as no-skip U-Net
(512 to 256 to 128 to 64). High-res refines at T=625 (no-skip final decoder length),
not T=2500. Final logits always interpolated to 2500.

Interpretation: depth at T=79 and convolution at T=625 each stay near FCN/Wide FCN.
Neither approaches no-skip 0.80, so progressive multi-resolution refinement appears
to drive most of the decoder gain. Skip features then add the remaining ~0.02 to full U-Net.
