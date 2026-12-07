# LUDB 1/16 boundary localization (seed 0)

Mean absolute onset/offset error in milliseconds (lower is better).
Matching: greedy temporal IoU ≥ 0.1 within each wave class; MAE on matched pairs only @ 250 Hz.

| Model | P onset | P offset | QRS onset | QRS offset | T onset | T offset | Detection macro F1 | Match rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FCN | 26.18 | 25.57 | 22.33 | 22.06 | 28.37 | 26.03 | 0.945 | 0.926 |
| R-U-Net supervised | 9.87 | 9.97 | 7.31 | 8.12 | 17.76 | 14.51 | 0.957 | 0.961 |
| R-U-Net MT | 9.42 | 9.05 | 6.66 | 7.15 | 16.78 | 13.90 | 0.965 | 0.983 |
| R-U-Net Boundary MT | 8.89 | 9.44 | 6.75 | 7.00 | 15.16 | 12.70 | 0.961 | 0.983 |
