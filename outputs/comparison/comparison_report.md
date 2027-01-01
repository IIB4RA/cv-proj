# Three-seed validation

All values in this table are NEW runs; historical results are in historical_comparison.csv.
mIoU and Dice are fractions (0–1); coverage is percentage points; SD is sample SD (n−1).

| Method | Completed | mIoU mean ± SD | Dice mean ± SD | Coverage error mean ± SD | Within 5 pp (%) mean ± SD | Seconds/image mean ± SD |
|---|---:|---|---|---|---|---|
| random_forest | 3/3 | 0.183066 ± 0.000479 | 0.273466 ± 0.000367 | 9.754814 ± 0.198674 | 35.686275 ± 1.480360 | 0.459495 ± 0.070796 |
| rf_prior | 3/3 | 0.229126 ± 0.001071 | 0.303331 ± 0.001521 | 12.811573 ± 0.135195 | 28.431373 ± 0.679236 | 0.495800 ± 0.124023 |
| kmeans | 3/3 | 0.217949 ± 0.004640 | 0.304760 ± 0.004041 | 18.947724 ± 2.129077 | 11.960784 ± 3.735796 | 0.106871 ± 0.010091 |
| slic_rf | 3/3 | 0.279754 ± 0.000358 | 0.395447 ± 0.000590 | 10.994849 ± 0.027479 | 29.215686 ± 0.679236 | 0.475358 ± 0.114711 |

Best baseline by mean mIoU: rf_prior
SLIC minus best baseline: 5.063 percentage points.
Deep-reference gap closure G cannot be established without the comparable DeepLabV3+ reference.
