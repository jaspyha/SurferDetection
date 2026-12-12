Split: valid  (count threshold conf=0.25, IoU=0.5)

| method | mAP50 | count err | bias | false det/img | recall | s/img |
|---|---|---|---|---|---|---|
| zerodce_ft_e060 | 0.849 | 1.09 | 0.23 | 2.24 | 0.786 | 0.015 |
| zerodce_ft_e045 | 0.856 | 0.88 | 0.23 | 2.23 | 0.787 | 0.015 |
| zerodce_pre | 0.786 | 1.51 | 0.30 | 2.63 | 0.752 | 0.017 |
| baseline | 0.871 | 0.89 | 0.56 | 2.37 | 0.807 | 0.000 |

low surfer contrast (351 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| zerodce_ft_e060 | 1.45 | 0.05 | 2.13 | 0.750 |
| zerodce_ft_e045 | 1.07 | 0.16 | 2.13 | 0.762 |
| zerodce_pre | 1.87 | -0.02 | 2.50 | 0.696 |
| baseline | 1.04 | 0.60 | 2.34 | 0.790 |

high surfer contrast (389 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| zerodce_ft_e060 | 0.76 | 0.40 | 2.35 | 0.812 |
| zerodce_ft_e045 | 0.71 | 0.29 | 2.32 | 0.805 |
| zerodce_pre | 1.19 | 0.58 | 2.75 | 0.792 |
| baseline | 0.75 | 0.52 | 2.40 | 0.819 |

glare images (241 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| zerodce_ft_e060 | 1.00 | 0.75 | 3.12 | 0.768 |
| zerodce_ft_e045 | 0.98 | 0.49 | 3.04 | 0.750 |
| zerodce_pre | 1.13 | 0.73 | 3.38 | 0.740 |
| baseline | 1.03 | 0.77 | 3.16 | 0.765 |

no-glare images (499 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| zerodce_ft_e060 | 1.13 | -0.02 | 1.82 | 0.796 |
| zerodce_ft_e045 | 0.83 | 0.10 | 1.84 | 0.808 |
| zerodce_pre | 1.69 | 0.09 | 2.27 | 0.759 |
| baseline | 0.82 | 0.45 | 1.99 | 0.829 |
