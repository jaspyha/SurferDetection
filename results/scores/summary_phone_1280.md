Split: phone_1280  (count threshold conf=0.25, IoU=0.5)

| method | mAP50 | count err | bias | false det/img | recall | s/img |
|---|---|---|---|---|---|---|
| m2net_zdce | - | 3.01 | -0.14 | 2.64 | 0.370 | 1.387 |
| zdce_m2net | - | 3.08 | -0.10 | 2.69 | 0.365 | 1.449 |
| m2net | - | 2.93 | 0.93 | 3.30 | 0.460 | 1.162 |
| zerodce_ft_e045 | - | 3.16 | -0.03 | 2.77 | 0.363 | 0.447 |
| zerodce_pre | - | 3.81 | 1.58 | 4.59 | 0.315 | 0.464 |
| baseline | - | 3.03 | 1.01 | 3.40 | 0.457 | 0.000 |
| clahe | - | 4.25 | 2.44 | 4.85 | 0.450 | 0.275 |
| glare | - | 3.05 | 0.97 | 3.36 | 0.455 | 0.676 |
| glare_clahe | - | 4.29 | 2.50 | 4.92 | 0.450 | 0.952 |
| clahe_glare | - | 4.39 | 2.51 | 4.91 | 0.455 | 2.700 |
| tophat | - | 4.07 | -0.26 | 2.90 | 0.282 | 1.487 |

low surfer contrast (48 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| m2net_zdce | 2.35 | -0.81 | 2.21 | 0.391 |
| zdce_m2net | 2.46 | -0.75 | 2.31 | 0.382 |
| m2net | 2.15 | 0.06 | 2.69 | 0.471 |
| zerodce_ft_e045 | 2.60 | -0.60 | 2.48 | 0.378 |
| zerodce_pre | 3.00 | 0.88 | 4.23 | 0.324 |
| baseline | 2.31 | 0.19 | 2.81 | 0.471 |
| clahe | 2.92 | 1.04 | 3.71 | 0.462 |
| glare | 2.38 | 0.12 | 2.79 | 0.462 |
| glare_clahe | 3.00 | 1.17 | 3.83 | 0.462 |
| clahe_glare | 3.10 | 1.23 | 3.88 | 0.466 |
| tophat | 3.50 | -1.88 | 1.94 | 0.231 |

high surfer contrast (48 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| m2net_zdce | 3.67 | 0.54 | 3.06 | 0.342 |
| zdce_m2net | 3.71 | 0.54 | 3.06 | 0.342 |
| m2net | 3.71 | 1.79 | 3.92 | 0.446 |
| zerodce_ft_e045 | 3.71 | 0.54 | 3.06 | 0.342 |
| zerodce_pre | 4.62 | 2.29 | 4.96 | 0.304 |
| baseline | 3.75 | 1.83 | 3.98 | 0.440 |
| clahe | 5.58 | 3.83 | 6.00 | 0.435 |
| glare | 3.73 | 1.81 | 3.94 | 0.446 |
| glare_clahe | 5.58 | 3.83 | 6.00 | 0.435 |
| clahe_glare | 5.67 | 3.79 | 5.94 | 0.440 |
| tophat | 4.65 | 1.35 | 3.85 | 0.348 |

glare images (2 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| m2net_zdce | 1.00 | 1.00 | 3.00 | 0.333 |
| zdce_m2net | 0.50 | 0.50 | 2.50 | 0.333 |
| m2net | 1.00 | 1.00 | 3.00 | 0.333 |
| zerodce_ft_e045 | 2.00 | 2.00 | 4.50 | 0.167 |
| zerodce_pre | 7.00 | 7.00 | 9.00 | 0.333 |
| baseline | 2.00 | 2.00 | 4.50 | 0.167 |
| clahe | 4.50 | 4.50 | 7.00 | 0.167 |
| glare | 2.00 | 2.00 | 4.50 | 0.167 |
| glare_clahe | 7.50 | 7.50 | 10.00 | 0.167 |
| clahe_glare | 4.50 | 4.50 | 7.50 | 0.000 |
| tophat | 2.50 | -2.50 | 0.50 | 0.000 |

no-glare images (94 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| m2net_zdce | 3.05 | -0.16 | 2.63 | 0.370 |
| zdce_m2net | 3.14 | -0.12 | 2.69 | 0.365 |
| m2net | 2.97 | 0.93 | 3.31 | 0.462 |
| zerodce_ft_e045 | 3.18 | -0.07 | 2.73 | 0.365 |
| zerodce_pre | 3.74 | 1.47 | 4.50 | 0.315 |
| baseline | 3.05 | 0.99 | 3.37 | 0.462 |
| clahe | 4.24 | 2.39 | 4.81 | 0.454 |
| glare | 3.07 | 0.95 | 3.34 | 0.459 |
| glare_clahe | 4.22 | 2.39 | 4.81 | 0.454 |
| clahe_glare | 4.38 | 2.47 | 4.85 | 0.462 |
| tophat | 4.11 | -0.21 | 2.95 | 0.286 |
