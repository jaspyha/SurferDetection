Split: phone_b  (count threshold conf=0.25, IoU=0.5)

| method | mAP50 | count err | bias | false det/img | recall | s/img |
|---|---|---|---|---|---|---|
| m2net_zdce | - | 2.35 | -1.23 | 1.29 | 0.427 | 4.586 |
| zdce_m2net | - | 2.28 | -1.20 | 1.27 | 0.438 | 1.392 |
| m2net | - | 2.09 | -0.64 | 1.54 | 0.505 | 15.872 |
| zerodce_ft_e045 | - | 2.28 | -1.18 | 1.26 | 0.445 | 1.345 |
| zerodce_pre | - | 2.35 | 0.06 | 2.66 | 0.410 | 1.335 |
| baseline | - | 2.04 | -0.65 | 1.55 | 0.500 | 0.000 |
| clahe | - | 2.26 | -0.09 | 2.05 | 0.512 | 0.681 |
| glare | - | 2.05 | -0.64 | 1.56 | 0.500 | 1.049 |
| glare_clahe | - | 2.22 | -0.07 | 2.07 | 0.512 | 1.664 |
| clahe_glare | - | 2.35 | -0.12 | 2.05 | 0.505 | 3.817 |
| tophat | - | 3.02 | -1.98 | 1.19 | 0.280 | 1.412 |

low surfer contrast (48 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| m2net_zdce | 2.75 | -1.96 | 1.12 | 0.378 |
| zdce_m2net | 2.69 | -1.98 | 1.10 | 0.378 |
| m2net | 2.35 | -1.44 | 1.33 | 0.441 |
| zerodce_ft_e045 | 2.69 | -1.94 | 1.08 | 0.391 |
| zerodce_pre | 2.54 | -0.67 | 2.52 | 0.357 |
| baseline | 2.25 | -1.46 | 1.35 | 0.433 |
| clahe | 2.52 | -1.02 | 1.77 | 0.437 |
| glare | 2.27 | -1.44 | 1.38 | 0.433 |
| glare_clahe | 2.44 | -0.98 | 1.81 | 0.437 |
| clahe_glare | 2.65 | -1.06 | 1.75 | 0.433 |
| tophat | 3.69 | -3.23 | 0.73 | 0.202 |

high surfer contrast (48 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| m2net_zdce | 1.96 | -0.50 | 1.46 | 0.489 |
| zdce_m2net | 1.88 | -0.42 | 1.44 | 0.516 |
| m2net | 1.83 | 0.17 | 1.75 | 0.587 |
| zerodce_ft_e045 | 1.88 | -0.42 | 1.44 | 0.516 |
| zerodce_pre | 2.17 | 0.79 | 2.79 | 0.478 |
| baseline | 1.83 | 0.17 | 1.75 | 0.587 |
| clahe | 2.00 | 0.83 | 2.33 | 0.609 |
| glare | 1.83 | 0.17 | 1.75 | 0.587 |
| glare_clahe | 2.00 | 0.83 | 2.33 | 0.609 |
| clahe_glare | 2.06 | 0.81 | 2.35 | 0.598 |
| tophat | 2.35 | -0.73 | 1.65 | 0.380 |

glare images (2 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| m2net_zdce | 3.00 | -3.00 | 0.00 | 0.000 |
| zdce_m2net | 2.50 | -2.50 | 0.00 | 0.167 |
| m2net | 2.50 | -2.50 | 0.00 | 0.167 |
| zerodce_ft_e045 | 3.00 | -3.00 | 0.00 | 0.000 |
| zerodce_pre | 3.00 | -3.00 | 0.00 | 0.000 |
| baseline | 3.00 | -3.00 | 0.00 | 0.000 |
| clahe | 2.50 | -2.50 | 0.00 | 0.167 |
| glare | 3.00 | -3.00 | 0.00 | 0.000 |
| glare_clahe | 2.50 | -2.50 | 0.00 | 0.167 |
| clahe_glare | 2.50 | -2.50 | 0.00 | 0.167 |
| tophat | 3.00 | -3.00 | 0.00 | 0.000 |

no-glare images (94 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| m2net_zdce | 2.34 | -1.19 | 1.32 | 0.433 |
| zdce_m2net | 2.28 | -1.17 | 1.30 | 0.442 |
| m2net | 2.09 | -0.60 | 1.57 | 0.510 |
| zerodce_ft_e045 | 2.27 | -1.14 | 1.29 | 0.452 |
| zerodce_pre | 2.34 | 0.13 | 2.71 | 0.416 |
| baseline | 2.02 | -0.60 | 1.59 | 0.507 |
| clahe | 2.26 | -0.04 | 2.10 | 0.517 |
| glare | 2.03 | -0.59 | 1.60 | 0.507 |
| glare_clahe | 2.21 | -0.02 | 2.12 | 0.517 |
| clahe_glare | 2.35 | -0.07 | 2.10 | 0.510 |
| tophat | 3.02 | -1.96 | 1.21 | 0.284 |
