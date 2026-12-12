Split: test  (count threshold conf=0.25, IoU=0.5)

| method | mAP50 | count err | bias | false det/img | recall | s/img |
|---|---|---|---|---|---|---|
| m2net_zdce | 0.854 | 0.93 | 0.08 | 1.34 | 0.851 | 0.185 |
| zdce_m2net | 0.855 | 0.89 | 0.06 | 1.33 | 0.851 | 0.170 |
| m2net | 0.879 | 0.88 | 0.47 | 1.48 | 0.882 | 0.173 |
| zerodce_ft_e060 | 0.848 | 0.98 | 0.10 | 1.42 | 0.845 | 0.018 |
| zerodce_ft_e045 | 0.860 | 0.89 | 0.11 | 1.34 | 0.855 | 0.018 |
| zerodce_pre | 0.779 | 1.30 | 0.05 | 1.87 | 0.786 | 0.016 |
| zerodce_ft | 0.848 | 0.98 | 0.10 | 1.42 | 0.845 | 0.019 |
| baseline | 0.881 | 0.86 | 0.47 | 1.45 | 0.885 | 0.000 |
| clahe | 0.806 | 1.08 | 0.39 | 1.95 | 0.816 | 0.007 |
| glare | 0.879 | 0.86 | 0.46 | 1.47 | 0.881 | 0.026 |
| glare_clahe | 0.803 | 1.05 | 0.33 | 1.95 | 0.809 | 0.033 |
| clahe_glare | 0.799 | 1.02 | 0.26 | 1.89 | 0.808 | 0.044 |

low surfer contrast (177 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| m2net_zdce | 1.18 | 0.07 | 1.66 | 0.806 |
| zdce_m2net | 1.12 | 0.07 | 1.65 | 0.806 |
| m2net | 1.15 | 0.64 | 1.86 | 0.851 |
| zerodce_ft_e060 | 1.25 | -0.06 | 1.68 | 0.788 |
| zerodce_ft_e045 | 1.10 | 0.12 | 1.66 | 0.812 |
| zerodce_pre | 1.69 | -0.12 | 2.32 | 0.701 |
| zerodce_ft | 1.25 | -0.06 | 1.68 | 0.788 |
| baseline | 1.12 | 0.64 | 1.82 | 0.856 |
| clahe | 1.38 | 0.51 | 2.27 | 0.784 |
| glare | 1.12 | 0.63 | 1.85 | 0.851 |
| glare_clahe | 1.29 | 0.43 | 2.25 | 0.777 |
| clahe_glare | 1.31 | 0.37 | 2.23 | 0.772 |

high surfer contrast (193 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| m2net_zdce | 0.70 | 0.08 | 1.06 | 0.889 |
| zdce_m2net | 0.68 | 0.06 | 1.03 | 0.890 |
| m2net | 0.63 | 0.32 | 1.12 | 0.909 |
| zerodce_ft_e060 | 0.73 | 0.25 | 1.18 | 0.895 |
| zerodce_ft_e045 | 0.70 | 0.09 | 1.04 | 0.892 |
| zerodce_pre | 0.94 | 0.22 | 1.47 | 0.858 |
| zerodce_ft | 0.73 | 0.25 | 1.18 | 0.895 |
| baseline | 0.62 | 0.32 | 1.10 | 0.910 |
| clahe | 0.81 | 0.28 | 1.65 | 0.844 |
| glare | 0.63 | 0.30 | 1.11 | 0.907 |
| glare_clahe | 0.82 | 0.24 | 1.68 | 0.836 |
| clahe_glare | 0.75 | 0.16 | 1.58 | 0.839 |

glare images (103 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| m2net_zdce | 0.92 | 0.48 | 1.75 | 0.851 |
| zdce_m2net | 0.84 | 0.42 | 1.65 | 0.856 |
| m2net | 0.96 | 0.71 | 1.76 | 0.878 |
| zerodce_ft_e060 | 0.92 | 0.65 | 1.79 | 0.867 |
| zerodce_ft_e045 | 0.85 | 0.45 | 1.67 | 0.857 |
| zerodce_pre | 1.09 | 0.56 | 2.06 | 0.825 |
| zerodce_ft | 0.92 | 0.65 | 1.79 | 0.867 |
| baseline | 0.92 | 0.69 | 1.73 | 0.879 |
| clahe | 1.18 | 0.68 | 2.12 | 0.832 |
| glare | 0.97 | 0.68 | 1.77 | 0.873 |
| glare_clahe | 1.08 | 0.50 | 2.07 | 0.816 |
| clahe_glare | 1.07 | 0.49 | 2.04 | 0.819 |

no-glare images (267 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| m2net_zdce | 0.94 | -0.07 | 1.19 | 0.851 |
| zdce_m2net | 0.91 | -0.07 | 1.20 | 0.850 |
| m2net | 0.85 | 0.38 | 1.37 | 0.884 |
| zerodce_ft_e060 | 1.00 | -0.11 | 1.27 | 0.837 |
| zerodce_ft_e045 | 0.90 | -0.03 | 1.21 | 0.854 |
| zerodce_pre | 1.39 | -0.14 | 1.80 | 0.771 |
| zerodce_ft | 1.00 | -0.11 | 1.27 | 0.837 |
| baseline | 0.83 | 0.39 | 1.34 | 0.888 |
| clahe | 1.04 | 0.28 | 1.88 | 0.810 |
| glare | 0.82 | 0.37 | 1.35 | 0.885 |
| glare_clahe | 1.03 | 0.27 | 1.91 | 0.806 |
| clahe_glare | 1.00 | 0.17 | 1.84 | 0.804 |
