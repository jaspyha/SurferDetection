Split: test_ft_clahe  (count threshold conf=0.25, IoU=0.5)

| method | mAP50 | count err | bias | false det/img | recall | s/img |
|---|---|---|---|---|---|---|
| clahe | 0.865 | 0.87 | 0.34 | 1.47 | 0.868 | 0.009 |

low surfer contrast (177 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| clahe | 1.10 | 0.33 | 1.73 | 0.828 |

high surfer contrast (193 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| clahe | 0.67 | 0.36 | 1.22 | 0.902 |

glare images (103 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| clahe | 0.92 | 0.57 | 1.79 | 0.858 |

no-glare images (267 images)

| method | count err | bias | false det/img | recall |
|---|---|---|---|---|
| clahe | 0.85 | 0.25 | 1.34 | 0.871 |
