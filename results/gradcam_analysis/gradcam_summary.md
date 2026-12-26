# Grad-CAM compared with the defect masks

Additional analysis of the five tested MobileNetV2 models. It does not change the classification result.
Split fingerprint: 687eb6f36342ad13

## All 70 defective test images

| Measure | Own mask | Masks of other images |
|---|---|---|
| Strongest cell touches the defect | 63 of 70 = 90.0% (95% interval 80.8% to 95.1%) | 44.0% |
| Centre of the strongest cell is on the defect | 38.6% | 15.2% |
| Share of the heat on the defect | 14.4% | 10.3% |
| IoU of the hot area and the mask | 0.150 | 0.091 |

On average, a defect covers 3.4% of the picture, so evenly spread heat would put that share on it.
A perfect heatmap on this coarse grid would reach a mean IoU of 0.405.

Rule set before the analysis: 'the models respond near the defect' is supported only if the interval for the
strongest cell lies above the value for other masks, and more heat falls on the image's own mask.
**Result: supported.**

## Each round

| Round | Strongest cell touches defect | Cell centre on defect | Heat on defect | IoU |
|---|---|---|---|---|
| 1 | 14 of 14 (100%) | 50% | 12.4% | 0.141 |
| 2 | 12 of 14 (86%) | 43% | 16.1% | 0.159 |
| 3 | 14 of 14 (100%) | 36% | 17.5% | 0.176 |
| 4 | 10 of 14 (71%) | 21% | 7.6% | 0.086 |
| 5 | 13 of 14 (93%) | 43% | 18.5% | 0.188 |

## Each defect type

| Type | Strongest cell touches defect | Cell centre on defect | Heat on defect | IoU |
|---|---|---|---|---|
| crack | 18 of 18 (100%) | 67% | 30.8% | 0.282 |
| cut | 15 of 17 (88%) | 18% | 4.7% | 0.055 |
| hole | 14 of 18 (78%) | 17% | 7.7% | 0.091 |
| print | 16 of 17 (94%) | 53% | 13.9% | 0.168 |

## Defective images where the strongest cell misses the defect

- Round 2: test/hole/002.png, heat on defect 4.1%, IoU 0.050
- Round 2: test/hole/007.png, heat on defect 1.3%, IoU 0.014
- Round 4: test/cut/012.png, heat on defect 4.2%, IoU 0.049
- Round 4: test/hole/009.png, heat on defect 5.2%, IoU 0.059
- Round 4: test/hole/010.png, heat on defect 6.5%, IoU 0.070
- Round 4: test/print/010.png, heat on defect 12.6%, IoU 0.146
- Round 5: test/cut/000.png, heat on defect 2.5%, IoU 0.027

## Good images

40 good images have no mask, so nothing is measured on them. Empty heatmaps: 34.
An empty heatmap means that no area raised the 'defective' score. Every other heatmap is scaled to its own
maximum, so strong colour on a good image does not mean that the model saw a defect.

## What this can and cannot show

Grad-CAM shows which areas raised the 'defective' score. Each cell covers 1/7 of the picture's width and
height, so the heatmap can support 'the model responds near the defect', never an exact outline.
It is not a segmentation, and these numbers must not be compared with segmentation results.
