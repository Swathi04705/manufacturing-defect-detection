# Anomaly detection on hazelnut: PatchCore

Protocol A, the official MVTec AD protocol: only good training images were learned from, and the whole official
test folder was scored once. The threshold comes from good training images only.

## Image level (main result)

| Measure | Result | 95% interval |
|---|---|---|
| AUROC | 1.0000 | 1.0000 to 1.0000 |
| Defects found (recall) | 70 of 70 = 100.0% | 94.8% to 100.0% |
| False alarms on good images | 0 of 40 = 0.0% | 0.0% to 8.8% |
| Precision | 1.000 | |
| F1 | 1.000 | |

## Pixel level (separate question: where is the defect?)

| Measure | Result |
|---|---|
| Pixel AUROC | 0.9888 |
| PRO, up to a 30% false positive rate | 0.9555 (131 defect regions) |

Measured at 224 x 224 pixels. Pixel AUROC is high for most methods, because most pixels are background.

## Next to the classifier, on the same test images

The columns learned from different things, so this is not a ranking. Only PatchCore follows the official protocol.

| | PatchCore: good nuts only | Classifier with this type hidden | Classifier trained on all types |
|---|---|---|---|
| crack | 18 of 18 | 14 of 18 | 18 of 18 |
| cut | 17 of 17 | 17 of 17 | 17 of 17 |
| hole | 18 of 18 | 17 of 18 | 18 of 18 |
| print | 17 of 17 | 5 of 17 | 17 of 17 |
| False alarms on 40 good images | 0 | 0 | 0 |

## Main question: does it find the unknown type 'print'?

Rule set before testing: it helps if it finds significantly more of the same images (exact McNemar p below 0.05)
with at most 4 false alarms on the good images.
PatchCore 17 of 17, classifier with 'print' hidden 5 of 17, p = 0.0005, false alarms 0.
**Result: it helps.**

## Defects that were missed

None

## False alarms

None

## Limits

- The network is larger than MobileNetV2, so a difference cannot be credited to the method alone.
- The test images were known from the earlier experiments. The method and rule were set before this test.
- test/good/011.png may show the same nut as five training photos. The official protocol keeps them.
- If the AUROC is exactly 1, its bootstrap interval cannot show the uncertainty that remains with 110 images.
- One product and one camera setup.
