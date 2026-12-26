# Anomaly detection comparison (PatchCore)

Question: **does a method that learns only from good nuts find the defect type that the classifier mostly missed?**

This plan was approved on 25 December 2026, before PatchCore scored any test image. It is protocol A in
`evaluation_protocol.md`, the official MVTec AD protocol. It is separate from the five-fold and unseen-defect
experiments, which it only reads.

## Method

PatchCore (Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022) describes each photo with
784 patches, using two middle layers of a fixed WideResNet-50. It keeps the 1% of all good patches that represent
them best. A test patch far from everything in this memory gets a high score, and the highest patch score is the
image score. Nothing is trained by gradient descent.

Settings follow the authors' released code: layers 2 and 3, 3 x 3 neighbourhoods, 1,024 numbers per patch, nearest
neighbour distance, Gaussian smoothing of 4. Two differences from the published experiment:

- The whole photo is resized to 224 x 224, instead of cropping the edges.
- The paper describes an extra weighting of the image score. The authors' published configuration uses the plain
  highest patch score, and so does this project.

## Protocol

1. **Learning:** the 391 good images of the official training folder.
2. **Threshold:** each good training image is scored by a memory built without any photo of the same nut (5 parts, from
   the groups in the split file). The threshold is the 95th percentile, so about 5% false alarms are expected.
3. **Test:** the official test folder once, unchanged: 40 good and 70 defective images.

No best F1 from the test set is reported, because it would use the test labels to choose the threshold.

## Measures

- **Image level (main):** AUROC with a bootstrap interval. At the threshold: recall, false alarms, precision and F1.
- **Pixel level (separate):** pixel AUROC, and PRO up to a 30% false positive rate, at 224 x 224 pixels.
- **By type:** defects found, next to the classifier's results on the same images. The approaches learned from
  different things, so this is a description and not a ranking.

## Rule for the main question

PatchCore helps with the unknown type 'print' only if both are true:

1. It finds significantly more of the same 17 images than the classifier with print hidden (exact McNemar, p < 0.05).
2. It raises at most 4 false alarms on the 40 good images.

## Limits

- WideResNet-50 is larger than MobileNetV2, so a difference cannot be credited to the method alone.
- The test images, and the classifier's 5 of 17 for print, were known before this plan was written.
- test/good/011.png may show the same nut as five training photos. The official protocol keeps them.
- 17 print images and 40 good images give wide intervals. One product and one camera setup.

## Result

The rule was met: PatchCore found 17 of 17 print images, against 5 of 17 for the classifier with print hidden
(p = 0.0005), with no false alarms.

| Measure | Result |
|---|---|
| Defects found | 70 of 70 (95% interval 94.8% to 100%) |
| False alarms on good images | 0 of 40 (0% to 8.8%) |
| Image AUROC | 1.000 |
| Pixel AUROC | 0.989 |
| PRO up to a 30% false positive rate | 0.956 |
