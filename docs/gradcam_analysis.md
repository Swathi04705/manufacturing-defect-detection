# Grad-CAM and defect mask analysis

An additional analysis, separate from the classification experiment. It asks one question: **do the five tested
models respond near the real defect?** It trains nothing and only reads the models, split, images, masks and
test results. All output goes to `results/gradcam_analysis/`.

This plan was written on 25 December 2026, before any heatmap of a hazelnut test image was made.

## Method

1. Each test image is analysed only by the model that never trained on it, as in the classification test.
2. The prediction is repeated and must match the saved test result, otherwise the script stops.
3. Grad-CAM is computed for the 'defective' score with `grad_cam()` from the hardware checkpoint. It uses the last
   convolution layer, which divides the picture into 7 x 7 cells, each about 146 x 146 pixels of the original.
4. The heatmap is enlarged to 1024 x 1024 and compared with the ground-truth mask.

## Measures

| Measure | Question |
|---|---|
| Strongest cell touches the defect (main measure) | Is the strongest response at the defect? |
| Centre of the strongest cell is on the defect | The same, but stricter |
| Share of the heat on the defect | How much of the response is on the defect? |
| IoU of the hot area (above half of the maximum) and the mask | How well do the areas overlap? |

Numbers alone can mislead, so each one has a comparison:

- **Masks of other images.** The same heatmap is compared with the other 13 defect masks of its round. A model
  that always looks at the middle of the nut would score equally well there.
- **Best possible IoU.** A perfect heatmap on 7 x 7 cells still cannot follow a thin crack, so its IoU is shown.

## Rule for the conclusion

'The models respond near the defect' is supported only if, over all 70 defective images, the 95% interval for the
main measure lies above the value for other masks, and more heat falls on the image's own mask than on the others.

## Limits

- Grad-CAM is not a segmentation. It never outlines a defect, and its scores must not be compared with
  segmentation results or with the localisation measures of the MVTec AD benchmark.
- Heatmaps are scaled per image, so colours cannot be compared between images.
- Good images have no mask. Their heatmaps are shown but not measured, and many may be empty.
- A result near the defect supports the classifier's behaviour but does not prove how it decides.
- The analysis does not change the classification result, and no setting may be changed because of it.

## Result

The rule was met. The strongest cell touched the defect in 63 of 70 images (90.0%, 95% interval 80.8% to 95.1%),
against 44.0% for the masks of other images. Of the heat, 14.4% fell on the defect, against 10.3%. The mean IoU was
0.150, where 0.405 was the best possible. The models respond near the defects, but they do not outline them.
