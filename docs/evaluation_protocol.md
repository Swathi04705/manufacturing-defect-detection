# Evaluation protocols: official benchmark and our experiment

This project uses MVTec AD in two separate ways. Their results answer different questions, so they
must be reported in separate tables and never ranked against each other.

| | A. Official MVTec AD protocol | B. Our supervised cross-validation |
|---|---|---|
| Question | Can a model flag anomalies after seeing only good parts? | Can a model separate good from defective hazelnuts after seeing examples of both? |
| Task | Unsupervised anomaly detection | Supervised binary classification |
| Training images | Official training folder, good images only | Official training folder plus four of five test folds |
| Defective images in training | None | Yes, from the four training folds |
| Test images | The whole official test folder, unchanged | One held-out fold at a time, five times |
| Choosing the threshold | Without using test images | On validation images inside the training folds only |
| Main measures | Image ROC-AUC, plus localisation measures | Defect recall, precision, F1, ROC-AUC, confusion matrix |
| Comparable with published MVTec AD results | Yes, if followed exactly | **No** |
| Status | Later phase | First experiment |

For hazelnut, the official data has 391 good training images and 110 test images: 40 good and 70
defective, in 4 defect groups [1].

## Rules that keep them separate

1. Protocol A uses the official folders exactly as published. No defective image is used for training,
   model selection or threshold selection.
2. Protocol B saves its folds to a file with a fixed seed. Near-duplicate images stay in one fold.
3. A model trained under B is never evaluated or reported under A, because it has seen official test
   images.
4. Each result file, table and figure is labelled with its protocol.

## Text for the academic report

> The official MVTec AD protocol is designed for unsupervised anomaly detection: models are trained
> only on defect-free images and evaluated on a fixed test set. Our primary experiment instead
> addresses supervised binary classification, which requires defective training examples. As the
> dataset provides defective images only in its test set, we partitioned that set into five stratified
> folds and, in each round, used four folds together with the official training images for model
> development and the remaining fold for testing. This departs from the official protocol.
> Consequently, our supervised results are not comparable with published MVTec AD benchmark results
> and are reported separately from any experiment that follows the official protocol.

## Limitations to state

- 70 defective images give uncertain estimates, so report the variation across folds.
- Most good training images come from the official training folder, while all defective ones come from
  the test folder. A model could learn differences between the folders instead of defects.
- Protocol B measures detection of known defect types. The planned test that hides one defect type
  during training addresses unseen types.
- The results apply to hazelnuts only.

## Reference

[1] P. Bergmann, M. Fauser, D. Sattlegger and C. Steger, "MVTec AD: A Comprehensive Real-World Dataset
for Unsupervised Anomaly Detection", CVPR 2019.
[Paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.pdf),
[dataset page](https://www.mvtec.com/company/research/datasets/mvtec-ad). The dataset is licensed
CC BY-NC-SA 4.0, for non-commercial use.
