# Unseen defect type experiment

Question: **can the classifier find a type of defect that it never saw in training?**

This plan was approved on 25 December 2026, before any model of this experiment was trained. The experiment is
separate from the finished five-fold experiment, which it only reads. It belongs to protocol B (supervised) and is
not the official MVTec AD protocol, because the models still train on some defects.

## Design

Each of the 4 defect types is hidden in turn, for all 5 rounds, which gives 20 models. Every run repeats a round of
the five-fold experiment with the same split (`687eb6f36342ad13`), locked settings and seed. The only difference is
that every image of the hidden type is left out of training and validation.

| Part | Content |
|---|---|
| Training | The round's usual training images without the hidden type (30 to 33 defects instead of 42) |
| Validation | The round's usual validation images without the hidden type (10 or 11 defects instead of 14). Chooses epoch and threshold |
| Test | The round's usual 22 test images, including the hidden type |

Each image of a hidden type is tested once, by a model that never saw that type. The model answers only 'good' or
'defective', so 'defective' is correct for an unseen type. It cannot name the type or say that it is new.

| Hidden type | Test images of that type | Good test images |
|---|---|---|
| Crack | 18 | 40 |
| Cut | 17 | 40 |
| Hole | 18 | 40 |
| Print | 17 | 40 |

## Measures

- **Main:** hidden-type images found, for each type, with a 95% Wilson interval, always next to the false alarms.
- **Also:** results at threshold 0.5, ROC-AUC of the hidden type against good images per round, and every error.

## Baselines

1. The finished models on the same images. They saw all types.
2. The new models on the types they did see. This separates 'unseen type' from 'fewer training defects'.
3. Always answering 'defective': finds everything, with 40 of 40 false alarms.

## Rule for the conclusion, for each type separately

| Conclusion | Condition |
|---|---|
| Generalises well | At most 1 hidden-type image missed and at most 2 of 40 false alarms |
| Generalises partly | Not 'well', but the interval for defects found lies fully above the interval for false alarms |
| Not shown | Anything else |

## Safeguards

- The script stops if a hidden-type or test image reaches training or validation.
- It stops if the settings differ from those of the five-fold experiment, or if the split has changed.
- Test images are opened only after all 20 models are trained. Each model is tested once, and no model can be
  trained after testing has started.

## Limits

- Cracks, cuts and holes all show broken shell, so finding one after training on the others is a mild test. Print
  (white lettering) looks different and is the hardest test.
- The test images were already used in the five-fold experiment. The settings were locked before that test.
- With 17 or 18 images per type, only large drops can be seen. The four types share the same good images, so they
  are reported separately and never added together.
- One product, one camera setup and one seed. The result does not cover every possible new defect.

## Result

| Hidden type | Found | 95% interval | Conclusion |
|---|---|---|---|
| Crack | 14 of 18 | 55% to 91% | Generalises partly |
| Cut | 17 of 17 | 82% to 100% | Generalises well |
| Hole | 17 of 18 | 74% to 99% | Generalises well |
| Print | 5 of 17 | 13% to 53% | Generalises partly, by the rule, but most were missed |

There were no false alarms on the 40 good images. The finished models had found all of these images. On the types
they did see, the new models found every defect, except with print hidden (50 of 53).
