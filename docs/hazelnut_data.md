# Preparing the hazelnut data

This phase uses the hazelnut images already in `data/raw/hazelnut/`. It verifies them, looks for
duplicates and saves the splits. It downloads, extracts and trains nothing, and only reads that folder.
Start every new Terminal window with:

    cd ~/Projects/defect-detection && source env.sh

## Steps

1. **Source.** The images are the official **Hazelnut** archive (588 MB) from the
   [MVTec AD download page](https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads), extracted to
   `data/raw/hazelnut/`. The licence is
   [CC BY-NC-SA 4.0](https://www.mvtec.com/company/research/datasets/mvtec-ad): non-commercial use, with
   attribution.
2. **Verify the structure.**
   `.venv/bin/python data_prep/hazelnut.py structure --archive ~/Downloads/hazelnut.tar.xz`
   compares folders, file names and counts with the official dataset. `--archive` is optional. It reads the
   archive once to record its checksum, and does not extract it.
3. **Check.** `.venv/bin/python data_prep/hazelnut.py check` compares the image counts with the
   published ones, opens every image and mask, and looks for duplicates. It writes `overview.jpg` and
   `pairs_to_review.jpg` to `results/hazelnut/`.
4. **Find repeated nuts.** `.venv/bin/python data_prep/same_nut.py` finds photographs of the same nut at any
   rotation and writes them to `data_prep/confirmed_duplicates.csv`. This matters because the dataset
   contains several photographs of some nuts. Lines added by hand are kept: seven pairs marked `manual` were
   added after looking at the borderline matches.
5. **Split.** `.venv/bin/python data_prep/hazelnut.py split` writes `splits/hazelnut_supervised_cv.csv`
   and a `.json` file describing it. The approved split has the fingerprint `687eb6f36342ad13`. **It is final, so
   steps 4 and 5 should not be run again in this project.**

## How the split works

This is protocol B in `evaluation_protocol.md`, not the official benchmark.

- The 110 official test images are divided into 5 folds, balanced by good images and defect type.
- Round *k* tests fold *k*. The next fold is used for validation and the other three for training.
- The 391 official training images are also divided by five. One part joins the validation set and the
  rest are used for training. They are never tested.
- Duplicates always stay together. If an official training image copies a test image, it is left out of
  the round that tests that image.
- In round 1, five official training images are left out, because they may show the same nut as test/good/011.png.
- Each round has 332 to 337 good and 42 defective training images, 86 or 87 good and 14
  defective validation images, and 8 good and 14 defective test images.

## Known limits

- The training data has about 8 good images for each defective one, so training must allow for that.
- Most good validation images come from the official training folder. The `source` column allows results
  to be reported separately for each folder.
- The same-nut search needs a shared visible surface. It cannot link photographs of opposite sides of one
  nut, so some repeated nuts may remain undetected.
