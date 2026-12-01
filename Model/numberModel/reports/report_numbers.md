# ASL number recogniser (0-9) - training report

Generated 2026-12-01 21:53:10 · model `asl_numbers` · 10 classes (`0, 1, 2, 3, 4, 5, 6, 7, 8, 9`) · input 71 dims · features `xy + tip_dists + curl + thumb`

## Headline number

**Cross-dataset accuracy, POOLED (headline): 85.7% [85.1–86.2% 95% CI] (12,003/14,013 held-out images)**

**Cross-dataset accuracy, MACRO (mean of the 4 held-out datasets, unweighted): 93.1%**

Pooled is the headline because every held-out image counts exactly once, so it estimates "a random image from hands the model never trained on", which is what a webcam gives you. Macro weights each *dataset* equally, so a small easy holdout can carry it above the truth.

This is leave-one-dataset-out: each test image was predicted by a model trained only on the *other* datasets, i.e. on hands, cameras and backgrounds it never saw. Read it as the expected live ceiling for a still handshape, not as the accuracy of a moving or partial sign.

| held-out dataset | test images | digits covered | accuracy | carries headline? |
|---|---|---|---|---|
| combined | 976 | 10 (0, 1, 2, 3, 4, 5, 6, 7, 8, 9) | 98.1% | yes |
| deeppythonist | 685 | 10 (0, 1, 2, 3, 4, 5, 6, 7, 8, 9) | 98.0% | yes |
| kabilan03 | 2,000 | 10 (0, 1, 2, 3, 4, 5, 6, 7, 8, 9) | 94.6% | yes |
| numberscore | 10,352 | 10 (0, 1, 2, 3, 4, 5, 6, 7, 8, 9) | 81.9% | yes |

These numbers are measured over the 10 digits that appear in at least one holdout (`0, 1, 2, 3, 4, 5, 6, 7, 8, 9`).

## Per-digit accuracy for each held-out dataset

A digit can look strong pooled and still be dataset-specific. Each column is a model that never saw that dataset; `–` means no test images for that digit, and a bracketed number is a small test count (< 40 images), so read it loosely.

| digit | combined | deeppythonist | kabilan03 | numberscore | spread | worst dataset |
|---|---|---|---|---|---|---|
| **0** | 100.0% | 100.0% | 98.5% | 91.7% | 8 pts | **numberscore 91.7%** |
| **1** | 100.0% | 100.0% | 81.7% | 70.7% | 29 pts | **numberscore 70.7%** |
| **2** | 96.8% | 98.6% | 73.3% | 72.0% | 27 pts | **numberscore 72.0%** |
| **3** | 100.0% | 100.0% | 98.0% | 74.9% | 25 pts | **numberscore 74.9%** |
| **4** | 91.5% | 91.4% | 100.0% | 90.9% | 9 pts | **numberscore 90.9%** |
| **5** | 94.7% | 92.9% | 100.0% | 99.3% | 7 pts | **deeppythonist 92.9%** |
| **6** | 98.9% | 100.0% | 94.9% | 65.9% | 34 pts | **numberscore 65.9%** |
| **7** | 98.9% | 98.6% | 98.5% | 74.0% | 25 pts | **numberscore 74.0%** |
| **8** | 98.9% | 98.5% | 98.5% | 82.6% | 16 pts | **numberscore 82.6%** |
| **9** | 100.0% | 100.0% | 100.0% | 90.3% | 10 pts | **numberscore 90.3%** |

The spread column is the one to read: a digit whose datasets disagree by 30+ points is signed or imaged differently across them, which is a data problem rather than a learner problem.

## Pairwise cross-dataset (direction matters)

| train on | test on | shared digits | test n | accuracy |
|---|---|---|---|---|
| combined | deeppythonist | 10 | 685 | 98.1% |
| combined | kabilan03 | 10 | 2,000 | 97.2% |
| combined | numberscore | 10 | 10,352 | 80.6% |
| deeppythonist | combined | 10 | 976 | 98.2% |
| deeppythonist | kabilan03 | 10 | 2,000 | 97.2% |
| deeppythonist | numberscore | 10 | 10,352 | 80.7% |
| kabilan03 | combined | 10 | 976 | 98.1% |
| kabilan03 | deeppythonist | 10 | 685 | 98.0% |
| kabilan03 | numberscore | 10 | 10,352 | 82.3% |
| numberscore | combined | 10 | 976 | 97.6% |
| numberscore | deeppythonist | 10 | 685 | 97.5% |
| numberscore | kabilan03 | 10 | 2,000 | 95.0% |

A -> B and B -> A are different experiments: the first trains on a lot of one camera and tests on a few of another.

## Held-out capture group (unseen hands, same dataset)

| dataset | train groups | test groups | test images | accuracy |
|---|---|---|---|---|
| deeppythonist | ASL_Gestures_36_Classes/test | ASL_Gestures_36_Classes/train | 547 | 98.0% |

This is the closest number to a new signer: unseen hands, camera and background, same digit distribution and imaging style.

## Optimistic reference splits — NOT the headline

- within-dataset, **contiguous-block** split of `combined` (80 blocks, 235 held-out images): **95.7%** — optimistic, because the same signer, camera and background appear in both halves.
- within-dataset, **contiguous-block** split of `deeppythonist` (149 blocks, 173 held-out images): **100.0%** — optimistic, because the same signer, camera and background appear in both halves.
- within-dataset, **contiguous-block** split of `kabilan03` (80 blocks, 500 held-out images): **97.6%** — optimistic, because the same signer, camera and background appear in both halves.
- within-dataset, **contiguous-block** split of `numberscore` (80 blocks, 2,750 held-out images): **89.6%** — optimistic, because the same signer, camera and background appear in both halves.
- final model, contiguous-block validation slice: **95.8%** — also optimistic, same reason.

## Per-class accuracy (pooled cross-dataset predictions)

| digit | test images | correct | accuracy |
|---|---|---|---|
| 0 | 1,036 | 978 | 94.4% |
| 1 | 1,210 | 931 | 76.9% |
| 2 | 1,099 | 836 | 76.1% |
| 3 | 1,664 | 1,335 | 80.2% |
| 4 | 1,305 | 1,206 | 92.4% |
| 5 | 1,721 | 1,701 | 98.8% |
| 6 | 1,265 | 943 | 74.5% |
| 7 | 1,508 | 1,205 | 79.9% |
| 8 | 1,559 | 1,346 | 86.3% |
| 9 | 1,646 | 1,522 | 92.5% |

## Weakest digits

- **6**: 74.5% (943/1,265)
- **2**: 76.1% (836/1,099)
- **1**: 76.9% (931/1,210)
- **7**: 79.9% (1205/1,508)
- **3**: 80.2% (1335/1,664)
- **8**: 86.3% (1346/1,559)

## Most-confused pairs

| true | predicted | errors | fraction of that class |
|---|---|---|---|
| 1 | 0 | 209 | 17.3% |
| 2 | 0 | 122 | 11.1% |
| 6 | 0 | 122 | 9.6% |
| 3 | 1 | 145 | 8.7% |
| 6 | 2 | 99 | 7.8% |
| 7 | 8 | 112 | 7.4% |
| 2 | 1 | 78 | 7.1% |
| 3 | 0 | 109 | 6.6% |

Digits that are one finger apart (`1`/`2`, `2`/`3`, `3`/`4`/`5`) are the expected confusion here: their landmark geometry differs by a single extended finger, and at 100-200 px that finger can be a handful of pixels wide.

## Confusion matrix

![confusion](reports/confusion_matrix_numbers.png)

## Detection recall, before and after the recovery ladder

The extractor tries these image transforms in order and stops at the first that finds a hand: direct_0.5 -> direct_0.3 -> upscale_pad_0.3 -> flip_0.3 -> flip_upscale_pad_0.3 -> clahe_0.3 -> upscale_pad_clahe_0.3 -> flip_clahe_0.3 -> flip_upscale_pad_clahe_0.3. CLAHE retries enhance local contrast; transformed landmarks are mapped back to the original image coordinates. Before means one plain detection per image.

| dataset | images selected | recall before (attempt 1) | recall after ladder | gain | recovered images | still dropped |
|---|---|---|---|---|---|---|
| combined | 1,000 | 81.8% | 97.6% | +15.8 pts | 158 | 24 |
| deeppythonist | 700 | 84.6% | 97.9% | +13.3 pts | 93 | 15 |
| kabilan03 | 2,062 | 83.3% | 97.0% | +13.7 pts | 282 | 62 |
| numberscore | 15,000 | 40.3% | 69.0% | +28.7 pts | 4,307 | 4,648 |
| **all** | **18,762** | **48.9%** | **74.7%** | **+25.8 pts** | **4,840** | **4,749** |

| digit | recovered | still dropped |
|---|---|---|
| 9 | 658 | 223 |
| 3 | 612 | 207 |
| 6 | 590 | 607 |
| 0 | 563 | 859 |
| 4 | 542 | 567 |
| 8 | 516 | 314 |
| 7 | 428 | 363 |
| 2 | 396 | 772 |
| 1 | 319 | 686 |
| 5 | 216 | 151 |

Which retry step found them: `upscale_pad_0.3` 2,418, `direct_0.3` 1,552, `flip_upscale_pad_0.3` 480, `flip_0.3` 390, `clahe_0.3` 0, `upscale_pad_clahe_0.3` 0, `flip_clahe_0.3` 0, `flip_upscale_pad_clahe_0.3` 0.

A dropped image is not a wrong prediction; it is a file the model never sees. The recall gain above is therefore the share of the corpus this model can actually be scored on, and the per-dataset accuracy in the headline table is already conditional on it.

## Normalisation actually used

```json
{
  "origin_landmark": 0,
  "scale_landmarks": [
    0,
    9
  ],
  "scale_eps": 1e-06,
  "canonical_handedness": "Right",
  "mirror_left_to_right": true
}
```
```json
{
  "blocks": [
    "xy",
    "tip_dists",
    "curl",
    "thumb"
  ],
  "dim": 71,
  "coord_space": "2d_image_plane",
  "fingertips": [
    4,
    8,
    12,
    16,
    20
  ],
  "finger_chains": [
    [
      1,
      2,
      3,
      4
    ],
    [
      5,
      6,
      7,
      8
    ],
    [
      9,
      10,
      11,
      12
    ],
    [
      13,
      14,
      15,
      16
    ],
    [
      17,
      18,
      19,
      20
    ]
  ]
}
```

`src/normalize.py::features()` (shared with the letter model) turns the 21 landmarks into these features; there is exactly one implementation, used by training and by the live app.

## Training config

```json
{
  "name": "asl_numbers",
  "in_dim": 71,
  "seed": 0,
  "hidden": [
    128,
    64
  ],
  "dropout": 0.25,
  "label_smoothing": 0.05,
  "lr": 0.001,
  "weight_decay": 0.0001,
  "batch": 256,
  "epochs": 80,
  "fold_epochs": 30,
  "patience": 12,
  "aug_strength": 1.0,
  "style_weight": 1.0,
  "divergent_ratio": 2.0,
  "divergent_cells": []
}
```

## Reproducibility

These numbers come from one run of `python src/train.py --profile numbers` at seed 0. The shared trainer seeds torch, the augmentation stream and the `WeightedRandomSampler` explicitly, so the same command reproduces the same model on the same machine; a repeat is bit-identical, which was verified once by running the folds twice and diffing the predictions. Differences below roughly one pooled point are therefore still run-to-run noise rather than evidence.

## What this number does and does not mean

- **It is a static-handshape model.** One frame in, one digit out. It says nothing about a moving sign, and there is no motion class here.

- **No `unknown` class.** The primary dataset ships 1,500 non-number gestures in an `unknown` folder; they are excluded from the class list (`src/config.py::IGNORED_LABELS`) instead of being trained. The model types a digit or nothing, so a non-number handshape is only rejected by the confidence gate in the app, never by an OTHER class. If you want a measured rejection rate, that is the next experiment, not this report.

- **The datasets are photos of hands, not webcam frames.** Blur, motion, half-visible hands and odd lighting are only weakly represented, so a live camera will land below the pooled figure.
