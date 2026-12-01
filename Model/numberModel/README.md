# ASL number model (0-9)

The third model in this project, next to the letter model
(`Model/asl_landmark_app`) and the word model (`Model/videoModel`). It reads a
single static handshape and answers with a number from 0 to 9.

Same pipeline as the letter model on purpose: MediaPipe hand landmarks -> 71
normalised features -> a small MLP on CPU. The feature code, the extractor, the
trainer and the ONNX exporter are **not copied**; the three step scripts in
`src/` preload this folder's `config.py` as `config` and run the letter app's
implementation, so a fix lands in both models at once.

```
src/config.py             paths, labels 0-9, dataset specs
src/download_data.py      step 1  fetch the datasets        <- this is the command
src/extract_landmarks.py  step 2  images -> landmarks (shared code)
src/train.py              step 4  train + write the report  (shared code)
src/export.py             step 6  ONNX export + parity      (shared code)
```

## The data

All four public sources are Kaggle sets, fetched with `kagglehub` (the same way
the letter model fetches its four). Every one of them labels `0`-`9` only.

| id | dataset | role | size | licence |
|---|---|---|---|---|
| `numberscore` | `muhammadkhalid/sign-language-for-numbers` | primary | 16,500 (1,500/digit + an `unknown` class) | CC0 |
| `combined` | `vignonantoine/combinedasldatasets` | cross-dataset | ~95-120 real photos/digit (letters alongside, skipped) | ODbL |
| `deeppythonist` | `deeppythonist/american-sign-language-dataset` | holdout | 56 train + 14 test per class, 36 classes | MIT |
| `kabilan03` | `kabilan03/sign-language-dataset` | cross-dataset | 2,062 images, 218 different students | unknown |

One thing worth knowing before you train:

* Unknown gestures are deliberately not a class. This model predicts digits 0-9 only.

## Commands

Run everything from `Model/numberModel`. Use the project's venv
(`../../.venv/Scripts/python.exe` on Windows, `python` if that is the one with
`torch`, `mediapipe`, `kagglehub` and `pyarrow` installed).

```bash
# 1. download the datasets (idempotent: cached copies are reused)
python src/download_data.py

#    credentials, if it says they are missing:
#      https://www.kaggle.com/settings/api -> "Generate New Token"
#      save it as  .secrets/kaggle_token.txt   (git-ignored, picked up automatically)
#    the letter model's kaggle.json is reused automatically when it exists

# 2. rebuild landmarks after extractor changes (~15k images, 4 workers)
python src/extract_landmarks.py --workers 4 --force

# 3. train. Writes models/asl_numbers.pt + models/asl_numbers.meta.json
#    and reports/report_numbers.md
python src/train.py --profile numbers

# 4. ONNX export + parity check (CPU, seconds)
python src/export.py --profile numbers
```

What to expect from step 2 and 3:

* `extract_landmarks.py` prints how many images produced landmarks and which
  ones failed. A failure rate above a few percent means the crop is too tight
  for MediaPipe, not that the model is bad.
* `train.py` headlines **leave-one-dataset-out** accuracy: each of the four
  Kaggle sets is tested by a model trained without it. That is the honest
  number for this data - the ~16.5k images of `numberscore` share one camera
  and one crop, so a random split of it scores far higher and means far less.
  Cells under 500 held-out images are reported but flagged.
* `--quick` (150 images/class) is a wiring smoke test, not a score.

## Status

After changing the detector or labels, rebuild the landmark cache with
python src/extract_landmarks.py --workers 4 --force, then train with the
command above. The cache version is bumped so the old landmarks are not reused.
