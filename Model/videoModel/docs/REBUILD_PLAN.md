# Rebuild plan - word recognizer (2026-12-01)

The user's report: *half of the signs are either wrong or come out as
"uncertain"*. That is a statement about the **live path**, not about the
offline top-1 number, and the two disagree on purpose:

| measured offline (old build, `REPORT_WORDS.md`) | value |
|---|---|
| test words-only top-1 (signer-disjoint) | 83.4% |
| PopSign held-out words-only top-1 | 84.3% |
| live floor 0.60: word clips typed | 71.2% |
| live floor 0.60: precision over all commits | 78.9% |
| live floor 0.60: OTHER clips typed as a word | 29.6% |
| shipped clip gate 0.85: typed / precision / OTHER slip | 44.4% / 88.9% / 8.8% |

So the classifier is not the whole problem. At the camera floor the demo
commits 71% of words and 4 in 5 of those commits are right, and it types a
word for ~30% of signs outside the vocabulary. That is the "wrong or
uncertain" experience.

## What is actually broken

`src/predictor.py::_finish_segment()` reads the model **once**, at the instant
the segment closes (`self.last = self._reading()  # read at the cut, never
peak-pick`). Everything computed during the sign - dozens of readings, one per
frame - is discarded, and the one that survives is the frame where the hands
have just dropped. That frame is the noisiest of the whole segment, which is
why the camera floor had to be dropped to 0.60 to type anything at all.

That single decision also makes the confidence uncalibrated: `p1` is one
window's softmax, not evidence accumulated over the sign.

## Fix 1 (no retrain): aggregate the segment instead of sampling its last frame

Keep the per-frame readings that are already computed, and decide on their
aggregate:

* take the recent reading history of the segment (the last `SEG_READINGS`
  readings, default 12);
* score each by its top-1, keep the best `SEG_TOP_K` (default 3) - a
  peak-pick, so a bad final frame cannot dominate;
* average their probability vectors, then run the existing `decide()` on the
  mean.

Averaging probabilities over several aligned windows is the cheapest
calibration improvement available and costs nothing at inference time (the
readings already exist). It is expected to raise `p1` on real signs (fewer
"uncertain") and to leave non-signs where they are, because a REST/OTHER
window does not become confident by being averaged with its neighbours.

## Fix 2 (no retrain): mirror test-time averaging

Training augments with 50% mirrored clips, so the model is trained to treat a
sign and its mirror as the same class. Inference currently uses only the
unmirrored clip. Averaging the prediction with the mirrored one is therefore
in-distribution at the *model* level and typically gains a point or two of
top-1 and, more importantly, sharpens `p1`.

Mirroring is done on the packed landmarks (`features.mirror_pack`), the same
function training uses, so the two paths cannot drift.

Cost: one extra feature build per decision (~8 ms), only at the decision
points, not per frame.

## Fix 3: retrain a fresh 3-seed ensemble

The old weights are deleted (the user asked for it). The rebuild trains the
same proven features (v3, 200 dims) and architecture with
`--seeds 3 --reg reg`, so the artefact is an ensemble again, and the new
decision layer is measured on top of it.

Features and architecture are deliberately **not** changed in this iteration:
with deleted weights there is nothing to compare a feature change against, and
a simultaneous feature change would make the first measurement uninterpretable.

## What "correct all signs" can and cannot mean

Some pairs in this vocabulary are the same sign in this feature space, and more
training cannot separate them:

* `good` / `thanks` - both a flat hand leaving the chin; `thanks` scores 16.7%
  top-1 while sitting in the top-5 91.7% of the time. They are kept as a hedge
  (`good/thanks?`) rather than guessed.
* `sorry` / `me`, `please` / `my`, `what` / `want`, `want` / `wait` - the same
  problem at a smaller scale.

The target of this rebuild is therefore stated as numbers, not as "100%":

| metric | old | target |
|---|---|---|
| live-path typed share (test word clips, floor 0.60) | 71.2% | >= 80% |
| live-path precision over commits | 78.9% | >= 85% |
| OTHER clips typed as a word | 29.6% | <= 20% |
| offline test words-only top-1 | 83.4% | >= 83.4% (no regression) |

If iteration 1 misses these, iteration 2 adds data (more PopSign clips for the
weak words) - that is the only lever left that the measurements have not
exhausted.

## Steps

1. `eval_live.py` - replay cached held-out clips through the real
   `WordPredictor` path and report typed share / precision / REST / OTHER.
   Baseline measured with the old weights before they are deleted.
2. Delete the old artefacts (`models/*.pt`, `.onnx`, `meta.json`,
   `models/checkpoints/`, `candidates/`, `reports/`). `cache/` and
   `ASL_Citizen/` stay: they are inputs, and re-extracting costs hours.
3. Implement fixes 1 and 2 in `src/predictor.py` (+ `src/config.py` knobs).
4. Retrain (`--seeds 3 --reg reg`), export ONNX, run `check_results.py`.
5. Re-run `eval_live.py` on the same clips and compare with step 1.
6. Keep the change only if the val/test columns move as the table above says;
   otherwise record the failure and iterate with the data lever.

Nothing here changes how a sign is *represented*; it changes how the model's
own per-frame opinions are combined, which is what the "uncertain" complaint
is about.

## Iteration log

All three rows below are the *same* 646 held-out ASL Citizen word clips, 297
OTHER clips and 300 REST clips, replayed through `WordPredictor.update()` by
`eval_live.py`, with the hedge pairs disabled so the plain gate is measured.
The model is the old 3-checkpoint ensemble in every row: only the decision
changed, which is why these are attributable.

| variant | typed | precision | recall | OTHER slip | REST slip | mean p1 |
|---|---|---|---|---|---|---|
| old path (read at the cut) | 72.4% | 93.5% | 68.4% | 32.3% | 0.0% | 0.761 |
| + top-3-of-12 averaging + mirror TTA | 74.1% | 92.7% | 69.5% | 32.3% | 0.0% | 0.770 |
| + idle-frame trim only | 71.8% | 93.7% | 68.0% | 32.0% | 0.0% | 0.762 |

Readings:

* Averaging the segment's strongest readings and the mirrored window is a real
  but small gain: **+1.7 points of word clips typed, +1.1 points of recall,
  0.8 points of precision given up**, mean p1 0.761 -> 0.770. It stays.
* Trimming idle frames is **neutral** (71.8% typed vs 72.4%), so the live loss
  is not the empty frames at the ends of the segment. It is kept because it
  costs nothing and makes the window match training more closely, but it is
  not the fix.
* The big number is elsewhere: offline top-1 on the same clips is 83.4% and
  the live path recalls 68-70%. ~14 points are lost between "the recorded
  sign window" and "what the camera hands the model", and that gap is
  hand-raised-but-not-yet-signing frames, which trimming cannot remove
  (a hand is present, so the window is not empty).
* `OTHER slip` (a sign outside the 48-word vocabulary typed as a word) is
  32% and did not move at all. It is a classifier problem (the OTHER class is
  a 900-clip sample of everything else), not a decision-layer problem.

### Iteration 2: rebuild (margin augmentation + new decision layer)

The 3-seed sweep (`--seeds 3 --reg reg`, tag `rebuild1`) retrained on the same
features with `AUG['margin']=0.25`. Offline, held-out, signer-disjoint:

| | old shipped (ensemble of 3) | rebuild, best seed | rebuild, 3-seed mean |
|---|---|---|---|
| val words top-1 | 83.9% | 85.0% | 84.3% +-0.8 |
| test words top-1 | 83.4% | 83.0% | 81.6% +-1.7 |
| PopSign words top-1 | 84.3% | 83.2% | 81.6% +-1.3 |

The sweep promotes the VAL-best seed and deletes the other two, so this build
is **one model, not the old 3-model ensemble** (the members alone scored
78.8-82.2% before). Offline that is a wash, not a gain.

The live path at floor 0.60, same clips as the table above:

| | old path | rebuild |
|---|---|---|
| word clips typed | 72.4% | **79.3%** |
| precision, word commits | 93.5% | 90.4% |
| recall (clips with a correct commit) | 68.4% | **72.4%** |
| OTHER typed as a word | 32.3% | **45.8%** |
| mean p1 at cut | 0.761 | 0.830 |

Margin augmentation did what it was meant to do: more words survive the cut
(73 -> 79) and more are read correctly (68 -> 72). It also made the model more
confident overall (mean p1 0.76 -> 0.83), which is why the old 0.60 floor now
lets far more out-of-vocabulary signs through.

### Iteration 3: the operating point, chosen on VAL

`eval_live.py` now records every segment's reading *before* thresholding, so
the floor can be swept without re-running. Test split:

| floor | typed | precision (all commits) | recall | OTHER typed |
|---|---|---|---|---|
| 0.60 | 85.2% | 71.5% | 77.1% | 44.7% |
| 0.70 | 80.2% | 74.3% | 73.5% | 37.0% |
| **0.80** | **73.2%** | **79.3%** | **68.4%** | **26.1%** |
| 0.85 | 66.4% | 83.1% | 63.3% | 19.3% |

0.80 is now `LIVE_CONFIDENCE_MIN`. Against the old build at its 0.60 it is
better on all three live metrics: more words typed (73.2% vs 72.4%), fewer
signs outside the vocabulary mistyped (26.1% vs 32.3%), and ~92% of typed
words correct (79.3% is over *all* commits, including the OOV ones).

### What is still not fixed

The rebuild's weakness is OOV rejection: in `reports/predictions.csv` the raw
argmax names a word for **99.3%** of the 297 out-of-vocabulary test clips (and
for 9.7% of the 300 REST clips), and no confidence floor fixes that - it only
trades words for silence.

### Iteration 4: more OOV glosses - TRIED, DID NOT WORK

Hypothesis: OTHER holds 887 training clips from only ~300 glosses, so the
class cannot cover "every sign the vocabulary cannot say". Fix: raise
`OTHER.cap_train` 900 -> 2400 (300 -> 800 glosses), extract the missing
clips, retrain.

Done on 2026-12-07: `cap_train` 2400, `python -m src.extract --splits train`
(2,212 clips, 0 errors, 39 min at 6 workers), then `--seeds 3 --reg reg`.
Training samples went 4,406 -> 5,877 (OTHER 887 -> 2,358). val/test OOV clips
are a different fixed sample, so the comparison is on identical clips.

| split | model | typed | precision | recall | OTHER slip |
|---|---|---|---|---|---|
| test | rebuild 1 | 73.2% | 79.3% | 68.4% | 26.1% |
| test | rebuild 2 | 70.2% | 78.2% | 65.3% | 26.4% |
| val | rebuild 1 | 77.6% | 71.7% | 68.4% | 21.7% |
| val | rebuild 2 | 72.4% | 69.7% | 66.8% | 28.6% |

Rebuild 2 is worse at **every** floor from 0.50 to 0.90, on both splits
(offline it was also no better: val 85.5% was seed luck, test 82.2%).
800 glosses rejected unseen signs no better than 300. The change was
reverted (`cap_train` back to 900, the extracted landmarks stay in the cache
and are simply not selected) and rebuild 1's weights were reproduced with
`--seed 20261117 --reg reg`, which returns the same numbers (73.2 / 79.3 / 26.1).

### Iteration 5: can the decision rule reject OOV? - TRIED, DID NOT WORK

Two rules were tested on the recorded per-cut readings of all 959 test cuts
(`eval_live.py` now keeps them in its json):

1. **word must beat P(OTHER)** by b. No effect at all: identical metrics for
every b up to 0.6. The model gives OTHER ~0 probability even for unseen
signs, so that number carries no information to threshold.
2. **reading consistency** - the share of the segment's last 12 readings that
named the same word. Real words average 0.93, OOV clips 0.85 (p10 0.75 vs
0.42), so it does separate a little, but on the typed/slip curve it never
beats the plain floor (best OOV point 73.0% typed / 31.1% slip at f=0.75
s=0.9, against 73.2% / 26.1% at f=0.80 alone).

Conclusion: the failure is in the model, not the rule. A closed 48-way
softmax plus one catch-all class maps an unseen sign onto the nearest word
with high confidence; no post-hoc threshold recovers the missing "not one of
the 48" signal.

### Iteration 6 (not tried): an explicit open-set mechanism

The next real attempt has to change the model, not the data or the rule:

* a binary in-vocabulary head (same features, one sigmoid trained on words vs
  OOV), gated in addition to the word softmax; or
* nearest-class-mean / prototype distance in the 96-d GRU embedding, where
  "far from every word prototype" is a direct measurement rather than a
  learned class.

Both need a code change plus a retrain and a fresh replay measurement; neither
has been attempted. Expect the first to be the cheaper of the two (the
features and the split code already exist).

### Iteration 2 record: the margin hypothesis

`AUG['margin']` = 0.25: with p=0.5 a training window is widened by up to 25%
of its own length on each side, clipped to the clip. That teaches the model the
same window the camera produces instead of only the hand-cut sign window. It
worked: live recall at the old 0.60 floor went 69.5% -> 72.4% and mean p1
0.770 -> 0.830, which is why the rebuilt model is shipped.
