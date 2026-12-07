# Word recognizer - offline results
Offline held-out clip evaluation, not measured live/webcam accuracy.

Written by check_results.py on 20261207-100215. Read-only: it re-ran nothing.

## Headline

| | |
|---|---|
| test top-1 (official signer-disjoint) | 64.9% |
| test top-5 | 80.7% |
| test macro over words | 82.6% |
| test top-1 with REST/OTHER removed from the argmax | 83.0% |
| words-only top-1: train vs val (memorisation gap) | 97.0% vs 85.0% |
| best val top-1 | 62.1% |
| test size | 1243 samples / 944 videos / 11 signers |
| test composition | 646 word clips / 300 REST / 297 OTHER - the all-class top-1 above is dragged down by the background rows, so read the words-only row for word accuracy |
| train size | 4406 samples / 91 signers |
| epochs | 55 (best val 62.1%) |
| features | 200 dims, blocks all, 64 frames |
| classes | 50 |
| label-set identity | c76775c30b779607e56b |
| evaluation identity | 545525a27eb9d4cd1d63 |
| parameters | 383634 |
| seed / seconds | 20261117 / 874 (15.36 s per epoch) |

Every test number above is from signers the model never saw. A random split would read far higher and would not be reported here.

## Held-out groups (never pooled)

| group | videos | top-1 | words-only top-1 |
|---|---|---|---|
| ASL Citizen official test signers (offline) | 944 | 64.9% | 83.0% |
| PopSign val+test signers (second, independent style) | 720 | 83.2% | 83.2% |

Training saw 2160 PopSign clips on top of the ASL Citizen train set. Each row is the signer-disjoint split of its own corpus; a number that pooled them would be meaningless and is not reported. Neither row is a measurement of live webcam accuracy.

## Signer-disjointness check

- no problem found: no (source, signer) pair appears in train and in a held-out split

## Retention and expansion (full-classifier argmax)

Core20 is active batch 1; new_words is the active later batches. Expanded-total accuracy is not an improvement over an old smaller-vocabulary baseline.
Weak-six membership: six weakest core20 words on this run's official val split; fixed from VAL for every final split.

| split | group | samples | words scored | top-1 | macro | correct-commit recall | labels |
|---|---|---|---|---|---|---|---|
| val | core20 | 84 | 20 | 86.9% | 85.1% | 69.0% | eat, family, friend, good, hello, help, name, sad, school, drink, thanks, love, bye, sorry, yes, no, happy, please, bad, home |
| val | weak6 | 22 | 6 | 63.6% | 62.8% | 45.5% | thanks, love, friend, no, happy, hello |
| val | new_words | 109 | 28 | 83.5% | 84.4% | 66.1% | me, my, you, your, what, where, who, want, need, like, go, come, stop, more, water, understand, now, today, work, wait, finish, sleep, bathroom, hungry, thirsty, when, why, how |
| test | core20 | 269 | 20 | 89.2% | 88.4% | 64.3% | eat, family, friend, good, hello, help, name, sad, school, drink, thanks, love, bye, sorry, yes, no, happy, please, bad, home |
| test | weak6 | 72 | 6 | 77.8% | 77.6% | 54.2% | thanks, love, friend, no, happy, hello |
| test | new_words | 377 | 28 | 78.0% | 78.5% | 59.7% | me, my, you, your, what, where, who, want, need, like, go, come, stop, more, water, understand, now, today, work, wait, finish, sleep, bathroom, hungry, thirsty, when, why, how |
| ps_test | core20 | 320 | 16 | 85.3% | 85.3% | 56.2% | eat, family, friend, good, hello, help, name, sad, school, drink, thanks, love, bye, sorry, yes, no, happy, please, bad, home |
| ps_test | weak6 | 120 | 6 | 80.8% | 80.8% | 49.2% | thanks, love, friend, no, happy, hello |
| ps_test | new_words | 400 | 20 | 81.5% | 81.5% | 61.5% | me, my, you, your, what, where, who, want, need, like, go, come, stop, more, water, understand, now, today, work, wait, finish, sleep, bathroom, hungry, thirsty, when, why, how |

## Fixed commit policy (offline clips)

Policy is saved with this run; test is not re-thresholded by this report. Missing historical policy metrics are not reconstructed from rounded CSVs.
Saved policy: `{"confidence_min": 0.85, "hedge_pairs": {"good|thanks": "good/thanks?", "me|sorry": "sorry/me?", "now|today": "now/today?"}, "margin_min": 0.15, "pair_margins": {}, "scope": "offline clip decisions; not measured live accuracy", "version": "predictor.decide/commitable-v1"}`

| split | commits | precision | word commit share | correct-commit recall | hedge refusals | REST slip | OTHER slip |
|---|---|---|---|---|---|---|---|
| val | 161 | 80.8% | 71.0% | 67.4% | 8 | 1.3% | 14.7% |
| test | 479 | 83.1% | 64.2% | 61.6% | 23 | 2.0% | 19.5% |
| ps_test | 440 | 96.8% | 61.1% | 59.2% | 32 | n/a | n/a |

## Background classes (raw argmax, before commit policy)

| | |
|---|---|
| REST predicted as a word | 9.7% |
| OTHER predicted as a word | 99.0% |
| a real word predicted as REST/OTHER | 1.4% |

## Weakest words (test description only, not selection)

- thanks 16.7% (12 samples, 11 signers)
- hungry 41.7% (12 samples, 11 signers)
- my 53.8% (13 samples, 11 signers)
- stop 58.3% (12 samples, 11 signers)
- now 58.3% (12 samples, 11 signers)
- wait 61.5% (13 samples, 11 signers)

## Most confused pairs

- good / thanks: 7 swapped of 24 (29.2%)
- please / my: 7 swapped of 26 (26.9%)
- what / want: 6 swapped of 49 (12.2%)
- now / today: 5 swapped of 23 (21.7%)
- sorry / me: 5 swapped of 25 (20.0%)
- want / wait: 5 swapped of 37 (13.5%)
- friend / when: 4 swapped of 24 (16.7%)
- good / stop: 3 swapped of 24 (12.5%)

## Hand detection per word (worst window rate first)

| word | signing window | whole clip | videos |
|---|---|---|---|
| me | 0.464 | 0.324 | 31 |
| sorry | 0.663 | 0.503 | 30 |
| stop | 0.714 | 0.375 | 131 |
| come | 0.725 | 0.297 | 30 |
| like | 0.733 | 0.397 | 128 |
| hungry | 0.751 | 0.391 | 129 |
| bad | 0.760 | 0.362 | 130 |
| hurt | 0.765 | 0.400 | 130 |
| thirsty | 0.778 | 0.427 | 127 |
| why | 0.783 | 0.411 | 132 |
| good | 0.788 | 0.399 | 131 |
| what | 0.790 | 0.423 | 163 |
| chicken | 0.800 | 0.470 | 100 |
| love | 0.804 | 0.445 | 130 |
| sick | 0.804 | 0.402 | 131 |
| when | 0.805 | 0.422 | 131 |
| hello | 0.806 | 0.387 | 132 |
| my | 0.811 | 0.416 | 30 |
| sleep | 0.811 | 0.385 | 130 |
| more | 0.815 | 0.441 | 131 |
| tomorrow | 0.822 | 0.383 | 128 |
| go | 0.823 | 0.389 | 131 |
| doctor | 0.826 | 0.457 | 119 |
| train | 0.830 | 0.485 | 32 |

The window column is the one to read: it is measured between sign_start and sign_end, where the sign actually happens. The clip column is what the extractor reports for the whole sentence clip, idle head and tail included. A word can only be missed because of detection if the window column is low - and per reports/predictions.csv it usually is not.

## Extraction errors

- none recorded

## Seed sweep: baseline vs new

**rebuild1** - 3 seed(s), reg=reg, feature v3, promoted seed 20261117

label_set_id: c76775c30b779607e56b
evaluation_id: 545525a27eb9d4cd1d63

| metric | mean | spread (half-range) | min..max |
|---|---|---|---|
| val_words_top1 | 0.843 | 0.008 | 0.834..0.850 |
| val_top1 | 0.613 | 0.006 | 0.609..0.621 |
| val_typed_share | 0.658 | 0.057 | 0.596..0.710 |
| val_typed_precision | 0.764 | 0.035 | 0.738..0.807 |
| val_other_slip | 0.173 | 0.023 | 0.147..0.193 |
| val_rest_slip | 0.018 | 0.003 | 0.013..0.020 |
| test_words_top1 | 0.816 | 0.017 | 0.796..0.830 |
| test_words_top5 | 0.961 | 0.012 | 0.949..0.972 |
| test_top1 | 0.638 | 0.015 | 0.620..0.649 |
| test_macro_words | 0.814 | 0.016 | 0.793..0.826 |
| test_typed_share | 0.593 | 0.052 | 0.539..0.642 |
| test_typed_precision | 0.814 | 0.021 | 0.789..0.831 |
| test_typed_precision_words | 0.945 | 0.017 | 0.925..0.959 |
| test_other_slip | 0.192 | 0.005 | 0.185..0.195 |
| test_rest_slip | 0.016 | 0.005 | 0.010..0.020 |
| test_other_as_word | 0.993 | 0.003 | 0.990..0.997 |
| ps_test_words_top1 | 0.816 | 0.013 | 0.807..0.832 |
| ps_test_top1 | 0.816 | 0.013 | 0.807..0.832 |
| ps_test_typed_share | 0.575 | 0.031 | 0.550..0.611 |
| ps_test_typed_precision_words | 0.951 | 0.017 | 0.934..0.968 |
| ps_test_core20_correct_commit_recall | 0.560 | 0.002 | 0.559..0.562 |
| ps_test_core20_macro_top1 | 0.825 | 0.028 | 0.797..0.853 |
| ps_test_core20_n_samples | 320.000 | 0.000 | 320.000..320.000 |
| ps_test_core20_top1 | 0.825 | 0.028 | 0.797..0.853 |
| ps_test_new_words_correct_commit_recall | 0.537 | 0.060 | 0.495..0.615 |
| ps_test_new_words_macro_top1 | 0.808 | 0.010 | 0.795..0.815 |
| ps_test_new_words_n_samples | 400.000 | 0.000 | 400.000..400.000 |
| ps_test_new_words_top1 | 0.808 | 0.010 | 0.795..0.815 |
| ps_test_weak6_correct_commit_recall | 0.504 | 0.090 | 0.420..0.600 |
| ps_test_weak6_macro_top1 | 0.769 | 0.044 | 0.720..0.808 |
| ps_test_weak6_n_samples | 106.667 | 10.000 | 100.000..120.000 |
| ps_test_weak6_top1 | 0.769 | 0.044 | 0.720..0.808 |
| test_core20_correct_commit_recall | 0.603 | 0.043 | 0.558..0.643 |
| test_core20_macro_top1 | 0.859 | 0.029 | 0.827..0.884 |
| test_core20_n_samples | 269.000 | 0.000 | 269.000..269.000 |
| test_core20_top1 | 0.867 | 0.028 | 0.836..0.892 |
| test_new_words_correct_commit_recall | 0.530 | 0.070 | 0.456..0.597 |
| test_new_words_macro_top1 | 0.782 | 0.011 | 0.770..0.792 |
| test_new_words_n_samples | 377.000 | 0.000 | 377.000..377.000 |
| test_new_words_top1 | 0.776 | 0.011 | 0.764..0.785 |
| test_weak6_correct_commit_recall | 0.445 | 0.074 | 0.394..0.542 |
| test_weak6_macro_top1 | 0.734 | 0.036 | 0.704..0.776 |
| test_weak6_n_samples | 72.667 | 2.000 | 71.000..75.000 |
| test_weak6_top1 | 0.734 | 0.036 | 0.707..0.778 |
| val_core20_correct_commit_recall | 0.635 | 0.048 | 0.595..0.691 |
| val_core20_macro_top1 | 0.828 | 0.028 | 0.794..0.851 |
| val_core20_n_samples | 84.000 | 0.000 | 84.000..84.000 |
| val_core20_top1 | 0.849 | 0.024 | 0.821..0.869 |
| val_new_words_correct_commit_recall | 0.602 | 0.069 | 0.523..0.661 |
| val_new_words_macro_top1 | 0.843 | 0.012 | 0.830..0.854 |
| val_new_words_n_samples | 109.000 | 0.000 | 109.000..109.000 |
| val_new_words_top1 | 0.838 | 0.005 | 0.835..0.844 |
| val_weak6_correct_commit_recall | 0.383 | 0.084 | 0.286..0.455 |
| val_weak6_macro_top1 | 0.561 | 0.057 | 0.514..0.628 |
| val_weak6_n_samples | 21.667 | 0.500 | 21.000..22.000 |
| val_weak6_top1 | 0.569 | 0.056 | 0.524..0.636 |
| ps_test_correct_commit_recall | 0.548 | 0.034 | 0.524..0.592 |
| ps_test_n_hedge_refused | 37.333 | 5.000 | 32.000..42.000 |
| test_correct_commit_recall | 0.561 | 0.059 | 0.498..0.616 |
| test_n_hedge_refused | 21.000 | 7.000 | 13.000..27.000 |
| val_correct_commit_recall | 0.617 | 0.060 | 0.554..0.674 |
| val_n_hedge_refused | 6.667 | 1.000 | 6.000..8.000 |
| ps_test_swap_good_thanks | 7.667 | 0.500 | 7.000..8.000 |
| ps_test_swap_happy_please | 1.667 | 1.500 | 0.000..3.000 |
| test_swap_good_thanks | 8.667 | 1.500 | 7.000..10.000 |
| test_swap_happy_please | 1.000 | 1.000 | 0.000..2.000 |
| val_swap_good_thanks | 1.667 | 0.500 | 1.000..2.000 |
| val_swap_happy_please | 0.667 | 0.500 | 0.000..1.000 |

**rebuild2** - 3 seed(s), reg=reg, feature v3, promoted seed 20261117

label_set_id: c76775c30b779607e56b
evaluation_id: 545525a27eb9d4cd1d63

| metric | mean | spread (half-range) | min..max |
|---|---|---|---|
| val_words_top1 | 0.834 | 0.018 | 0.819..0.855 |
| val_top1 | 0.610 | 0.007 | 0.605..0.619 |
| val_typed_share | 0.642 | 0.034 | 0.601..0.668 |
| val_typed_precision | 0.744 | 0.030 | 0.715..0.775 |
| val_other_slip | 0.193 | 0.013 | 0.180..0.207 |
| val_rest_slip | 0.022 | 0.007 | 0.013..0.027 |
| test_words_top1 | 0.801 | 0.017 | 0.788..0.822 |
| test_words_top5 | 0.959 | 0.002 | 0.957..0.961 |
| test_top1 | 0.635 | 0.011 | 0.627..0.649 |
| test_macro_words | 0.796 | 0.020 | 0.780..0.821 |
| test_typed_share | 0.567 | 0.029 | 0.543..0.601 |
| test_typed_precision | 0.800 | 0.024 | 0.775..0.823 |
| test_typed_precision_words | 0.939 | 0.010 | 0.929..0.949 |
| test_other_slip | 0.204 | 0.037 | 0.175..0.249 |
| test_rest_slip | 0.009 | 0.002 | 0.007..0.010 |
| test_other_as_word | 0.987 | 0.003 | 0.983..0.990 |
| ps_test_words_top1 | 0.814 | 0.015 | 0.801..0.831 |
| ps_test_top1 | 0.814 | 0.015 | 0.801..0.831 |
| ps_test_typed_share | 0.568 | 0.022 | 0.553..0.596 |
| ps_test_typed_precision_words | 0.947 | 0.006 | 0.940..0.952 |
| ps_test_core20_correct_commit_recall | 0.501 | 0.037 | 0.463..0.537 |
| ps_test_core20_macro_top1 | 0.801 | 0.030 | 0.769..0.828 |
| ps_test_core20_n_samples | 320.000 | 0.000 | 320.000..320.000 |
| ps_test_core20_top1 | 0.801 | 0.030 | 0.769..0.828 |
| ps_test_new_words_correct_commit_recall | 0.567 | 0.020 | 0.547..0.588 |
| ps_test_new_words_macro_top1 | 0.825 | 0.009 | 0.815..0.833 |
| ps_test_new_words_n_samples | 400.000 | 0.000 | 400.000..400.000 |
| ps_test_new_words_top1 | 0.825 | 0.009 | 0.815..0.833 |
| ps_test_weak6_correct_commit_recall | 0.430 | 0.055 | 0.390..0.500 |
| ps_test_weak6_macro_top1 | 0.754 | 0.011 | 0.740..0.762 |
| ps_test_weak6_n_samples | 93.333 | 10.000 | 80.000..100.000 |
| ps_test_weak6_top1 | 0.754 | 0.011 | 0.740..0.762 |
| test_core20_correct_commit_recall | 0.546 | 0.022 | 0.528..0.573 |
| test_core20_macro_top1 | 0.818 | 0.018 | 0.804..0.841 |
| test_core20_n_samples | 269.000 | 0.000 | 269.000..269.000 |
| test_core20_top1 | 0.828 | 0.013 | 0.818..0.844 |
| test_new_words_correct_commit_recall | 0.523 | 0.040 | 0.488..0.568 |
| test_new_words_macro_top1 | 0.780 | 0.022 | 0.763..0.807 |
| test_new_words_n_samples | 377.000 | 0.000 | 377.000..377.000 |
| test_new_words_top1 | 0.776 | 0.020 | 0.761..0.801 |
| test_weak6_correct_commit_recall | 0.400 | 0.089 | 0.288..0.465 |
| test_weak6_macro_top1 | 0.685 | 0.049 | 0.650..0.748 |
| test_weak6_n_samples | 73.333 | 2.500 | 71.000..76.000 |
| test_weak6_top1 | 0.687 | 0.045 | 0.657..0.747 |
| val_core20_correct_commit_recall | 0.595 | 0.036 | 0.548..0.619 |
| val_core20_macro_top1 | 0.809 | 0.023 | 0.789..0.836 |
| val_core20_n_samples | 84.000 | 0.000 | 84.000..84.000 |
| val_core20_top1 | 0.833 | 0.024 | 0.809..0.857 |
| val_new_words_correct_commit_recall | 0.609 | 0.046 | 0.569..0.661 |
| val_new_words_macro_top1 | 0.831 | 0.036 | 0.804..0.875 |
| val_new_words_n_samples | 109.000 | 0.000 | 109.000..109.000 |
| val_new_words_top1 | 0.832 | 0.032 | 0.807..0.872 |
| val_weak6_correct_commit_recall | 0.288 | 0.086 | 0.227..0.400 |
| val_weak6_macro_top1 | 0.528 | 0.014 | 0.514..0.542 |
| val_weak6_n_samples | 21.000 | 1.000 | 20.000..22.000 |
| val_weak6_top1 | 0.540 | 0.013 | 0.524..0.550 |
| ps_test_correct_commit_recall | 0.537 | 0.023 | 0.519..0.565 |
| ps_test_n_hedge_refused | 43.333 | 2.500 | 40.000..45.000 |
| test_correct_commit_recall | 0.533 | 0.033 | 0.505..0.570 |
| test_n_hedge_refused | 23.000 | 3.500 | 20.000..27.000 |
| val_correct_commit_recall | 0.603 | 0.041 | 0.560..0.642 |
| val_n_hedge_refused | 7.667 | 1.500 | 6.000..9.000 |
| ps_test_swap_good_thanks | 7.667 | 0.500 | 7.000..8.000 |
| ps_test_swap_happy_please | 0.667 | 0.500 | 0.000..1.000 |
| test_swap_good_thanks | 5.000 | 3.000 | 2.000..8.000 |
| test_swap_happy_please | 2.000 | 1.000 | 1.000..3.000 |
| val_swap_good_thanks | 1.667 | 1.000 | 1.000..3.000 |
| val_swap_happy_please | 1.000 | 1.000 | 0.000..2.000 |

## Does it beat the baseline? (decided on val_top1)

Adoption comparisons require matching explicit label-set and evaluation identities. Historical rows without them are not comparable. Expanded totals are not improvements over a smaller vocabulary.

| run | val top-1 | vs baseline | bigger than the spread? |
|---|---|---|---|
| rebuild1 | 0.613 | +0.000 | baseline |
| rebuild2 | 0.610 | -0.003 | no - inside the noise |


Two precision numbers appear in the tables: "typed precision, real words only" scores the gate's commits on clips that really are vocabulary words, while "typed precision, everything typed" also counts the commits it makes over REST/OTHER clips - all of which are wrong. These are offline commit-policy measurements, not a promise of live segmentation or sentence accuracy.

Each row is the mean over the seeds of one config, with its half-range. Configs are chosen on the val columns only; the test columns are reported, never used to decide. Comparisons require explicit matching label-set and evaluation identities; unknown historical identities do not qualify.

## What to fix

- Recommendations below use VAL only. Test/ps_test remain final, fixed-policy measurements, not configuration-selection inputs.
- VAL only, fixed p1 >= 0.85, margin >= 0.15, with saved pair/hedge rules: word commit share 71.0%, correct-commit recall 67.4%, commit precision 80.8%. Any future policy selection must use validation only, then be frozen before final test scoring. These are offline clips, not live accuracy.
- Hand detection over the SIGNING WINDOW averages 0.89 (clip-wide it is 0.44): the low clip number is the hands resting between signs, not a detection failure, and it is not the ceiling.
- MediaPipe is NOT what limits now, thanks, wait, when: the hand is visible in over 80% of their signing window and the model still misses them (now 0%, thanks 33%, wait 50%, when 50%). That is a features-and-data problem - the segment read-out in features v3 and more signers - not camera framing and not more epochs.
- Genuinely hard to see in under 75% of the window: come, sorry, hungry, doctor, me, you, hello, your - framing helps these, and only these.
- VAL 62.1% is an offline result only. Check core20 retention and new-word coverage separately; it does not establish live accuracy.
- Nothing was re-run to produce this page. Every number came from the files training wrote.

## Files

- words_summary: D:\sign language project\ASTL project\ASLT\Model\videoModel\reports\words_summary.json
- meta: D:\sign language project\ASTL project\ASLT\Model\videoModel\models\meta.json
- per_word: D:\sign language project\ASTL project\ASLT\Model\videoModel\reports\per_word.csv
- confused_pairs: D:\sign language project\ASTL project\ASLT\Model\videoModel\reports\confused_pairs.csv
- manifest: D:\sign language project\ASTL project\ASLT\Model\videoModel\cache\manifest.csv

Trained on ASL Citizen (use.txt: non-commercial research use) plus 2160 PopSign v2.1 clips (CC BY 4.0). No webcam frame was used for training or calibration, and the live demo writes nothing to disk.
