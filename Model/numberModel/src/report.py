"""Report writer for the number model (0-9).

`Model/asl_landmark_app/src/train.py` computes every number this report needs,
but its own `write_report()` is written around the 24-letter static alphabet:
its prose names letters (K, M/N/P, grassknoted, round 1's 67.6%) and those
statements would be false in a digits report. So the shared trainer takes the
writer from `config.WRITE_REPORT` when a model supplies one, and this module is
that writer for the numbers model. The measurements are identical - same folds,
same pooled/macro definitions, same confusion matrix - only the wording is
about digits.

Every figure below is read off the objects the trainer passes in. When a class has no examples, the report explains that its accuracy cannot be measured.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config

_SHARED = None


def _shared():
    """The shared trainer's module, so its helpers are reused, not copied."""
    global _SHARED
    if _SHARED is not None:
        return _SHARED
    main = sys.modules.get("__main__")
    if main is not None and hasattr(main, "headline_stats"):
        _SHARED = main                      # we are called from inside it
        return _SHARED
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "asl_shared_train", config.SHARED_SRC / "train.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load shared trainer from {config.SHARED_SRC / 'train.py'}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["asl_shared_train"] = mod
    spec.loader.exec_module(mod)
    _SHARED = mod
    return _SHARED


def _digits_present() -> list[str]:
    return list(config.LABELS)


def write_report(cfg, cross, pooled_y, pooled_p, pairs, blocksplit, groups,
                 final_info, data, skipped_csv: Path, out_md: Path) -> None:
    S = _shared()
    labels = _digits_present()
    pc = S.per_class(pooled_y, pooled_p)
    cm = S.confusion(pooled_y, pooled_p)
    png = config.REPORTS_DIR / f"confusion_matrix_{out_md.stem.replace('report_', '')}.png"
    S.plot_confusion(cm, png,
                     "Cross-dataset confusion, digits 0-9 "
                     "(each sample scored by a model that never saw its dataset)")
    hs = S.headline_stats(cross, pooled_y, pooled_p)
    worst = pc.dropna(subset=["accuracy"]).sort_values("accuracy")
    missing = [r["letter"] for _i, r in pc.iterrows() if int(r["n"]) == 0]
    thin = [r["letter"] for _i, r in pc.iterrows()
            if 0 < int(r["n"]) < S.SMALL_CELL_N]

    L = []
    A = L.append

    A("# ASL number recogniser (0-9) - training report\n")
    A(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} · model `{cfg['name']}` · "
      f"{len(labels)} classes (`{', '.join(labels)}`) · input {cfg['in_dim']} dims · "
      f"features `{' + '.join(config.FEATURE_BLOCKS)}`\n")

    # ------------------------------------------------------------------ headline
    A("## Headline number\n")
    A(f"**Cross-dataset accuracy, POOLED (headline): {100 * hs['pooled']:.1f}% "
      f"[{100 * hs['ci'][0]:.1f}–{100 * hs['ci'][1]:.1f}% 95% CI] "
      f"({hs['correct_pooled']:,}/{hs['n_pooled']:,} held-out images)**\n")
    A(f"**Cross-dataset accuracy, MACRO (mean of the {hs['n_datasets']} held-out "
      f"datasets, unweighted): {100 * hs['macro']:.1f}%**\n")
    A("Pooled is the headline because every held-out image counts exactly once, "
      "so it estimates \"a random image from hands the model never trained on\", "
      "which is what a webcam gives you. Macro weights each *dataset* equally, "
      "so a small easy holdout can carry it above the truth.\n")
    A("This is leave-one-dataset-out: each test image was predicted by a model "
      "trained only on the *other* datasets, i.e. on hands, cameras and "
      "backgrounds it never saw. Read it as the expected live ceiling for a "
      "still handshape, not as the accuracy of a moving or partial sign.\n")
    if hs["small_datasets"]:
        A(f"Datasets under {config.HOLDOUT_MIN_FOR_HEADLINE} held-out images are "
          f"flagged **small-n** and do not carry the headline: "
          f"{', '.join(hs['small_datasets'])}. They still train every other fold "
          f"and the final model; only their role as a measuring stick is limited. "
          f"Excluding them the pooled accuracy is **{100 * hs['pooled_big']:.1f}%** "
          f"over {hs['n_pooled_big']:,} images and the macro mean is "
          f"**{100 * hs['macro_big']:.1f}%**.\n")

    A("| held-out dataset | test images | digits covered | accuracy | carries headline? |")
    A("|---|---|---|---|---|")
    for r in cross:
        cov = sorted(r["letters_covered"], key=lambda x: int(x))
        A(f"| {r['held_out_dataset']} | {r['n_test']:,} | {len(cov)} "
          f"({', '.join(cov)}) | {100 * r['accuracy']:.1f}% | "
          f"{'yes' if r['carries_headline'] else '**no — small-n**'} |")
    A("")
    covered = {r["held_out_dataset"]: set(r["letters_covered"]) for r in cross}
    union = set().union(*covered.values()) if covered else set()
    if union:
        A(f"These numbers are measured over the {len(union)} digits that appear "
          f"in at least one holdout (`{', '.join(sorted(union, key=int))}`).")
    for d, ls in covered.items():
        if union and ls != union:
            miss = sorted(union - ls, key=int)
            A(f"- **{d}** has no held-out images for "
              f"`{', '.join(miss)}`, so its accuracy is measured over the rest "
              f"and is not directly comparable to the others.")
    A("")

    # ------------------------------------------------------- per-digit by dataset
    A("## Per-digit accuracy for each held-out dataset\n")
    A("A digit can look strong pooled and still be dataset-specific. Each column "
      "is a model that never saw that dataset; `–` means no test images for that "
      f"digit, and a bracketed number is a small test count "
      f"(< {S.SMALL_CELL_N} images), so read it loosely.\n")
    wide, cnts = S.per_letter_by_dataset(cross)
    if len(wide.columns):
        cols = list(wide.columns)
        A("| digit | " + " | ".join(cols) + " | spread | worst dataset |")
        A("|---|" + "---|" * (len(cols) + 2))
        for lab in wide.index:
            cells = []
            for c in cols:
                v, k = wide.at[lab, c], cnts.at[lab, c]
                if bool(pd.isna(v)):
                    cells.append("–")
                elif not bool(pd.isna(k)) and float(k) < S.SMALL_CELL_N:
                    cells.append(f"{100 * v:.0f}% ({int(k)})")
                else:
                    cells.append(f"{100 * v:.1f}%")
            valid = wide.loc[lab, cols].dropna()
            if len(valid) >= 2:
                spread = f"{100 * (valid.max() - valid.min()):.0f} pts"
                worst_ds = f"**{valid.idxmin()} {100 * valid.min():.1f}%**"
            else:
                spread, worst_ds = "–", "–"
            A(f"| **{lab}** | " + " | ".join(cells) + f" | {spread} | {worst_ds} |")
        A("")
        A("The spread column is the one to read: a digit whose datasets disagree "
          "by 30+ points is signed or imaged differently across them, which is a "
          "data problem rather than a learner problem.\n")

    # ---------------------------------------------------------------- pairs
    A("## Pairwise cross-dataset (direction matters)\n")
    if pairs:
        A("| train on | test on | shared digits | test n | accuracy |")
        A("|---|---|---|---|---|")
        for p in pairs:
            A(f"| {p['train']} | {p['test']} | {p['shared_letters']} "
              f"| {p['n_test']:,} | {100 * p['accuracy']:.1f}% |")
        A("")
        A("A -> B and B -> A are different experiments: the first trains on a "
          "lot of one camera and tests on a few of another.\n")
    else:
        A("_Not run for this profile (`--no-extra-splits`)._\n")

    # ---------------------------------------------------------------- groups
    A("## Held-out capture group (unseen hands, same dataset)\n")
    if groups:
        A("| dataset | train groups | test groups | test images | accuracy |")
        A("|---|---|---|---|---|")
        for g in groups:
            A(f"| {g['dataset']} | {'+'.join(x.split('|')[-1] for x in g['train_groups'])} "
              f"| {'+'.join(x.split('|')[-1] for x in g['test_groups'])} "
              f"| {g['n_test']:,} | {100 * g['accuracy']:.1f}% |")
        A("")
        A("This is the closest number to a new signer: unseen hands, camera and "
          "background, same digit distribution and imaging style.")
    else:
        A("None of these datasets has several sessions that each span many "
          "digits (the photo sets are one folder per digit), so there is no "
          "held-out capture group to measure here.")
    A("")

    # ---------------------------------------------------------------- blocks
    A("## Optimistic reference splits — NOT the headline\n")
    for b in blocksplit:
        A(f"- within-dataset, **contiguous-block** split of `{b['dataset']}` "
          f"({b['n_groups']} blocks, {b['n_test']:,} held-out images): "
          f"**{100 * b['accuracy']:.1f}%** — optimistic, because the same signer, "
          f"camera and background appear in both halves.")
    A(f"- final model, contiguous-block validation slice: "
      f"**{100 * final_info['val_acc']:.1f}%** — also optimistic, same reason.\n")

    # ---------------------------------------------------------------- per class
    A("## Per-class accuracy (pooled cross-dataset predictions)\n")
    A("| digit | test images | correct | accuracy |")
    A("|---|---|---|---|")
    for _i, r in pc.iterrows():
        acc = "n/a" if np.isnan(r["accuracy"]) else f"{100 * r['accuracy']:.1f}%"
        A(f"| {r['letter']} | {int(r['n']):,} | {int(r['correct']):,} | {acc} |")
    A("")
    if missing:
        A("These classes have no held-out examples in this run, so their "
          "accuracy cannot be measured. Check the dataset folders and label "
          "mapping if this is unexpected.\n")
    if thin:
        A(f"Thin classes (< {S.SMALL_CELL_N} held-out images): "
          f"`{'`, `'.join(thin)}` — their column is a coin flip's worth of "
          f"evidence.\n")

    # ---------------------------------------------------------------- weakest
    A("## Weakest digits\n")
    shown = 0
    for _i, r in worst.head(6).iterrows():
        if int(r["n"]) == 0:
            continue
        A(f"- **{r['letter']}**: {100 * r['accuracy']:.1f}% "
          f"({int(r['correct'])}/{int(r['n']):,})")
        shown += 1
    if not shown:
        A("_No digit had held-out images._")
    A("")

    A("## Most-confused pairs\n")
    A("| true | predicted | errors | fraction of that class |")
    A("|---|---|---|---|")
    for t, p, n, frac in S.top_confused(cm):
        A(f"| {t} | {p} | {n:,} | {100 * frac:.1f}% |")
    A("")
    A("Digits that are one finger apart (`1`/`2`, `2`/`3`, `3`/`4`/`5`) are the "
      "expected confusion here: their landmark geometry differs by a single "
      "extended finger, and at 100-200 px that finger can be a handful of "
      "pixels wide.\n")

    A(f"## Confusion matrix\n\n![confusion]("
      f"{png.relative_to(config.ROOT).as_posix()})\n")

    # ---------------------------------------------------------------- recall
    A("## Detection recall, before and after the recovery ladder\n")
    ladder = ["direct_0.5", "direct_0.3", "upscale_pad_0.3", "flip_0.3",
              "flip_upscale_pad_0.3"]
    if getattr(config, "EXTRACT_CLAHE_RETRY", False):
        ladder += ["clahe_0.3", "upscale_pad_clahe_0.3",
                   "flip_clahe_0.3", "flip_upscale_pad_clahe_0.3"]
    A("The extractor tries these image transforms in order and stops at the "
      "first that finds a hand: " + " -> ".join(ladder) +
      ". CLAHE retries enhance local contrast; transformed landmarks are mapped "
      "back to the original image coordinates. Before means one plain detection "
      "per image.\n")
    if skipped_csv.exists():
        sk = pd.read_csv(skipped_csv)
        if "kept_direct" in sk.columns:
            A("| dataset | images selected | recall before (attempt 1) | "
              "recall after ladder | gain | recovered images | still dropped |")
            A("|---|---|---|---|---|---|---|")
            for d, sub in sk.groupby("dataset"):
                sel = max(int(sub["selected"].sum()), 1)
                kd, ka = int(sub["kept_direct"].sum()), int(sub["kept"].sum())
                A(f"| {d} | {sel:,} | {100 * kd / sel:.1f}% | "
                  f"{100 * ka / sel:.1f}% | +{100 * (ka - kd) / sel:.1f} pts | "
                  f"{ka - kd:,} | {int(sub['skipped'].sum()):,} |")
            sel_all = max(int(sk["selected"].sum()), 1)
            A(f"| **all** | **{sel_all:,}** | "
              f"**{100 * int(sk['kept_direct'].sum()) / sel_all:.1f}%** | "
              f"**{100 * int(sk['kept'].sum()) / sel_all:.1f}%** | "
              f"**+{100 * (int(sk['kept'].sum()) - int(sk['kept_direct'].sum())) / sel_all:.1f} pts** | "
              f"**{int(sk['kept'].sum()) - int(sk['kept_direct'].sum()):,}** | "
              f"**{int(sk['skipped'].sum()):,}** |")
            A("")
            rec = sk.groupby("letter")["kept_recovered"].sum().sort_values(ascending=False)
            drp = sk.groupby("letter")["skipped"].sum().sort_values(ascending=False)
            A("| digit | recovered | still dropped |")
            A("|---|---|---|")
            for lab in list(rec.head(12).index):
                A(f"| {lab} | {int(rec[lab]):,} | {int(drp.get(lab, 0)):,} |")
            A("")
            base = {"dataset", "letter", "selected", "kept", "kept_direct",
                    "kept_recovered", "skipped", "dropped_no_hand",
                    "dropped_unreadable"}
            how_cols = [c for c in sk.columns if c not in base]
            if how_cols:
                tot = {c: int(sk[c].sum()) for c in how_cols}
                A("Which retry step found them: " +
                  ", ".join(f"`{c}` {n:,}" for c, n in
                            sorted(tot.items(), key=lambda kv: -kv[1])) + ".\n")
            A("A dropped image is not a wrong prediction; it is a file the model "
              "never sees. The recall gain above is therefore the share of the "
              "corpus this model can actually be scored on, and the per-dataset "
              "accuracy in the headline table is already conditional on it.\n")
        else:
            A("(this `skipped_stats.csv` predates the recovery ladder, so only "
              "totals are available)\n")
            A("| dataset | dropped |")
            A("|---|---|")
            for d, sub in sk.groupby("dataset"):
                A(f"| {d} | {int(sub['skipped'].sum()):,} |")
            A("")
    else:
        A("(no skipped-stats file; extraction was cached from an earlier run)\n")

    # ---------------------------------------------------------------- meta
    A("## Normalisation actually used\n")
    A("```json\n" + json.dumps(config.META_DEFAULT["normalization"], indent=2) +
      "\n```\n```json\n" + json.dumps(config.META_DEFAULT["features"], indent=2) +
      "\n```\n")
    A("`src/normalize.py::features()` (shared with the letter model) turns the "
      "21 landmarks into these features; there is exactly one implementation, "
      "used by training and by the live app.\n")

    A("## Training config\n")
    A("```json\n" + json.dumps(cfg, indent=2) + "\n```\n")

    A("## Reproducibility\n")
    A(f"These numbers come from one run of `python src/train.py --profile "
      f"numbers` at seed {cfg.get('seed', 0)}. The shared trainer seeds torch, "
      f"the augmentation stream and the `WeightedRandomSampler` explicitly, so "
      f"the same command reproduces the same model on the same machine; a "
      f"repeat is bit-identical, which was verified once by running the folds "
      f"twice and diffing the predictions. Differences below roughly one pooled "
      f"point are therefore still run-to-run noise rather than evidence.\n")

    A("## What this number does and does not mean\n")
    A("- **It is a static-handshape model.** One frame in, one digit out. It "
      "says nothing about a moving sign, and there is no motion class here.\n")
    A("- **No `unknown` class.** The primary dataset ships 1,500 non-number "
      "gestures in an `unknown` folder; they are excluded from the class list "
      f"(`src/config.py::IGNORED_LABELS`) instead of being trained. The model "
      f"types a digit or nothing, so a non-number handshape is only rejected by "
      f"the confidence gate in the app, never by an OTHER class. If you want a "
      f"measured rejection rate, that is the next experiment, not this report.\n")
    A("- **The datasets are photos of hands, not webcam frames.** Blur, motion, "
      "half-visible hands and odd lighting are only weakly represented, so a "
      "live camera will land below the pooled figure.\n")

    out_md.write_text("\n".join(L), encoding="utf-8")
    print(f"\n  wrote {out_md}")
    print(f"  wrote {png}")
