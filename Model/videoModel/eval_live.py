"""Replay cached held-out clips through the real live path and count what it types.

This is the measurement the README quotes as "replaying the camera rule on
cached clips": every clip is pushed through `WordPredictor.update()` exactly as
a webcam frame would be, one landmark row at a time, and what it commits is
counted. It is not a webcam test - the landmarks are already extracted - but it
is the same segmentation, the same features, the same model and the same
decision rule as the camera pages use.

Reported per split:
  typed     share of real word clips that produced at least one commit
  precision share of all commits that named the right word
  recall    share of word clips that produced a *correct* commit
  other/rest slip  share of background samples that produced a commit

Usage (from Model/videoModel):
    python eval_live.py --splits test,ps_test --workers 6
    python eval_live.py --splits val --limit 200 --conf 0.6
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, dataset, extract, vocab  # noqa: E402

if TYPE_CHECKING:
    from src.predictor import WordPredictor

_PRED: WordPredictor | None = None
_SPLIT_VOCAB = None


def _init(conf: float | None, weights: str | None, tta: bool,
          agg: int, trim: bool) -> None:
    global _PRED
    import torch

    torch.set_num_threads(1)
    from src import predictor

    _PRED = predictor.WordPredictor(
        weights=Path(weights) if weights else None,
        min_conf=conf,
        # no hedge pairs here: this measures the plain gate, so a rebuild is
        # compared on the same rule rather than on its exceptions
        hedge_pairs={},
        tta=tta,
        seg_readings=agg,
        trim=trim,
    )


def _clip_tasks(split: str, limit: int | None) -> list[dict]:
    man = dataset._manifest((split,))
    if man.empty:
        return []
    spec = vocab.load_vocab()
    samples = dataset.build_samples((split,), None, man)
    if samples.empty:
        return []
    words = set(spec.labels)
    rows = []
    for _i, r in samples.iterrows():
        f = extract.landmark_file(r["video"])
        if not f.is_file():
            continue
        label = str(r["label"])
        kind = "rest" if r["kind"] == "rest" else (
            "other" if label == config.OTHER_LABEL else "word")
        if kind == "word" and label not in words:
            continue
        rows.append({"video": r["video"], "label": label, "kind": kind,
                     "start": int(r["start"]), "end": int(r["end"]),
                     "file": str(f)})
    if limit:
        rows = rows[: int(limit)]
    return rows


def _run_one(task: dict) -> dict:
    """Feed one clip through update() and report every commit it made."""
    arr = np.load(task["file"]).astype(np.float32)
    if task["kind"] != "rest":
        # a whole isolated clip, idle head and tail included: what a camera sees
        rows = arr
    else:
        rows = arr[task["start"]:task["end"]]
    if len(rows) == 0:
        return {**task, "frames": 0, "commits": [], "p1s": [], "states": {}}
    if _PRED is None:
        raise RuntimeError("Predictor has not been initialized")
    pred = _PRED
    pred.reset()
    commits, p1s, states, cuts = [], [], {}, []
    last = None
    for i, row in enumerate(rows):
        out = pred.update(row, ts_ms=int(i * 1000 / pred.fps))
        states[out["state"]] = states.get(out["state"], 0) + 1
        if out["segment_cut"]:
            p1s.append(float(out.get("p1") or 0.0))
            last = out
            if out["committed_word"]:
                commits.append(out["committed_word"])
            cuts.append(_cut(out, task))
    if last is None:
        # the clip ended while the hands were still up: flush the open segment
        out = pred.end_segment() if pred.manual_open else None
        if out is not None:
            p1s.append(float(out.get("p1") or 0.0))
            if out["committed_word"]:
                commits.append(out["committed_word"])
            cuts.append(_cut(out, task))
    return {**task, "frames": int(len(rows)), "commits": commits,
            "p1s": p1s, "states": states, "cuts": cuts,
            "final_p1": float(last.get("p1") or 0.0) if last else 0.0}


def _cut(out: dict, task: dict) -> dict:
    """One segment's reading before any threshold, so a floor can be swept later."""
    top = out.get("top3") or []
    p1 = float(top[0][1]) if top else 0.0
    p2 = float(top[1][1]) if len(top) > 1 else 0.0
    return {"split": task["split"], "kind": task["kind"],
            "label": task["label"], "word": top[0][0] if top else "",
            "p1": p1, "p2": p2,
            "p_other": float(out.get("p_other") or 0.0),
            "consistency": float(out.get("consistency") or 0.0)}


def at_floor(cuts: list[dict], floor: float, margin: float = 0.15,
             bg_margin: float = 0.0) -> dict:
    """What the commit rule would do at one floor / one OTHER gap (margin as shipped)."""
    bg = (config.REST_LABEL, config.OTHER_LABEL)
    ok = [c for c in cuts if c["p1"] >= floor and (c["p1"] - c["p2"]) >= margin
          and c["word"] not in bg
          and (c["p1"] - c.get("p_other", 0.0)) >= bg_margin]
    words = [c for c in cuts if c["kind"] == "word"]
    kept = {id(c) for c in ok}
    typed_clips = {id(c) for c in ok if c["kind"] == "word"}
    right = sum(1 for c in ok if c["kind"] == "word" and c["word"] == c["label"])
    other = [c for c in cuts if c["kind"] == "other"]
    rest = [c for c in cuts if c["kind"] == "rest"]
    return {
        "floor": round(float(floor), 2),
        "commits": len(ok),
        "precision": (right / len(ok)) if ok else None,
        "typed_share": (len(typed_clips) / len(words)) if words else None,
        "recall": (right / len(words)) if words else None,
        "other_slip": (sum(1 for c in other if id(c) in kept) / len(other)) if other else None,
        "rest_slip": (sum(1 for c in rest if id(c) in kept) / len(rest)) if rest else None,
    }


def sweep(cuts: list[dict], floors) -> list[dict]:
    return [at_floor(cuts, f) for f in floors]


def summarise(results: list[dict]) -> dict:
    word = [r for r in results if r["kind"] == "word"]
    other = [r for r in results if r["kind"] == "other"]
    rest = [r for r in results if r["kind"] == "rest"]
    commits = [(r["label"], c) for r in word for c in r["commits"]]
    right = sum(1 for lab, c in commits if c == lab)
    typed = sum(1 for r in word if r["commits"])
    correct_clips = sum(1 for r in word
                        if any(c == r["label"] for c in r["commits"]))
    out = {
        "word_clips": len(word),
        "commits": len(commits),
        "precision": (right / len(commits)) if commits else None,
        "typed_share": (typed / len(word)) if word else None,
        "recall": (correct_clips / len(word)) if word else None,
        "other_clips": len(other),
        "other_slip": (sum(1 for r in other if r["commits"]) / len(other))
                      if other else None,
        "rest_clips": len(rest),
        "rest_slip": (sum(1 for r in rest if r["commits"]) / len(rest))
                     if rest else None,
        "mean_p1_at_cut": (float(np.mean([p for r in word for p in r["p1s"]]))
                           if any(r["p1s"] for r in word) else None),
    }
    cuts = [c for r in results for c in r.get("cuts", [])]
    out["floor_sweep"] = sweep(cuts, np.linspace(0.5, 0.9, 9))
    # second axis: also require the reading to beat P(OTHER) by this much, which
    # is the word-vs-not-a-word question the plain floor cannot ask
    out["oov_sweep"] = [dict(at_floor(cuts, f, bg_margin=b), bg_margin=round(b, 2))
                        for f in (0.70, 0.75, 0.80, 0.85)
                        for b in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)]
    out["cuts"] = cuts if len(cuts) <= 4000 else None
    per_word = {}
    for r in word:
        w = per_word.setdefault(r["label"], {"n": 0, "typed": 0, "right": 0})
        w["n"] += 1
        if r["commits"]:
            w["typed"] += 1
        if any(c == r["label"] for c in r["commits"]):
            w["right"] += 1
    out["worst_words"] = sorted(
        ({"word": k, "n": v["n"], "typed": v["typed"] / v["n"],
          "right": v["right"] / v["n"]} for k, v in per_word.items()
         if v["n"] >= 5), key=lambda d: d["right"])[:10]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Replay cached clips through the live path.")
    ap.add_argument("--splits", default="test")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="clips per split")
    ap.add_argument("--conf", type=float, default=None,
                    help="override the live floor (default: the app's)")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--no-tta", action="store_true",
                    help="skip the mirrored reading at the commit")
    ap.add_argument("--legacy", action="store_true",
                    help="the old path exactly: one reading, at the cut, from "
                         "the untrimmed, unmirrored window (the baseline)")
    ap.add_argument("--decision-off", action="store_true",
                    help="aggregation and mirror averaging off, but keep the "
                         "idle-frame trim (isolates the trim)")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--no-cuts", action="store_true",
                    help="do not keep the per-cut readings in the json")
    a = ap.parse_args(argv)

    splits = [s.strip() for s in a.splits.split(",") if s.strip()]
    tasks = []
    for s in splits:
        for t in _clip_tasks(s, a.limit):
            t["split"] = s
            tasks.append(t)
    if not tasks:
        raise SystemExit("no cached clips for those splits - run src.extract first")
    tta = not (a.no_tta or a.legacy or a.decision_off)
    agg = 0 if (a.legacy or a.decision_off) else config.SEG_READINGS
    trim = not a.legacy
    print(f"replaying {len(tasks):,} clips through the live path "
          f"({a.workers} workers, floor "
          f"{a.conf if a.conf is not None else config.LIVE_CONFIDENCE_MIN}, "
          f"decision={'legacy cut-read' if a.legacy else f'top-{config.SEG_TOP_K} of {agg} + tta {tta}'}, "
          f"trim={'on' if trim else 'off'}), this takes a few minutes ...")

    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    results = []
    with ctx.Pool(a.workers, initializer=_init,
                  initargs=(a.conf, a.weights, tta, agg, trim)) as pool:
        for i, r in enumerate(pool.imap_unordered(_run_one, tasks, chunksize=8), 1):
            results.append(r)
            if i % 100 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    report = {}
    for s in splits:
        sub = [r for r in results if r["split"] == s]
        report[s] = summarise(sub)
        m = report[s]
        print(f"\n[{s}] {m['word_clips']} word clips, {m['other_clips']} OTHER, "
              f"{m['rest_clips']} REST")
        print(f"  typed     {100 * (m['typed_share'] or 0):5.1f}% of word clips")
        print(f"  precision {100 * (m['precision'] or 0):5.1f}% of {m['commits']} commits")
        print(f"  recall    {100 * (m['recall'] or 0):5.1f}% correct commit")
        if m["other_slip"] is not None:
            print(f"  OTHER slip {100 * m['other_slip']:5.1f}%")
        if m["rest_slip"] is not None:
            print(f"  REST slip  {100 * m['rest_slip']:5.1f}%")
        if m["mean_p1_at_cut"]:
            print(f"  mean p1 at cut {m['mean_p1_at_cut']:.3f}")
        print("  weakest: " + ", ".join(
            f"{w['word']} {100 * w['right']:.0f}%" for w in m["worst_words"][:6]))
        print("  floor sweep (typed / precision / OTHER slip):")
        for row in m["floor_sweep"]:
            print(f"    p1>={row['floor']:.2f}  "
                  f"{100 * (row['typed_share'] or 0):5.1f}%  "
                  f"{100 * (row['precision'] or 0):5.1f}%  "
                  f"{100 * (row['other_slip'] or 0):5.1f}%")

    if a.no_cuts:
        for m in report.values():
            m.pop("cuts", None)
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(f"\nwrote {a.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
