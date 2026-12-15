"""Print the per-class accuracy and the confusion matrix of every trained seed.

Reads the per-seed reports that `src.train --seeds N` writes under
reports/seeds/<tag>-seed<seed>/ and prints, for each seed model:

  - per-class accuracy on the held-out test split (worst first)
  - the confusion matrix (true label -> predicted label, errors only)

Usage (from anywhere):
    python "D:/.../Model/videoModel/seed_report.py"
    python "D:/.../Model/videoModel/seed_report.py" --split val
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS_DIR = ROOT / "reports" / "seeds"
SPLIT_TAG = {"test": "", "val": "_val", "ps_test": "_ps_test"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def per_class(rows: list[dict[str, str]]) -> list[tuple[str, int, float]]:
    out = []
    for row in rows:
        label = row.get("label", "")
        if label in ("REST", "OTHER"):
            continue
        n = int(float(row.get("n_samples") or 0))
        top1 = float(row.get("top1") or 0.0)
        out.append((label, n, top1))
    return sorted(out, key=lambda r: (r[2], -r[1]))


def confusion(rows: list[dict[str, str]]) -> tuple[list[str], dict[tuple[str, str], int]]:
    labels = [c for c in rows[0] if c not in ("true", "n_true", "REST", "OTHER")] if rows else []
    cells = {}
    for row in rows:
        true = row.get("true", "")
        if true in ("REST", "OTHER"):
            continue
        for label in labels:
            value = int(float(row.get(label) or 0))
            if value:
                cells[(true, label)] = value
    return labels, cells


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="test", choices=sorted(SPLIT_TAG))
    ap.add_argument("--top", type=int, default=12,
                    help="show this many weakest classes per seed (default 12)")
    a = ap.parse_args(argv)
    tag = SPLIT_TAG[a.split]
    folders = sorted(p for p in SEEDS_DIR.glob("*") if p.is_dir())
    if not folders:
        print(f"No seed reports under {SEEDS_DIR}. Train with --seeds 3 first.")
        return 1
    for folder in folders:
        per_path = folder / f"per_word{tag}.csv"
        conf_path = folder / f"confusion_words{tag}.csv"
        if not per_path.is_file():
            continue
        rows = read_csv(per_path)
        total = sum(r[1] for r in per_class(rows))
        right = sum(r[1] * r[2] for r in per_class(rows))
        print("=" * 78)
        print(f"{folder.name}   split: {a.split}   clips: {total}   "
              f"per-class accuracy: {100 * right / max(total, 1):.1f}%")
        print("-" * 78)
        print(f"{'class':<14}{'clips':>6}{'accuracy':>10}")
        for label, n, top1 in per_class(rows)[: a.top]:
            print(f"{label:<14}{n:>6}{100 * top1:>9.1f}%")
        if conf_path.is_file():
            labels, cells = confusion(read_csv(conf_path))
            errors = {k: v for k, v in cells.items() if k[0] != k[1]}
            print("-" * 78)
            print("confusion matrix (wrong readings only): true -> predicted : count")
            if not errors:
                print("  none")
            for (true, pred), count in sorted(errors.items(), key=lambda kv: -kv[1])[: a.top]:
                print(f"  {true:<12} -> {pred:<12} : {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
