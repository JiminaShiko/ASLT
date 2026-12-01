"""Step 1 - acquire the ASL number datasets.

Same shape as the letter app's downloader: cached copies are reused, missing
datasets are downloaded, and absent credentials print a how-to instead of a
stack trace. The only real difference is the label mapper: folders are digits
(0-9, number_7, digit_3), and the letter folders that ship inside the
combined set are skipped rather than mislabelled.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

if __package__:
    from . import config  # noqa: E402
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import config  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MANIFEST = config.DATA_DIR / "datasets.json"


def kaggle_cache_root() -> Path:
    try:
        from kagglehub.cache import get_cache_folder

        return Path(get_cache_folder()) / "datasets"
    except Exception:
        return config.KAGGLEHUB_CACHE_DIR / "datasets"


def find_cached_version(ref: str) -> Path | None:
    """Return the newest *complete* cached copy of `owner/name`, if any."""
    owner, name = ref.split("/")
    base = kaggle_cache_root() / owner / name
    versions_dir = base / "versions"
    if not versions_dir.is_dir():
        return None
    best: tuple[int, Path] | None = None
    for entry in versions_dir.iterdir():
        if not entry.is_dir() or not entry.name.isdigit():
            continue
        ver = int(entry.name)
        if not (base / f"{ver}.complete").exists():
            # kagglehub writes the marker only once extraction succeeded
            continue
        if best is None or ver > best[0]:
            best = (ver, entry)
    return best[1] if best else None


def has_kaggle_credentials() -> bool:
    # KAGGLE_API_TOKEN may hold the token itself or the path of a file with it.
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    home = Path.home() / ".kaggle"
    for p in (
        Path(os.environ.get("KAGGLE_CONFIG_DIR", home)) / "kaggle.json",
        home / "kaggle.json",
        home / "access_token",
        home / "access_token.txt",
    ):
        if p.is_file():
            return True
    return False


# Credentials may live inside this folder: an access token or a legacy kaggle.json.
LOCAL_ACCESS_TOKEN_FILES = (
    Path(".secrets") / "kaggle_token.txt",
    Path(".secrets") / "access_token",
    Path("kaggle_token.txt"),
    Path("access_token"),
)
LOCAL_JSON_FILES = (Path("kaggle.json"), Path(".secrets") / "kaggle.json")
# The letter model already has credentials checked in (git-ignored); reuse them
# rather than asking for the same token twice.
SIBLING_JSON_FILES = (config.ROOT.parent / "asl_landmark_app" / "kaggle.json",)


def activate_local_credentials() -> tuple[str, Path | None]:
    """Point kagglehub at a credential in this folder; env vars win. Never returns the secret."""
    if os.environ.get("KAGGLE_API_TOKEN"):
        return "KAGGLE_API_TOKEN (environment)", None

    for rel in LOCAL_ACCESS_TOKEN_FILES:
        p = config.ROOT / rel
        if p.is_file() and p.read_text(encoding="utf-8", errors="ignore").strip():
            # kagglehub accepts a path here and reads the token from the file
            os.environ["KAGGLE_API_TOKEN"] = str(p)
            return "access token (project folder)", p

    env = os.environ.get("KAGGLE_CONFIG_DIR")
    if env:
        return "KAGGLE_CONFIG_DIR (environment)", Path(env) / "kaggle.json"

    for p in [config.ROOT / rel for rel in LOCAL_JSON_FILES] + list(SIBLING_JSON_FILES):
        if p.is_file():
            os.environ["KAGGLE_CONFIG_DIR"] = str(p.parent)
            return "kaggle.json (project folder)", p

    return "none", None


CREDENTIAL_HELP = """
Kaggle credentials are not configured, so datasets that are not already in the
local kagglehub cache cannot be downloaded.

  A. Access token (the current format, looks like KGAT_c5e...):
     https://www.kaggle.com/settings/api -> "Generate New Token"
     Save the single line as  <this folder>\\.secrets\\kaggle_token.txt
     (or set the KAGGLE_API_TOKEN environment variable to the token itself)

  B. Legacy key file (kaggle.json):
     "Create Legacy API Key" on the same page, then save it as
     <this folder>\\kaggle.json  (or  C:\\Users\\<you>\\.kaggle\\kaggle.json)

If the download then fails with 403, accept the dataset's terms once in the
browser: open its page and press Download.

Already-cached datasets work without credentials, so this step still completes.
""".strip()


def normalize_label(folder: str) -> str | None:
    """Map any dataset's folder name onto a number label, or None to skip it."""
    key = folder.strip().lower().replace("-", "_").replace(" ", "_")
    if key in config.IGNORED_LABELS:
        return None
    if key.isdigit() and key in config.LABEL_SET:
        return key
    for pref in ("number_", "numbers_", "digit_", "num_", "digits_", "num", "digit"):
        if key.startswith(pref):
            tail = key[len(pref):].strip("_")
            if tail.isdigit() and tail in config.LABEL_SET:
                return tail
    return None


def iter_letter_images(root: Path, spec: dict):
    """Yield (image_path, number_label, session_id); session namespaces splits.

    Kept as the shared extractor's name and signature: it imports this function.
    """
    if spec.get("letter_from") == "flat":
        # one label for the whole folder, e.g. hand-collected photos of one digit
        label = str(spec["label"])
        for f in sorted(root.rglob("*")):
            if _is_image(f, spec):
                yield f, label, root.name
        return

    if spec.get("letter_from") == "sub_folder":
        for group_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for label_dir in sorted(p for p in group_dir.iterdir() if p.is_dir()):
                label = normalize_label(label_dir.name)
                if label is None:
                    continue
                sid = f"{root.name}/{group_dir.name}"
                for f in sorted(label_dir.iterdir()):
                    if _is_image(f, spec):
                        yield f, label, sid
        return

    for label_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        label = normalize_label(label_dir.name)
        if label is None:
            continue
        if spec["session_from"] == "signer_folder":
            for sub in sorted(p for p in label_dir.iterdir() if p.is_dir()):
                for f in sorted(sub.iterdir()):
                    if _is_image(f, spec):
                        yield f, label, f"{label_dir.name}/{sub.name}"
            for f in sorted(label_dir.iterdir()):
                if _is_image(f, spec):
                    yield f, label, label_dir.name
        else:
            for f in sorted(label_dir.iterdir()):
                if _is_image(f, spec):
                    yield f, label, label_dir.name
            # one extra level, for sets that nest the class folders once more
            for sub in sorted(p for p in label_dir.iterdir() if p.is_dir()):
                for f in sorted(sub.iterdir()):
                    if _is_image(f, spec):
                        yield f, label, f"{label_dir.name}/{sub.name}"


def _is_image(path: Path, spec: dict) -> bool:
    if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
        return False
    prefix = spec.get("image_prefix")
    return path.name.startswith(prefix) if prefix else True


def _labels_in(p: Path) -> bool:
    """True when p's own children are number folders."""
    try:
        return any(normalize_label(d.name) for d in p.iterdir() if d.is_dir())
    except OSError:
        return False


def _unwrap(start: Path, spec: dict, depth: int = 3) -> Path:
    """Descend single wrapper folders whose name is not a label.

    Kaggle archives unpack into an extra directory named after the dataset
    (`Sign Language for Numbers/`, `combine_asl_data/`), and one set nests each
    class folder one more level (`ASL_Gestures_36_Classes/train/0`). Rather than
    hard-coding every wrapper name, walk down while the layout does not yet
    look like classes and there is exactly one way to go.
    """
    p = start
    for _ in range(depth):
        if spec.get("letter_from") == "sub_folder":
            if any(_labels_in(d) for d in p.iterdir() if d.is_dir()):
                return p
        elif _labels_in(p):
            return p
        subs = [d for d in p.iterdir() if d.is_dir() and d.name != "__MACOSX"]
        if len(subs) != 1:
            return p
        p = subs[0]
    return p


def locate_roots(ref_path: Path, spec: dict) -> list[Path]:
    """Find the real folder holding the class directories (handles nesting)."""
    found: list[Path] = []
    for rel in spec["roots"]:
        cand = ref_path / rel if rel else ref_path
        if not cand.is_dir():
            continue
        found.append(_unwrap(cand, spec))
    # A fallback root and a named root often unwrap to the SAME directory; equal
    # paths must collapse or every image is inventoried twice. Then keep only
    # the deepest of any nested pair, for the same reason.
    uniq: list[Path] = []
    for p in found:
        if p not in uniq:
            uniq.append(p)
    return [p for p in uniq if not any(q != p and p in q.parents for q in uniq)]


def inventory(result: dict, spec: dict) -> dict:
    """Count what is on disk for this spec; the shared tail of acquire()."""
    roots = locate_roots(Path(result["path"]), spec)
    if not roots:
        result.update(status="skipped_bad_layout",
                      note=f"no number folders found under {spec['roots']}")
        print(f"  [skip]   {spec.get('ref') or spec['id']} - unexpected folder layout")
        return result

    classes: dict[str, int] = {}
    n_bytes = 0
    for root in roots:
        for img, label, _session in iter_letter_images(root, spec):
            classes[label] = classes.get(label, 0) + 1
            try:
                n_bytes += img.stat().st_size
            except OSError:
                pass
    result.update(n_images=sum(classes.values()), n_bytes=n_bytes, classes=classes,
                  roots=[str(r) for r in roots])
    return result


def acquire(spec: dict, force: bool) -> dict:
    ref = spec.get("ref") or spec["id"]
    result = {"id": spec["id"], "ref": spec.get("ref"), "role": spec["role"],
              "license": spec["license"], "why": spec["why"],
              "status": "unknown", "path": None, "n_images": 0,
              "n_bytes": 0, "classes": {}, "note": ""}

    # kind="local" is only inventoried here, never fetched.
    if spec.get("kind") == "local":
        local = (config.ROOT / spec["path"]).resolve()
        if not local.is_dir():
            result.update(status="missing_local",
                          note=f"expected at {spec['path']}; create it and drop "
                               "your own photos in")
            print(f"  [skip]   {spec['id']} - {spec['path']} does not exist")
            return result
        result.update(status="local", path=str(local),
                      note="already on disk, nothing downloaded")
        print(f"  [local]  {spec['id']} -> {spec['path']}")
        return inventory(result, spec)

    cached = None if force else find_cached_version(spec["ref"])
    if cached is not None:
        result.update(status="cached", path=str(cached),
                      note="already in kagglehub cache, no download performed")
        print(f"  [cached] {spec['ref']}")
    else:
        if not has_kaggle_credentials():
            result.update(status="skipped_no_credentials",
                          note="no local Kaggle credentials and no cached copy")
            print(f"  [skip]   {spec['ref']} - not cached and no Kaggle credentials")
            return result
        print(f"  [download] {spec['ref']} ...")
        try:
            import kagglehub

            t0 = time.time()
            path = Path(kagglehub.dataset_download(spec["ref"], force_download=force))
            result.update(status="downloaded", path=str(path),
                          note=f"took {time.time() - t0:.0f}s")
        except Exception as exc:  # dead link, gated dataset, network, ...
            result.update(status="skipped_download_failed",
                          note=f"{type(exc).__name__}: {str(exc)[:180]}")
            print(f"  [skip]   {spec['ref']} -> {type(exc).__name__}: {str(exc)[:160]}")
            return result

    return inventory(result, spec)


def human(nbytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if nbytes < 1024 or unit == "TB":
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


def ensure_hand_model(quiet: bool = False) -> Path:
    """The MediaPipe task file, copied from the letter app when it already has it."""
    config.ensure_dirs()
    if config.HAND_MODEL_PATH.is_file() and config.HAND_MODEL_PATH.stat().st_size > 1_000_000:
        if not quiet:
            print(f"  [ok] hand model already present ({human(config.HAND_MODEL_PATH.stat().st_size)})")
        return config.HAND_MODEL_PATH
    src = config.LETTER_APP_HAND_MODEL
    if src.is_file() and src.stat().st_size > 1_000_000:
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, config.HAND_MODEL_PATH)
        if not quiet:
            print(f"  [copy] hand model from {src}")
        return config.HAND_MODEL_PATH
    for url in config.HAND_MODEL_URLS:
        try:
            if not quiet:
                print(f"  [download] {url}")
            urllib.request.urlretrieve(url, config.HAND_MODEL_PATH)  # noqa: S310
            if config.HAND_MODEL_PATH.stat().st_size > 1_000_000:
                return config.HAND_MODEL_PATH
        except Exception as exc:
            if not quiet:
                print(f"  [warn] {type(exc).__name__}: {exc}")
    raise SystemExit(
        "Could not obtain hand_landmarker.task. Download it manually from\n"
        f"  {config.HAND_MODEL_URLS[0]}\n"
        f"and save it to {config.HAND_MODEL_PATH}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download/locate the ASL number datasets (0-9).")
    ap.add_argument("--force", action="store_true",
                    help="re-download even if a cached copy exists")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    config.ensure_dirs()
    cred_kind, cred_path = activate_local_credentials()
    print("== Step 1: number datasets ==")
    print(f"cache root: {kaggle_cache_root()}")
    if cred_path is not None:
        print(f"Kaggle credentials: {cred_kind} -> {cred_path}")
    elif cred_kind != "none":
        print(f"Kaggle credentials: {cred_kind}")
    print(f"Kaggle credentials present: {has_kaggle_credentials()}")
    if not has_kaggle_credentials():
        print(CREDENTIAL_HELP)

    results = []
    for spec in config.DATASETS:
        results.append(acquire(spec, args.force))

    usable = [r for r in results if r["n_images"] > 0]
    print("\n-- summary --")
    per_class: dict[str, int] = {}
    for r in results:
        cov = len(r["classes"])
        rng = ""
        if r["classes"]:
            keys = sorted(r["classes"], key=lambda k: (len(k), k))
            rng = f" (has {','.join(keys)})"
            for k, v in r["classes"].items():
                per_class[k] = per_class.get(k, 0) + v
        print(f"  {r['id']:<12} {r['status']:<24} {r['n_images']:>7} imgs  "
              f"{cov:>2} classes{rng}  {human(r['n_bytes'])}")
        print(f"      license: {r['license']}")
        if r["note"]:
            print(f"      note:    {r['note']}")

    if not usable:
        raise SystemExit("No dataset is available locally and none could be "
                         "downloaded. Fix Kaggle credentials (see above) and re-run.")

    missing = [r["id"] for r in results if r["n_images"] == 0]
    if missing:
        print(f"\n  WARNING: continuing without {missing}")

    print("\n-- images per number --")
    for label in config.LABELS:
        n = per_class.get(label, 0)
        flag = "  <-- no data" if n == 0 else ("  (thin)" if n < 50 else "")
        print(f"  {label:>2}: {n:>6}{flag}")

    # Store project-relative paths: the manifest is tracked, the data is not.
    for result in results:
        for key in ("path", "roots"):
            value = result.get(key)
            if not value:
                continue
            paths = value if isinstance(value, list) else [value]
            stored = []
            for item in paths:
                path = Path(item).resolve()
                try:
                    stored.append(path.relative_to(config.ROOT).as_posix())
                except ValueError:
                    stored.append(str(path))
            result[key] = stored if isinstance(value, list) else stored[0]

    MANIFEST.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {MANIFEST.relative_to(config.ROOT)}")

    print("\n-- MediaPipe hand model --")
    print(f"  {ensure_hand_model(quiet=args.quiet)}")

    gaps = sorted(config.LABEL_SET - set(per_class), key=int)
    if gaps:
        print(f"\n  numbers with NO data anywhere: {', '.join(gaps)}")
        print("  check that each digit 0-9 has examples in the downloaded datasets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
