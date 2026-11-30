#!/usr/bin/env python3
"""Acquire V5.3 raw inputs and verify every required file against preserved SHA-256.

The original MIND Azure endpoint currently returns HTTP 409. Its current URL below
comes from recommenders-team/recommenders' official dataset loader. KuaiRec uses
the supplied repository's pinned mirror. Every mirror must match the preserved
file hashes; a differing version fails rather than silently replacing the data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "ml-1m": (
        "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
        {"ml-1m/ratings.dat": "ml-1m/ratings.dat", "ml-1m/users.dat": "ml-1m/users.dat"},
    ),
    "mind": (
        "https://huggingface.co/datasets/Recommenders/MIND/resolve/main/MINDsmall_train.zip",
        {"behaviors.tsv": "MINDsmall_train/behaviors.tsv", "news.tsv": "MINDsmall_train/news.tsv"},
    ),
    "jester": (
        "https://goldberg.berkeley.edu/jester-data/jester-data-1.zip",
        {"jester-data-1.xls": "jester/jester-data-1.xls"},
    ),
    "kuairec": (
        "https://huggingface.co/hiiamkik/miniOneRec-kuairec/resolve/010f9442e85c1b6c2367202b6541c4eb902e7a87/small_matrix.csv",
        {None: "kuairec/small_matrix.csv"},
    ),
    "lastfm": (
        "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip",
        {"user_artists.dat": "lastfm/user_artists.dat", "user_taggedartists-timestamps.dat": "lastfm/user_taggedartists-timestamps.dat"},
    ),
    "amazon-games": (
        "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/rating_only/Video_Games.csv.gz",
        {None: "amazon/Video_Games.csv.gz"},
    ),
    "amazon-music": (
        "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/rating_only/Musical_Instruments.csv.gz",
        {None: "amazon/Musical_Instruments.csv.gz"},
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(path: Path, expected: dict) -> dict:
    actual = {"size_bytes": path.stat().st_size, "sha256": sha256(path)}
    if actual != expected:
        raise ValueError(f"Dataset integrity mismatch: {path}; expected={expected}, actual={actual}")
    return actual


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT.parent / "real_data")
    ap.add_argument("--datasets", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--manifest", type=Path, help="Write acquisition/verification record to this path")
    args = ap.parse_args()
    expected = json.loads((ROOT / "configs/dataset_checksums_sha256.json").read_text())
    args.data_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for ds in args.datasets:
        url, members = SOURCES[ds]
        needed = [rel for rel in members.values() if not (args.data_dir / rel).is_file()]
        if needed:
            if args.verify_only:
                raise FileNotFoundError(f"Missing files for {ds}: {needed}")
            print(f"Downloading {ds}", flush=True)
            with tempfile.TemporaryDirectory(prefix="honestslate-data-") as tmp:
                archive = Path(tmp) / "download"
                request = urllib.request.Request(url, headers={"User-Agent": "HonestSlate-reproducibility/5.3"})
                with urllib.request.urlopen(request, timeout=120) as inp, archive.open("wb") as out:
                    shutil.copyfileobj(inp, out)
                z = zipfile.ZipFile(archive) if None not in members else None
                try:
                    for member, rel in members.items():
                        dest = args.data_dir / rel
                        staged = Path(tmp) / Path(rel).name
                        if member is None:
                            shutil.copyfile(archive, staged)
                        else:
                            # Extract selected members only; never extract arbitrary archive paths.
                            names = z.namelist()
                            selected = member if member in names else next(n for n in names if Path(n).name == Path(member).name)
                            with z.open(selected) as inp, staged.open("wb") as out:
                                shutil.copyfileobj(inp, out)
                        verify(staged, expected[rel])
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(staged, dest)
                finally:
                    if z is not None:
                        z.close()
        for rel in members.values():
            actual = verify(args.data_dir / rel, expected[rel])
            records.append({"dataset": ds, "relative_path": rel, "source_url": url, **actual, "matches_preserved_manifest": True})
            print(f"Verified {rel}", flush=True)
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps({"files": records, "verified_count": len(records)}, indent=2) + "\n")


if __name__ == "__main__":
    main()
