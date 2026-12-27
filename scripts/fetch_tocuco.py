"""Download TOC-UCO (Ayllón-Gavilán et al.) into data/external/TOC-UCO/ and check it against the files this study used.

TOC-UCO has no licence file, so its tables are not redistributed with this repository. The 20 TOC-UCO benchmark
targets, the training pool and the Colab bundles read them from data/external/TOC-UCO/TOC-UCO/ (the layout of the
official zip, extracted into data/external/TOC-UCO/).

    python scripts/fetch_tocuco.py           # download (if needed), extract, verify
    python scripts/fetch_tocuco.py --check   # verify an existing copy only

data/tocuco_sha256.csv records the copy used in the paper. The only accepted
updates are the verified rename and three auxiliary digests documented below.
Use --strict to require all 49 original digests.
"""
import argparse
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://www.uco.es/grupos/ayrna/datasets/TOC-UCO.zip"
DEST = ROOT / "data" / "external" / "TOC-UCO"
ZIP = ROOT / "data" / "external" / "TOC-UCO.zip"
MANIFEST = ROOT / "data" / "tocuco_sha256.csv"
SHORTLIST = ROOT / "benchmark" / "pilot_shortlist.csv"
ORIGINAL = "TOC-UCO/data/dr10_realState.csv"
RENAMED = "TOC-UCO/data/dr10_realEstate.csv"
# Official ZIP checked 28 December 2026. No data table gets a second digest.
UPDATED = {
    "TOC-UCO/metadata.csv": "abd1084f5075b760cc8e0450f92ead53a6fc185f7458b215237dfd6646a3161e",
    "TOC-UCO/train_masks.json": "00ca8548d3449aeed48653ef38dd3cf72adfff27921bf9c0f1f3cc1ecf3f96a4",
    "TOC-UCO/train_masks.pkl": "30eec8caee34d4e44eed1805bef1f8d0bbb025d9bdc81c4221edb418a7affd48",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(directory=DEST, *, strict=False):
    man = pd.read_csv(MANIFEST)
    pilot = pd.read_csv(SHORTLIST)
    tables = {Path(p.replace("\\", "/")).relative_to("data/external/TOC-UCO").as_posix()
              for p in pilot.loc[pilot.candidate_id.str.startswith("tocuco_"), "local_file"]}
    if len(tables) != 20 or not tables.issubset(man.path):
        raise SystemExit("Expected 20 distinct TOC-UCO benchmark tables in the recorded manifest.")
    matched, updated, errors = set(), [], []
    for r in man.itertuples():
        p = directory / r.path
        if r.path == ORIGINAL and (directory / RENAMED).is_file():
            if p.exists():
                errors.append(f"Both {ORIGINAL} and {RENAMED} are present")
                continue
            p = directory / RENAMED
            print(f"Upstream rename: {ORIGINAL} -> {RENAMED}")
        if not p.is_file():
            errors.append(f"Missing: {r.path}")
            continue
        digest = sha256(p)
        if digest == r.sha256:
            matched.add(r.path)
        elif digest == UPDATED.get(r.path):
            updated.append(r.path)
        else:
            errors.append(f"Unexpected SHA-256: {r.path} ({digest})")
    print(f"{len(matched)}/{len(man)} original checksums match")
    print(f"{len(matched & tables)}/{len(tables)} development tables match")
    if updated:
        print("Known upstream changes: " + ", ".join(updated))
    for error in errors:
        print(error)
    return not errors and not (strict and updated) and tables <= matched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only verify an existing copy")
    ap.add_argument("--strict", action="store_true", help="require all original checksums, including metadata and masks")
    args = ap.parse_args()
    if args.check:
        raise SystemExit(0 if verify(strict=args.strict) else 1)

    DEST.parent.mkdir(parents=True, exist_ok=True)
    # Check the ZIP in isolation so stale local files cannot hide missing downloads.
    with tempfile.TemporaryDirectory(dir=DEST.parent) as tmp:
        stage = Path(tmp)
        if not ZIP.exists():
            print(f"downloading {URL}")
            urllib.request.urlretrieve(URL, stage / ZIP.name)
            (stage / ZIP.name).replace(ZIP)
        with zipfile.ZipFile(ZIP) as z:
            z.extractall(stage)
        if not verify(stage, strict=args.strict):
            raise SystemExit("TOC-UCO verification failed. No extracted files were installed.")
        # Preserve paths in the frozen training pool and avoid counting the table twice.
        if (stage / RENAMED).exists():
            (stage / RENAMED).rename(stage / ORIGINAL)
        if (DEST / RENAMED).exists():
            raise SystemExit(f"Found {RENAMED} in the destination. Use --check or extract into a clean directory.")
        for name in pd.read_csv(MANIFEST).path:
            (DEST / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(stage / name, DEST / name)
    print(f"extracted to {DEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
