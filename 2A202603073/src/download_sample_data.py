"""
Reproducibility helper for Day 16 · Track A.

Downloads ONLY the 200 license-audited non-NoDerivs COCO val2017 images
(31 dev + 169 pool, excluding all 100 NoDerivs images) listed in data_manifest.csv,
verifies every file's SHA-256 checksum against data_manifest.csv, and optionally
downloads official COCO 2017 validation annotations so any reviewer can reproduce
the entire PoC from scratch on a clean machine or Google Colab.
"""

import argparse
import csv
import hashlib
import urllib.request
from pathlib import Path


COCO_IMG_BASE = "http://images.cocodataset.org/val2017"
COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, str(dest))


def main():
    parser = argparse.ArgumentParser(description="Download & verify the 200 COCO val2017 lab images from data_manifest.csv")
    parser.add_argument("--manifest", default=str(Path(__file__).resolve().parent.parent / "data_manifest.csv"))
    parser.add_argument("--target-dir", default=str(Path(__file__).resolve().parent.parent / "local_data"))
    parser.add_argument("--skip-annotations", action="store_true", help="Skip downloading 252MB annotations_trainval2017.zip")
    args = parser.parse_args()

    target = Path(args.target_dir)
    dev_dir = target / "dev"
    pool_dir = target / "pool"
    dev_dir.mkdir(parents=True, exist_ok=True)
    pool_dir.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(open(args.manifest, encoding="utf-8", newline="")))
    active = [r for r in rows if r["role"] in {"dev", "pool"} and r["rights_status"] == "allowed"]
    print(f"Found {len(active)} license-allowed images (dev+pool) in {args.manifest}")

    verified_ok = 0
    for idx, r in enumerate(active, 1):
        cid = int(r["source_item_id"])
        fname = f"{cid:012d}.jpg"
        dest = (dev_dir if r["role"] == "dev" else pool_dir) / fname
        if not dest.exists():
            url = f"{COCO_IMG_BASE}/{fname}"
            download_file(url, dest)
        digest = sha256_file(dest)
        if digest != r["checksum"]:
            raise RuntimeError(f"SHA-256 mismatch for {fname}: got {digest}, expected {r['checksum']}")
        verified_ok += 1
        if idx % 50 == 0 or idx == len(active):
            print(f"  Verified {idx}/{len(active)} images (SHA-256 match)")

    ann_zip = target / "annotations_trainval2017.zip"
    if not args.skip_annotations and not ann_zip.exists():
        print(f"Downloading official COCO annotations -> {ann_zip} ...")
        download_file(COCO_ANN_URL, ann_zip)

    print(f"\nDone! {verified_ok}/{len(active)} images verified.")
    print("Run the full experiment cleanly with:")
    print(
        f'  python src/run_experiment.py --ann-zip "{ann_zip}" '
        f'--dev-dir "{dev_dir}" --pool-dir "{pool_dir}" --model-dir "{target / "models"}" --device cpu'
    )


if __name__ == "__main__":
    main()
