"""Download PathMNIST into data/raw and check that the file is complete.

I kept this as a small script so I do not have to commit the 205 MB data file
to git. Run it from the project root:

    python scripts/download_pathmnist.py
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/records/10519652/files/pathmnist.npz"
EXPECTED_MD5 = "a8b06965200029087d5bd730944a56c1"


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(destination: Path, force: bool = False) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not force:
        current = md5sum(destination)
        if current == EXPECTED_MD5:
            print(f"Already downloaded and verified: {destination}")
            return
        print("Existing file has the wrong checksum. Downloading again.")
        destination.unlink()

    print(f"Downloading PathMNIST to {destination} ...")
    try:
        urllib.request.urlretrieve(URL, destination)
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        raise

    actual = md5sum(destination)
    if actual != EXPECTED_MD5:
        raise RuntimeError(
            f"Checksum mismatch: expected {EXPECTED_MD5}, got {actual}"
        )

    print(f"Download complete. MD5 verified: {actual}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/pathmnist.npz"),
        help="Where to save the dataset file.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Download again even if the file already exists.",
    )
    args = parser.parse_args()
    download(args.output, force=args.force)


if __name__ == "__main__":
    main()
