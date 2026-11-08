"""NASA C-MAPSS Dataset Downloader and Integrity Verifier.

Downloads turbofan engine degradation simulation files (train, test, and RUL)
for subsets FD001 and FD002 into the local raw data directory.
"""

import argparse
import os
import sys
from pathlib import Path
import requests
from tqdm import tqdm

BASE_URL = "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master/"

FILES_MAP = {
    "FD001": ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"],
    "FD002": ["train_FD002.txt", "test_FD002.txt", "RUL_FD002.txt"],
    "FD003": ["train_FD003.txt", "test_FD003.txt", "RUL_FD003.txt"],
    "FD004": ["train_FD004.txt", "test_FD004.txt", "RUL_FD004.txt"],
}


def download_file(url: str, destination: Path) -> bool:
    """Download a single file from a given URL to a destination path with progress tracking."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        total_size = int(response.headers.get("content-length", 0))

        with open(destination, "wb") as f, tqdm(
            desc=destination.name,
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
        return True
    except Exception as e:
        print(f"Error downloading {url}: {e}", file=sys.stderr)
        if destination.exists():
            destination.unlink()
        return False


def verify_file(filepath: Path) -> bool:
    """Check that the file exists, is non-empty, and has readable lines."""
    if not filepath.exists() or filepath.stat().st_size == 0:
        return False
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            lines = [f.readline() for _ in range(5)]
            return len(lines) > 0 and len(lines[0].split()) >= 1
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="Download NASA C-MAPSS dataset files.")
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=["FD001", "FD002"],
        choices=["FD001", "FD002", "FD003", "FD004", "all"],
        help="Subsets to download (default: FD001 FD002)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(Path(__file__).parent / "raw"),
        help="Output directory for raw data",
    )
    parser.add_argument(
        "--verify", action="store_true", help="Verify downloaded files integrity"
    )

    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    target_subsets = (
        ["FD001", "FD002", "FD003", "FD004"]
        if "all" in args.subsets
        else args.subsets
    )

    print(f"Target directory: {output_dir.resolve()}")
    print(f"Subsets to download: {', '.join(target_subsets)}")

    success_all = True
    for subset in target_subsets:
        files = FILES_MAP.get(subset, [])
        for fname in files:
            dest = output_dir / fname
            if dest.exists() and verify_file(dest):
                print(f"[OK] Already exists and verified: {fname}")
                continue

            print(f"Downloading {fname}...")
            url = BASE_URL + fname
            ok = download_file(url, dest)
            if not ok or not verify_file(dest):
                print(f"[FAIL] Could not download or verify: {fname}")
                success_all = False
            else:
                print(f"[SUCCESS] Downloaded: {fname} ({dest.stat().st_size:,} bytes)")

    if success_all:
        print("\nAll requested C-MAPSS dataset files are ready and validated.")
    else:
        print("\nSome files failed to download.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
