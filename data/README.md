# data

## Overview
Manages the acquisition and verification of NASA C-MAPSS turbofan engine degradation datasets (`FD001` through `FD004`) into local storage.

## Interface
- `[download_cmapss.py:BASE_URL]`: Base remote URL repository for NASA C-MAPSS dataset files.
- `[download_cmapss.py:FILES_MAP]`: Dict mapping subset keys (`FD001`, `FD002`, `FD003`, `FD004`) to lists of required text file names.
- `[download_cmapss.py:download_file]`: `download_file(url: str, destination: Path) -> bool` — downloads a file from URL to destination with streaming and progress bar.
- `[download_cmapss.py:verify_file]`: `verify_file(filepath: Path) -> bool` — verifies file existence, non-zero file size, and readable non-empty text content.
- `[download_cmapss.py:main]`: CLI entrypoint for parsing `--subsets` arguments and managing download/verification workflows.

## Invariants
- `[download_cmapss.py:verify_file]`: File must exist and have non-zero size (`filepath.stat().st_size > 0`), and contain at least one line with one or more whitespace-separated tokens.
- `[download_cmapss.py:main]`: `--subsets` argument is strictly limited to choices `'FD001'`, `'FD002'`, `'FD003'`, `'FD004'`, `'all'` (where `'all'` expands to all four subsets).
- `[download_cmapss.py:main]`: Existing files that pass `verify_file` are skipped from re-downloading.
- `[download_cmapss.py:main]`: Exits with status code `1` via `sys.exit(1)` if any file fails downloading or verification.

## Side Effects
- `[download_cmapss.py:download_file]`: Creates parent directories, performs outbound HTTP GET requests via `requests.get`, writes binary content to disk, deletes `destination` on failure, and writes errors to `sys.stderr`.
- `[download_cmapss.py:main]`: Creates output directory on disk, logs progress to `sys.stdout`/`sys.stderr`, and may terminate with `sys.exit(1)`.

## Verification
- Run: `pytest`
