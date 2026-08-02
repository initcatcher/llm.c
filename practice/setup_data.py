"""Gather the starter-pack files into practice/data/.

`dev/download_starter_pack.sh` scatters its downloads: model weights land at the
repo root, token files under dev/data/. This collects them into one place so
practice/ has a single stable path to read from (see practice/paths.py).

Files are moved, not copied — they total ~1.3GB and the originals are only
scratch locations. Re-runnable: already-gathered files are left alone.

Run from the repo root (the -m form matters — it puts the root on sys.path):

    bash dev/download_starter_pack.sh
    uv run python -m practice.setup_data
"""

import shutil
import sys

from practice.paths import DATA_DIR, REPO_ROOT

# filename -> where download_starter_pack.sh leaves it
SOURCES = {
    "gpt2_124M.bin": REPO_ROOT,
    "gpt2_124M_bf16.bin": REPO_ROOT,
    "gpt2_124M_debug_state.bin": REPO_ROOT,
    "gpt2_tokenizer.bin": REPO_ROOT,
    "tiny_shakespeare_train.bin": REPO_ROOT / "dev" / "data" / "tinyshakespeare",
    "tiny_shakespeare_val.bin": REPO_ROOT / "dev" / "data" / "tinyshakespeare",
    "hellaswag_val.bin": REPO_ROOT / "dev" / "data" / "hellaswag",
}


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    missing = []

    for filename, source_dir in SOURCES.items():
        destination = DATA_DIR / filename
        if destination.exists():
            print(f"  have  {filename}")
            continue

        source = source_dir / filename
        if not source.exists():
            missing.append(filename)
            print(f"  MISS  {filename}  (not at {source})")
            continue

        shutil.move(str(source), str(destination))
        print(f"  moved {filename}  ({destination.stat().st_size:,} bytes)")

    if missing:
        print(f"\n{len(missing)} file(s) missing. Run: bash dev/download_starter_pack.sh")
        return 1

    print(f"\nAll starter-pack files are in {DATA_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
