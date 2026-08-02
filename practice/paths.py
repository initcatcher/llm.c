"""Where the data lives.

The starter-pack download script scatters files across the repo (model weights
at the root, token files under dev/data/). Rather than depend on that layout,
`setup_data.py` gathers them into one directory and everything in practice/
reads from here.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "practice" / "data"
