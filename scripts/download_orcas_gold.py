"""Download the human-annotated ORCAS-I-gold.tsv benchmark from TU Wien Research Data."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ORCAS_GOLD_PATH, ORCAS_GOLD_URL, RAW_DIR


def download_orcas_gold(force: bool = False) -> Path:
    """Download ORCAS-I-gold.tsv if not already present."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if ORCAS_GOLD_PATH.exists() and not force:
        print(f"Already present: {ORCAS_GOLD_PATH} ({ORCAS_GOLD_PATH.stat().st_size} bytes)")
        return ORCAS_GOLD_PATH

    print(f"Downloading {ORCAS_GOLD_URL} -> {ORCAS_GOLD_PATH}...")
    req = urllib.request.Request(ORCAS_GOLD_URL, headers={"User-Agent": "seo-intent-project/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        content = resp.read()
    ORCAS_GOLD_PATH.write_bytes(content)
    print(f"Saved {ORCAS_GOLD_PATH} ({len(content)} bytes)")
    return ORCAS_GOLD_PATH


if __name__ == "__main__":
    download_orcas_gold(force="--force" in sys.argv)
