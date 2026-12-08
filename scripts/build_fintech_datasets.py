"""Build and save the Stablecoin & Fintech SEO Intent and GSC datasets."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.fintech_corpus import save_fintech_datasets


def main() -> None:
    intent_path, gsc_path = save_fintech_datasets()
    print(f"Saved fintech intent dataset: {intent_path}")
    print(f"Saved fintech GSC dataset:    {gsc_path}")


if __name__ == "__main__":
    main()
