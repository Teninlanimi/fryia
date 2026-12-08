"""Loader and normalizer for the human-annotated ORCAS-I-gold.tsv benchmark."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from src.config import ORCAS_GOLD_PATH

ORCAS_TO_BRODER = {
    "Factual": "informational",
    "Instrumental": "informational",
    "Transactional": "transactional",
    "Navigational": "navigational",
    "Abstain": "abstain",
}


def extract_root_domain(url: str) -> str:
    """Extract normalized netloc without leading 'www.' for domain-grouped CV."""
    if not isinstance(url, str) or not url.strip():
        return "unknown"
    parsed = urlparse(url.strip())
    host = (parsed.netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host or "unknown"


def load_orcas_gold(
    path: Path = ORCAS_GOLD_PATH,
    include_abstain: bool = False,
) -> pd.DataFrame:
    """Load ORCAS-I-gold.tsv and normalize labels to Broder intent categories.

    Returns a DataFrame with columns:
    `qid`, `query`, `url`, `domain`, `label_manual`, `broder_intent`.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"ORCAS-I-gold.tsv not found at {path}. Run scripts/download_orcas_gold.py first."
        )

    df = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    df["broder_intent"] = df["label_manual"].map(ORCAS_TO_BRODER).fillna("abstain")
    df["domain"] = df["url"].map(extract_root_domain)
    df["query_clean"] = df["query"].str.strip().str.lower()

    if not include_abstain:
        df = df[df["broder_intent"] != "abstain"].copy()

    return df.reset_index(drop=True)
