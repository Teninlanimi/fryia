"""Google Search Console (GSC) CSV loader and schema normalizer."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

COLUMN_ALIASES = {
    "query": ["query", "queries", "top queries", "keyword", "search query"],
    "page": ["page", "pages", "url", "landing page", "top pages"],
    "clicks": ["clicks", "click"],
    "impressions": ["impressions", "impression", "impr"],
    "ctr": ["ctr", "click-through rate"],
    "position": ["position", "avg position", "average position", "rank", "pos"],
    "page_title": ["page_title", "title", "meta title", "h1"],
    "page_type": ["page_type", "type", "content_type"],
    "site_id": ["site_id", "site", "domain", "property"],
}


def infer_page_type_from_url(url: str) -> str:
    """Infer coarse SEO page type from URL path structure when metadata is absent."""
    path = urlparse(str(url)).path.lower()
    if any(tok in path for tok in ("/docs", "/api-reference", "/developers", "/sdk", "/reference")):
        return "docs"
    if any(tok in path for tok in ("/pricing", "/plans", "/fees")):
        return "pricing"
    if any(tok in path for tok in ("/vs-", "/compare", "/comparison", "/alternatives")):
        return "comparison"
    if any(tok in path for tok in ("/glossary", "/wiki", "/definitions")):
        return "glossary"
    if any(tok in path for tok in ("/blog", "/learn", "/guides", "/insights", "/resources", "/article")):
        return "blog"
    if "/what-is" in path:
        return "glossary"
    if any(tok in path for tok in ("/login", "/signin", "/portal", "/dashboard", "/app")):
        return "login"
    if any(tok in path for tok in ("/signup", "/get-started", "/demo", "/onboard", "/buy", "/mint")):
        return "signup"
    if path in ("", "/"):
        return "home"
    return "product"


def extract_url_slug_text(url: str) -> str:
    """Convert URL path segments into readable tokens for lexical matching."""
    parsed = urlparse(str(url))
    raw = parsed.path.strip("/").replace("/", " ").replace("-", " ").replace("_", " ")
    return " ".join(raw.lower().split())


def _parse_ctr(series: pd.Series) -> pd.Series:
    """Parse CTR values whether represented as decimals (0.042) or percentages ('4.2%')."""
    if pd.api.types.is_numeric_dtype(series):
        vals = series.astype(float)
        return vals.where(vals <= 1.0, vals / 100.0)
    cleaned = series.astype(str).str.strip()
    is_pct = cleaned.str.endswith("%")
    numeric = pd.to_numeric(cleaned.str.rstrip("%"), errors="coerce").fillna(0.0)
    numeric = numeric.where(~is_pct, numeric / 100.0)
    return numeric.where(numeric <= 1.0, numeric / 100.0)


def load_gsc_csv(source: Path | str | object) -> pd.DataFrame:
    """Load a real or benchmark GSC CSV export and normalize columns.

    Accepts a file path or a file-like object (e.g., Streamlit UploadedFile).
    Requires at least `query`, `page`, `clicks`, `impressions`, and `position`.
    """
    raw = pd.read_csv(source)
    lower_map = {col.strip().lower(): col for col in raw.columns}

    rename_map: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lower_map:
                rename_map[lower_map[alias]] = canonical
                break

    df = raw.rename(columns=rename_map).copy()
    required = {"query", "page", "clicks", "impressions", "position"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            f"GSC CSV is missing required columns: {missing}. Found: {list(raw.columns)}"
        )

    df["query"] = df["query"].astype(str).str.strip()
    df["page"] = df["page"].astype(str).str.strip()
    df = df[(df["query"] != "") & (df["page"] != "")].copy()

    df["clicks"] = pd.to_numeric(df["clicks"], errors="coerce").fillna(0.0).clip(lower=0.0)
    df["impressions"] = (
        pd.to_numeric(df["impressions"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    df["position"] = pd.to_numeric(df["position"], errors="coerce").fillna(50.0).clip(lower=1.0)

    if "ctr" in df.columns:
        df["ctr"] = _parse_ctr(df["ctr"]).clip(0.0, 1.0)
    else:
        df["ctr"] = (df["clicks"] / df["impressions"].replace(0, pd.NA)).fillna(0.0).clip(0.0, 1.0)

    if "site_id" not in df.columns:
        df["site_id"] = df["page"].map(lambda u: urlparse(u).netloc.lower() or "uploaded_site")
    if "page_type" not in df.columns:
        df["page_type"] = df["page"].map(infer_page_type_from_url)
    if "page_title" not in df.columns:
        df["page_title"] = df["page"].map(extract_url_slug_text)

    return df.reset_index(drop=True)
