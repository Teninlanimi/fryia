"""Project configuration, paths, and intent taxonomy definitions."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"

ORCAS_GOLD_URL = (
    "https://researchdata.tuwien.ac.at/api/records/pp7xz-n9a06/files/ORCAS-I-gold.tsv/content"
)
ORCAS_GOLD_PATH = RAW_DIR / "ORCAS-I-gold.tsv"

FINTECH_INTENT_PATH = PROCESSED_DIR / "fintech_intent_queries.csv"
FINTECH_GSC_PATH = PROCESSED_DIR / "fintech_gsc_cannibalization.csv"

INTENT_LABELS = ("informational", "commercial", "transactional", "navigational")
BRODER_LABELS = ("informational", "transactional", "navigational")

# Maps 4-class SEO funnel taxonomy to 3-class Broder taxonomy used by ORCAS-I
SEO_TO_BRODER = {
    "informational": "informational",
    "commercial": "informational",
    "transactional": "transactional",
    "navigational": "navigational",
}

# Expected dominant page types for each search intent (used in query-page matching)
INTENT_TO_PAGE_TYPES = {
    "informational": {"blog", "glossary", "docs", "guide"},
    "commercial": {"comparison", "pricing", "blog", "product"},
    "transactional": {"product", "pricing", "signup", "docs"},
    "navigational": {"product", "docs", "login", "home", "pricing"},
}

RANDOM_SEED = 42
