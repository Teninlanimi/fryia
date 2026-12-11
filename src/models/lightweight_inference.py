"""Pure-Python inference engine for Vercel serverless deployment (zero ML package deps).

Reads weights exported to `artifacts/lightweight_models.json` and mirrors the exact
scikit-learn FeatureUnion (word TF-IDF + char_wb TF-IDF + MaxAbsScaler structure)
and LogisticRegression pipelines within 1e-6 numerical tolerance.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

from src.config import ARTIFACTS_DIR, INTENT_TO_PAGE_TYPES

LIGHTWEIGHT_MODEL_PATH = ARTIFACTS_DIR / "lightweight_models.json"

_WH_PREFIXES = ("what", "how", "why", "who", "when", "where", "is", "are", "can", "does", "do")
_INFO_CUES = ("guide", "explained", "overview", "meaning", "difference", "requirements", "rules", "what is")
_COMMERCIAL_CUES = (
    "vs", "versus", "best", "top", "compare", "comparison", "alternatives",
    "pricing", "cost", "cheapest", "highest", "review", "providers", "software", "vendors",
)
_TRANSACTIONAL_CUES = (
    "buy", "convert", "swap", "mint", "redeem", "open", "create", "apply",
    "enable", "integrate", "embed", "launch", "deploy", "stake", "deposit",
    "send", "accept", "book", "request", "start", "get", "download", "sign up",
)
_NAV_CUES = (
    "login", "sign in", "portal", "dashboard", "console", "docs", "documentation",
    "api reference", "transparency", "attestation", "register", "explorer",
    "github", "sandbox", "status", "app", "terms", "pdf",
)
_FINTECH_TOKENS = (
    "usdc", "usdt", "eurc", "pyusd", "dai", "rlusd", "usde", "stablecoin",
    "stablecoins", "ach", "sepa", "swift", "fednow", "iban", "mica", "kyb",
    "kyc", "aml", "treasury", "t-bill", "t-bills", "onramp", "offramp",
    "cctp", "mpc", "baas",
)
_REGION_PREFIXES = {"us", "uk", "eu", "ca", "au", "de", "fr", "ng", "sg", "global", "en"}
_WORD_RE = re.compile(r"(?u)\b\w\w+\b")
_ALNUM_RE = re.compile(r"[a-z0-9]+")


def _count_phrase_hits(text: str, cues: tuple[str, ...]) -> int:
    hits = 0
    for cue in cues:
        if " " in cue:
            if cue in text:
                hits += 1
        elif re.search(rf"\b{re.escape(cue)}\b", text):
            hits += 1
    return hits


def _extract_structure_features(query: str) -> list[float]:
    q = (query or "").strip().lower()
    tokens = q.split()
    n_tok = len(tokens)
    avg_len = (sum(len(t) for t in tokens) / n_tok) if n_tok else 0.0
    starts_wh = 1.0 if (tokens and tokens[0] in _WH_PREFIXES) else 0.0
    has_dot = 1.0 if ("." in q or ".com" in q or ".io" in q or ".gov" in q) else 0.0
    has_digit = 1.0 if any(ch.isdigit() for ch in q) else 0.0
    return [
        float(len(q)),
        float(n_tok),
        float(avg_len),
        starts_wh,
        float(_count_phrase_hits(q, _INFO_CUES)),
        float(_count_phrase_hits(q, _COMMERCIAL_CUES)),
        float(_count_phrase_hits(q, _TRANSACTIONAL_CUES)),
        float(_count_phrase_hits(q, _NAV_CUES)),
        has_dot,
        has_digit,
        float(_count_phrase_hits(q, _FINTECH_TOKENS)),
    ]


def _word_ngrams(text: str) -> list[str]:
    tokens = _WORD_RE.findall(text.lower())
    ngrams = list(tokens)
    for i in range(len(tokens) - 1):
        ngrams.append(f"{tokens[i]} {tokens[i + 1]}")
    return ngrams


def _char_wb_ngrams(text: str) -> list[str]:
    # Matches scikit-learn CountVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    normalized = " ".join(text.lower().split())
    ngrams: list[str] = []
    for word in normalized.split():
        padded = f" {word} "
        padded_len = len(padded)
        for n in (3, 4, 5):
            if padded_len >= n:
                for i in range(padded_len - n + 1):
                    ngrams.append(padded[i : i + n])
    return ngrams


def _tfidf_sparse_vec(
    ngrams: list[str],
    vocab: dict[str, int],
    idf: list[float],
) -> dict[int, float]:
    counts: Counter[int] = Counter()
    for gram in ngrams:
        idx = vocab.get(gram)
        if idx is not None:
            counts[idx] += 1
    if not counts:
        return {}
    weighted = {
        idx: (1.0 + math.log(cnt)) * idf[idx]
        for idx, cnt in counts.items()
    }
    norm = math.sqrt(sum(v * v for v in weighted.values()))
    if norm > 0.0:
        return {idx: val / norm for idx, val in weighted.items()}
    return weighted


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps)
    return [v / total for v in exps]


def export_lightweight_models(
    intent_pipeline: object,
    cannibal_pipeline: object,
    output_path: Path = LIGHTWEIGHT_MODEL_PATH,
) -> Path:
    """Serialize fitted scikit-learn pipelines to compact pure-JSON weights."""
    fu = intent_pipeline.named_steps["features"]
    tr_map = dict(fu.transformer_list)
    weights = fu.transformer_weights or {}

    word_vec = tr_map["word_tfidf"]
    char_vec = tr_map["char_tfidf"]
    struct_scale = tr_map["structure"].named_steps["scale"]
    intent_clf = intent_pipeline.named_steps["clf"]

    n_word = len(word_vec.vocabulary_)
    n_char = len(char_vec.vocabulary_)

    c_scaler = cannibal_pipeline.named_steps["scaler"]
    c_clf = cannibal_pipeline.named_steps["clf"]

    payload = {
        "intent": {
            "classes": [str(c) for c in intent_clf.classes_],
            "n_word": n_word,
            "n_char": n_char,
            "weights": {
                "word": float(weights.get("word_tfidf", 1.0)),
                "char": float(weights.get("char_tfidf", 1.0)),
                "structure": float(weights.get("structure", 1.0)),
            },
            "word_vocab": {k: int(v) for k, v in word_vec.vocabulary_.items()},
            "word_idf": [float(x) for x in word_vec.idf_],
            "char_vocab": {k: int(v) for k, v in char_vec.vocabulary_.items()},
            "char_idf": [float(x) for x in char_vec.idf_],
            "structure_scale": [float(x) for x in struct_scale.scale_],
            "coef": [[float(x) for x in row] for row in intent_clf.coef_],
            "intercept": [float(x) for x in intent_clf.intercept_],
        },
        "cannibalization": {
            "scaler_mean": [float(x) for x in c_scaler.mean_],
            "scaler_scale": [float(x) for x in c_scaler.scale_],
            "coef": [float(x) for x in c_clf.coef_[0]],
            "intercept": float(c_clf.intercept_[0]),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return output_path


class LightweightSEOModels:
    """Pure-Python inference wrapper matching the scikit-learn production artifacts."""

    def __init__(self, weights_path: Path = LIGHTWEIGHT_MODEL_PATH) -> None:
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        self.intent_cfg = data["intent"]
        self.cannibal_cfg = data["cannibalization"]
        self.classes = list(self.intent_cfg["classes"])

    def predict_intent_proba(self, queries: list[str]) -> list[list[float]]:
        cfg = self.intent_cfg
        n_word = int(cfg["n_word"])
        n_char = int(cfg["n_char"])
        w_word = float(cfg["weights"]["word"])
        w_char = float(cfg["weights"]["char"])
        w_struct = float(cfg["weights"]["structure"])

        word_vocab = cfg["word_vocab"]
        word_idf = cfg["word_idf"]
        char_vocab = cfg["char_vocab"]
        char_idf = cfg["char_idf"]
        struct_scale = cfg["structure_scale"]
        coef = cfg["coef"]
        intercept = cfg["intercept"]

        results: list[list[float]] = []
        for q in queries:
            w_vec = _tfidf_sparse_vec(_word_ngrams(q), word_vocab, word_idf)
            c_vec = _tfidf_sparse_vec(_char_wb_ngrams(q), char_vocab, char_idf)
            s_raw = _extract_structure_features(q)
            s_vec = [
                (val / sc if sc != 0.0 else 0.0) * w_struct
                for val, sc in zip(s_raw, struct_scale)
            ]

            logits: list[float] = []
            struct_offset = n_word + n_char
            for cls_idx in range(len(self.classes)):
                cls_coef = coef[cls_idx]
                dot = intercept[cls_idx]
                for idx, val in w_vec.items():
                    dot += (val * w_word) * cls_coef[idx]
                for idx, val in c_vec.items():
                    dot += (val * w_char) * cls_coef[n_word + idx]
                for j, val in enumerate(s_vec):
                    dot += val * cls_coef[struct_offset + j]
                logits.append(dot)

            results.append(_softmax(logits))
        return results

    def predict_intent(self, queries: list[str]) -> list[dict[str, object]]:
        probs = self.predict_intent_proba(queries)
        out: list[dict[str, object]] = []
        for q, p in zip(queries, probs):
            best_idx = max(range(len(p)), key=lambda i: p[i])
            out.append(
                {
                    "query": q,
                    "predicted_intent": self.classes[best_idx],
                    "confidence": round(p[best_idx], 4),
                    "probabilities": {c: round(p[i], 4) for i, c in enumerate(self.classes)},
                }
            )
        return out

    def predict_cannibalization_prob(self, feature_vector: list[float]) -> float:
        cfg = self.cannibal_cfg
        z = float(cfg["intercept"])
        for x, mean, scale, w in zip(
            feature_vector, cfg["scaler_mean"], cfg["scaler_scale"], cfg["coef"]
        ):
            scaled = (x - mean) / scale if scale != 0.0 else 0.0
            z += scaled * w
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        ez = math.exp(z)
        return ez / (1.0 + ez)


# --- Pure-Python Keyword Clustering & GSC Cannibalization Helpers ---


def _infer_page_type(url: str) -> str:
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


def _slug_text(url: str) -> str:
    raw = urlparse(str(url)).path.strip("/").replace("/", " ").replace("-", " ").replace("_", " ")
    return " ".join(raw.lower().split())


def _two_doc_tfidf_cosine(text_a: str, text_b: str) -> float:
    """Exact 2-document sklearn TfidfVectorizer(ngram_range=(1,2)) cosine similarity."""
    if not text_a.strip() or not text_b.strip():
        return 0.0
    grams_a = _word_ngrams(text_a)
    grams_b = _word_ngrams(text_b)
    if not grams_a or not grams_b:
        return 0.0
    vocab_terms = set(grams_a) | set(grams_b)
    ca = Counter(grams_a)
    cb = Counter(grams_b)
    # sklearn smooth_idf=True: idf(t) = log((1 + N) / (1 + df(t))) + 1 with N=2
    vec_a: dict[str, float] = {}
    vec_b: dict[str, float] = {}
    for term in vocab_terms:
        df = (1 if term in ca else 0) + (1 if term in cb else 0)
        idf = math.log(3.0 / (1.0 + df)) + 1.0
        if term in ca:
            vec_a[term] = ca[term] * idf
        if term in cb:
            vec_b[term] = cb[term] * idf
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    dot = sum(vec_a[t] * vec_b[t] for t in (set(vec_a) & set(vec_b)))
    return dot / (norm_a * norm_b)


def cluster_queries_pure_python(queries: list[str], threshold: float = 0.28) -> list[int]:
    """Greedy cosine-similarity clustering over word 1-2 grams (no sklearn needed)."""
    docs = [Counter(_word_ngrams(q)) for q in queries]
    norms = [math.sqrt(sum(v * v for v in d.values())) for d in docs]

    def sim(i: int, j: int) -> float:
        if norms[i] == 0.0 or norms[j] == 0.0:
            return 0.0
        shared = set(docs[i]) & set(docs[j])
        return sum(docs[i][t] * docs[j][t] for t in shared) / (norms[i] * norms[j])

    labels = [-1] * len(queries)
    cluster_id = 0
    for i in range(len(queries)):
        if labels[i] != -1:
            continue
        labels[i] = cluster_id
        for j in range(i + 1, len(queries)):
            if labels[j] == -1 and sim(i, j) >= threshold:
                labels[j] = cluster_id
        cluster_id += 1
    return labels


def _parse_float(val: object, default: float = 0.0) -> float:
    s = str(val or "").strip()
    if not s:
        return default
    is_pct = s.endswith("%")
    try:
        num = float(s.rstrip("%"))
    except ValueError:
        return default
    return (num / 100.0) if is_pct else num


def parse_gsc_csv_rows(csv_text: str) -> list[dict[str, object]]:
    """Parse GSC CSV text into normalized query-page dicts without pandas."""
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        raise ValueError("Empty CSV file.")

    aliases = {
        "query": ("query", "queries", "top queries", "keyword", "search query"),
        "page": ("page", "pages", "url", "landing page", "top pages"),
        "clicks": ("clicks", "click"),
        "impressions": ("impressions", "impression", "impr"),
        "ctr": ("ctr", "click-through rate"),
        "position": ("position", "avg position", "average position", "rank", "pos"),
        "page_title": ("page_title", "title", "meta title", "h1"),
        "page_type": ("page_type", "type", "content_type"),
        "site_id": ("site_id", "site", "domain", "property"),
    }
    lower_fields = {f.strip().lower(): f for f in reader.fieldnames if f}
    col_map: dict[str, str] = {}
    for canon, opts in aliases.items():
        for opt in opts:
            if opt in lower_fields:
                col_map[canon] = lower_fields[opt]
                break

    missing = [k for k in ("query", "page", "clicks", "impressions", "position") if k not in col_map]
    if missing:
        raise ValueError(f"GSC CSV missing required columns: {missing}")

    rows: list[dict[str, object]] = []
    for raw in reader:
        query = str(raw.get(col_map["query"], "")).strip()
        page = str(raw.get(col_map["page"], "")).strip()
        if not query or not page:
            continue
        clicks = max(0.0, _parse_float(raw.get(col_map["clicks"])))
        impr = max(0.0, _parse_float(raw.get(col_map["impressions"])))
        pos = max(1.0, _parse_float(raw.get(col_map["position"]), default=50.0))
        if "ctr" in col_map:
            ctr = _parse_float(raw.get(col_map["ctr"]))
            if ctr > 1.0:
                ctr /= 100.0
            ctr = min(max(ctr, 0.0), 1.0)
        else:
            ctr = min(max((clicks / impr) if impr > 0 else 0.0, 0.0), 1.0)

        site_id = (
            str(raw.get(col_map["site_id"], "")).strip()
            if "site_id" in col_map
            else ""
        ) or (urlparse(page).netloc.lower() or "uploaded_site")
        page_type = (
            str(raw.get(col_map["page_type"], "")).strip()
            if "page_type" in col_map
            else ""
        ) or _infer_page_type(page)
        page_title = (
            str(raw.get(col_map["page_title"], "")).strip()
            if "page_title" in col_map
            else ""
        ) or _slug_text(page)

        rows.append(
            {
                "site_id": site_id,
                "query": query,
                "page": page,
                "page_title": page_title,
                "page_type": page_type,
                "clicks": clicks,
                "impressions": impr,
                "ctr": ctr,
                "position": pos,
            }
        )
    return rows


def audit_gsc_rows(
    rows: list[dict[str, object]],
    models: LightweightSEOModels,
    min_impressions: int = 0,
) -> list[dict[str, object]]:
    """Aggregate GSC rows, extract exact 20 features, and score cannibalization risk."""
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    unique_queries: list[str] = []
    seen_q: set[str] = set()
    for r in rows:
        q = str(r["query"])
        if q not in seen_q:
            seen_q.add(q)
            unique_queries.append(q)
        grouped.setdefault((str(r["site_id"]), q), []).append(r)

    intent_map = {
        res["query"]: str(res["predicted_intent"])
        for res in models.predict_intent(unique_queries)
    }

    audit_results: list[dict[str, object]] = []
    for (site_id, query), grp in grouped.items():
        grp_sorted = sorted(
            grp,
            key=lambda x: (float(x["impressions"]), float(x["clicks"])),
            reverse=True,
        )
        total_impr = sum(float(x["impressions"]) for x in grp_sorted)
        if total_impr < min_impressions:
            continue
        total_clicks = sum(float(x["clicks"]) for x in grp_sorted)
        n_urls = len({str(x["page"]) for x in grp_sorted})
        cluster_ctr = (total_clicks / total_impr) if total_impr > 0 else 0.0

        shares = (
            [float(x["impressions"]) / total_impr for x in grp_sorted]
            if total_impr > 0
            else [1.0 / len(grp_sorted)] * len(grp_sorted)
        )
        top_share = shares[0]
        second_share = shares[1] if len(shares) > 1 else 0.0
        hhi = sum(s * s for s in shares)
        if n_urls > 1:
            entropy = -sum(s * math.log(max(s, 1e-12)) for s in shares)
            norm_entropy = entropy / math.log(n_urls)
        else:
            norm_entropy = 0.0

        positions = [float(x["position"]) for x in grp_sorted]
        top_pos = positions[0]
        second_pos = positions[1] if len(positions) > 1 else 50.0
        pos_gap = abs(second_pos - top_pos) if len(positions) > 1 else 50.0
        weighted_pos = sum(s * p for s, p in zip(shares, positions))
        expected_ctr = 0.28 / (max(weighted_pos, 1.0) ** 0.72)
        ctr_ratio = min(max(cluster_ctr / max(expected_ctr, 1e-4), 0.0), 3.0)

        q_tokens = set(_ALNUM_RE.findall(query.lower()))
        page_texts = [f"{_slug_text(str(x['page']))} {x['page_title']}" for x in grp_sorted]
        jaccards = []
        for pt in page_texts:
            p_tokens = set(_ALNUM_RE.findall(pt.lower()))
            jaccards.append((len(q_tokens & p_tokens) / len(q_tokens | p_tokens)) if (q_tokens and p_tokens) else 0.0)
        avg_q_slug_jaccard = sum(jaccards) / len(jaccards) if jaccards else 0.0
        top_two_sim = _two_doc_tfidf_cosine(page_texts[0], page_texts[1]) if len(page_texts) > 1 else 0.0

        base_slugs: list[str] = []
        has_region_prefix = False
        for x in grp_sorted:
            parts = [p for p in urlparse(str(x["page"])).path.lower().strip("/").split("/") if p]
            if parts and parts[0] in _REGION_PREFIXES:
                has_region_prefix = True
                base_slugs.append("/".join(parts[1:]))
            else:
                base_slugs.append("/".join(parts))
        non_empty_bases = [s for s in base_slugs if s]
        regional_collision = (
            1.0 if (n_urls > 1 and has_region_prefix and len(set(non_empty_bases)) == 1) else 0.0
        )

        pred_intent = intent_map[query]
        allowed_types = INTENT_TO_PAGE_TYPES.get(pred_intent, {"blog", "product", "docs"})
        page_types = [str(x["page_type"]) for x in grp_sorted]
        top_mismatch = 1.0 if page_types[0] not in allowed_types else 0.0
        mismatch_frac = sum(1.0 if pt not in allowed_types else 0.0 for pt in page_types) / len(page_types)
        has_money = any(pt in {"product", "pricing", "signup", "comparison"} for pt in page_types)
        has_editorial = any(pt in {"blog", "glossary"} for pt in page_types)
        money_vs_editorial = 1.0 if (n_urls > 1 and has_money and has_editorial) else 0.0
        same_type_collision = 1.0 if (n_urls > 1 and len(page_types) > len(set(page_types))) else 0.0

        features = [
            float(n_urls),
            math.log1p(total_impr),
            math.log1p(total_clicks),
            cluster_ctr,
            ctr_ratio,
            top_share,
            second_share,
            hhi,
            norm_entropy,
            top_pos,
            second_pos,
            pos_gap,
            weighted_pos,
            avg_q_slug_jaccard,
            top_two_sim,
            regional_collision,
            top_mismatch,
            mismatch_frac,
            money_vs_editorial,
            same_type_collision,
        ]
        risk_prob = models.predict_cannibalization_prob(features)
        priority_score = risk_prob * math.log1p(total_impr)

        if n_urls <= 1:
            action = "No Action (Single Ranking URL)"
        elif risk_prob < 0.45:
            action = (
                "No Action (Healthy Primary Owner / Sitelinks)"
                if top_share >= 0.80
                else "Monitor (Distinct Sub-Intents or Wide Rank Gap)"
            )
        elif regional_collision >= 0.5:
            action = "Add Hreflang / Canonical or Consolidate Regional Pages"
        elif top_mismatch >= 0.5:
            action = "De-optimize Wrong-Intent Page & Internal Link to Target Money Page"
        elif money_vs_editorial >= 0.5:
            action = "Differentiate Funnel Intent (Editorial -> Product Internal Links)"
        elif top_two_sim >= 0.35:
            action = "Consolidate Overlapping Content & 301 Redirect Weaker URL"
        else:
            action = "Re-target Anchor Text & Canonicalize Primary URL"

        audit_results.append(
            {
                "site_id": site_id,
                "query": query,
                "predicted_intent": pred_intent,
                "n_urls": n_urls,
                "total_impressions": int(round(total_impr)),
                "total_clicks": int(round(total_clicks)),
                "top_url_impression_share": round(top_share, 3),
                "hhi": round(hhi, 3),
                "top_url_intent_mismatch": int(top_mismatch),
                "cannibalization_risk": round(risk_prob, 3),
                "priority_score": round(priority_score, 2),
                "recommended_action": action,
                "top_url": str(grp_sorted[0]["page"]),
                "runner_up_url": str(grp_sorted[1]["page"]) if len(grp_sorted) > 1 else "",
            }
        )

    audit_results.sort(key=lambda r: float(r["priority_score"]), reverse=True)
    return audit_results
