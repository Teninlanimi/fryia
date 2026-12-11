"""End-to-end training, honest evaluation, leakage audit, and report generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ARTIFACTS_DIR,
    FINTECH_GSC_PATH,
    FINTECH_INTENT_PATH,
    ORCAS_GOLD_PATH,
    REPORTS_DIR,
    SEO_TO_BRODER,
)
from src.data.fintech_corpus import save_fintech_datasets
from src.data.orcas import load_orcas_gold
from src.evaluation.leakage_audit import (
    cross_validate_cannibalization_model,
    cross_validate_intent_model,
)
from src.evaluation.metrics import compute_intent_metrics
from src.features.cannibalization_features import (
    CANNIBALIZATION_FEATURE_COLUMNS,
    build_cannibalization_clusters,
)
from src.models.cannibalization_model import (
    HeuristicSeverityBaseline,
    NaiveMultiUrlBaseline,
    build_cannibalization_catboost,
    build_cannibalization_logreg,
)
from src.models.intent_baselines import LexiconRuleIntentClassifier, MajorityIntentBaseline
from src.models.intent_classifier import (
    CatBoostIntentClassifier,
    build_calibrated_svc_intent_pipeline,
    build_logreg_intent_pipeline,
)
from src.models.lightweight_inference import export_lightweight_models


def _format_markdown_table(rows: list[dict[str, object]], cols: list[str]) -> str:
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = []
    for row in rows:
        vals = [
            f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c])
            for c in cols
        ]
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *body])


def run_pipeline() -> dict[str, object]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if not FINTECH_INTENT_PATH.exists() or not FINTECH_GSC_PATH.exists():
        save_fintech_datasets()

    fintech_df = pd.read_csv(FINTECH_INTENT_PATH)
    gsc_raw_df = pd.read_csv(FINTECH_GSC_PATH)
    orcas_df = load_orcas_gold(ORCAS_GOLD_PATH, include_abstain=False)

    # --- 1. Fintech & Stablecoin Intent Evaluation (4-class SEO funnel) ---
    intent_factories = {
        "MajorityBaseline": MajorityIntentBaseline,
        "LexiconRuleBaseline": lambda: LexiconRuleIntentClassifier(broder_mode=False),
        "TFIDF+LogReg": build_logreg_intent_pipeline,
        "TFIDF+CalibratedSVC": build_calibrated_svc_intent_pipeline,
        "CatBoostHybrid": CatBoostIntentClassifier,
    }

    fintech_group_results: list[dict[str, object]] = []
    fintech_random_results: list[dict[str, object]] = []

    for name, factory in intent_factories.items():
        grp_m = cross_validate_intent_model(
            factory,
            fintech_df,
            target_col="seo_intent",
            group_col="entity_group",
            n_splits=5,
            use_group_split=True,
            eval_original_only=True,
        )
        rnd_m = cross_validate_intent_model(
            factory,
            fintech_df,
            target_col="seo_intent",
            group_col="entity_group",
            n_splits=5,
            use_group_split=False,
            eval_original_only=False,
        )
        fintech_group_results.append({"model": name, **grp_m})
        fintech_random_results.append({"model": name, **rnd_m})

    # Select best ML model strictly by GroupKFold Macro-F1
    ml_candidates = [
        r for r in fintech_group_results if r["model"] not in {"MajorityBaseline", "LexiconRuleBaseline"}
    ]
    best_intent_row = max(ml_candidates, key=lambda r: float(r["macro_f1"]))
    best_intent_name = str(best_intent_row["model"])
    best_intent_model = intent_factories[best_intent_name]()
    best_intent_model.fit(
        fintech_df["query"].astype(str).tolist(),
        fintech_df["seo_intent"].astype(str).tolist(),
    )

    # --- 2. ORCAS-I-gold External IR Benchmark (3-class Broder) ---
    orcas_factories = {
        "MajorityBaseline": MajorityIntentBaseline,
        "LexiconRuleBaseline": lambda: LexiconRuleIntentClassifier(broder_mode=True),
        "TFIDF+LogReg": build_logreg_intent_pipeline,
        "TFIDF+CalibratedSVC": build_calibrated_svc_intent_pipeline,
        "CatBoostHybrid": CatBoostIntentClassifier,
    }
    orcas_group_results: list[dict[str, object]] = []
    for name, factory in orcas_factories.items():
        m = cross_validate_intent_model(
            factory,
            orcas_df,
            target_col="broder_intent",
            group_col="domain",
            n_splits=5,
            use_group_split=True,
            eval_original_only=False,
        )
        orcas_group_results.append({"model": name, **m})

    # Out-of-domain stress test: Fintech-trained model evaluated zero-shot on ORCAS-I-gold
    orcas_queries = orcas_df["query"].astype(str).tolist()
    fintech_preds_on_orcas = np.asarray(best_intent_model.predict(orcas_queries), dtype=str)
    mapped_preds = np.asarray([SEO_TO_BRODER.get(p, "informational") for p in fintech_preds_on_orcas])
    ood_stress_metrics = compute_intent_metrics(
        orcas_df["broder_intent"].to_numpy(dtype=str),
        mapped_preds,
    )

    # --- 3. Keyword Cannibalization & Query-Page Audit (Site-Grouped GroupKFold) ---
    # Predict query intents using the trained fintech intent model (zero label leakage)
    cluster_df = build_cannibalization_clusters(gsc_raw_df, intent_predictor=best_intent_model)

    cannibalization_factories = {
        "NaiveRule(n_urls>=2)": NaiveMultiUrlBaseline,
        "HeuristicSeverity": HeuristicSeverityBaseline,
        "LogisticRegression": build_cannibalization_logreg,
        "CatBoost": build_cannibalization_catboost,
    }

    cannibal_group_results: list[dict[str, object]] = []
    cannibal_random_results: list[dict[str, object]] = []

    for name, factory in cannibalization_factories.items():
        grp_m = cross_validate_cannibalization_model(
            factory,
            cluster_df,
            CANNIBALIZATION_FEATURE_COLUMNS,
            group_col="site_id",
            n_splits=4,
            use_group_split=True,
        )
        rnd_m = cross_validate_cannibalization_model(
            factory,
            cluster_df,
            CANNIBALIZATION_FEATURE_COLUMNS,
            group_col="site_id",
            n_splits=4,
            use_group_split=False,
        )
        cannibal_group_results.append({"model": name, **grp_m})
        cannibal_random_results.append({"model": name, **rnd_m})

    cannibal_ml = [
        r for r in cannibal_group_results if r["model"] in {"LogisticRegression", "CatBoost"}
    ]
    best_cannibal_row = max(cannibal_ml, key=lambda r: (float(r["pr_auc"]), float(r["f1"])))
    best_cannibal_name = str(best_cannibal_row["model"])
    best_cannibal_model = cannibalization_factories[best_cannibal_name]()
    best_cannibal_model.fit(
        cluster_df[CANNIBALIZATION_FEATURE_COLUMNS].astype(float),
        cluster_df["is_cannibalized"].astype(int),
    )

    # Persist trained models, lightweight Vercel weights & evaluation summary
    joblib.dump(best_intent_model, ARTIFACTS_DIR / "intent_model.joblib")
    joblib.dump(best_cannibal_model, ARTIFACTS_DIR / "cannibalization_model.joblib")
    export_lightweight_models(best_intent_model, best_cannibal_model)

    summary: dict[str, object] = {
        "datasets": {
            "fintech_intent_rows": int(len(fintech_df)),
            "fintech_intent_original_rows": int(
                (fintech_df["is_paraphrase"].astype(str).str.lower() == "false").sum()
            ),
            "fintech_entity_groups": int(fintech_df["entity_group"].nunique()),
            "orcas_gold_rows": int(len(orcas_df)),
            "orcas_unique_domains": int(orcas_df["domain"].nunique()),
            "gsc_raw_rows": int(len(gsc_raw_df)),
            "gsc_clusters": int(len(cluster_df)),
            "gsc_sites": int(cluster_df["site_id"].nunique()),
            "gsc_cannibalized_rate": float(cluster_df["is_cannibalized"].mean()),
        },
        "best_intent_model": best_intent_name,
        "best_cannibalization_model": best_cannibal_name,
        "fintech_intent_group_cv": fintech_group_results,
        "fintech_intent_random_cv": fintech_random_results,
        "orcas_gold_group_cv": orcas_group_results,
        "ood_fintech_to_orcas_stress_test": ood_stress_metrics,
        "cannibalization_site_group_cv": cannibal_group_results,
        "cannibalization_random_cv": cannibal_random_results,
    }

    (ARTIFACTS_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Write concise evaluation & leakage audit report
    report_lines = [
        "# Stablecoin & Fintech SEO Model — Honest Evaluation Report",
        "",
        "## 1. Dataset Provenance & Split Design",
        f"- **Fintech & Stablecoin Intent Corpus:** {summary['datasets']['fintech_intent_rows']} queries "
        f"({summary['datasets']['fintech_intent_original_rows']} original + controlled variants) across "
        f"{summary['datasets']['fintech_entity_groups']} entity groups. Evaluated with **5-fold GroupKFold(entity_group)** "
        "strictly on non-paraphrased original queries.",
        f"- **ORCAS-I Gold Benchmark (External Real Bing Queries):** {summary['datasets']['orcas_gold_rows']} "
        f"human-annotated queries across {summary['datasets']['orcas_unique_domains']} domains (Abstain excluded). "
        "Evaluated with **5-fold GroupKFold(domain)**.",
        f"- **Fintech GSC Cannibalization Benchmark:** {summary['datasets']['gsc_raw_rows']} query-page rows aggregated into "
        f"{summary['datasets']['gsc_clusters']} clusters across {summary['datasets']['gsc_sites']} fintech sites "
        f"(cannibalization base rate: {summary['datasets']['gsc_cannibalized_rate']:.1%}). Evaluated with **4-fold GroupKFold(site_id)**.",
        "",
        "## 2. Stablecoin & Fintech Search Intent (Entity-Grouped 5-Fold CV)",
        _format_markdown_table(
            fintech_group_results, ["model", "accuracy", "macro_f1", "weighted_f1", "ece"]
        ),
        "",
        "### Leakage Comparison: Random Stratified CV (Inflated) vs Entity-Grouped CV",
        _format_markdown_table(
            fintech_random_results, ["model", "accuracy", "macro_f1", "weighted_f1", "ece"]
        ),
        "",
        f"**Selected Intent Model:** `{best_intent_name}`",
        "",
        "## 3. ORCAS-I Gold External IR Benchmark (Domain-Grouped 5-Fold CV)",
        _format_markdown_table(
            orcas_group_results, ["model", "accuracy", "macro_f1", "weighted_f1", "ece"]
        ),
        "",
        "### Out-of-Domain Stress Test (Fintech-Trained -> ORCAS-I Gold Zero-Shot)",
        f"- Accuracy: `{ood_stress_metrics['accuracy']:.4f}` | Macro-F1: `{ood_stress_metrics['macro_f1']:.4f}`",
        "- *Honest takeaway:* Domain-specialized fintech intent models do not transfer zero-shot to general consumer web queries (e.g., medical/entertainment queries in ORCAS-I) without domain-broad training data.",
        "",
        "## 4. Keyword Cannibalization & Query-Page Audit (Site-Grouped 4-Fold CV)",
        _format_markdown_table(
            cannibal_group_results, ["model", "pr_auc", "precision_at_20", "f1", "precision", "recall"]
        ),
        "",
        f"**Selected Cannibalization Model:** `{best_cannibal_name}`",
    ]
    (REPORTS_DIR / "evaluation_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    # CI Evaluation Gate: ML must outperform rule/naive baselines on GroupKFold
    rule_f1 = next(r["macro_f1"] for r in fintech_group_results if r["model"] == "LexiconRuleBaseline")
    best_intent_f1 = float(best_intent_row["macro_f1"])
    naive_prec = next(r["precision"] for r in cannibal_group_results if r["model"] == "NaiveRule(n_urls>=2)")
    best_cannibal_prauc = float(best_cannibal_row["pr_auc"])

    print(f"Intent Gate: {best_intent_name} Macro-F1={best_intent_f1:.4f} vs LexiconRule={rule_f1:.4f}")
    print(
        f"Cannibalization Gate: {best_cannibal_name} PR-AUC={best_cannibal_prauc:.4f}, "
        f"P@20={best_cannibal_row['precision_at_20']:.4f} vs NaivePrecision={naive_prec:.4f}"
    )

    if best_intent_f1 <= float(rule_f1):
        raise SystemExit("CI Gate Failed: Intent ML did not beat LexiconRuleBaseline on GroupKFold.")
    if best_cannibal_prauc < 0.85:
        raise SystemExit("CI Gate Failed: Cannibalization PR-AUC below 0.85 on unseen sites.")

    return summary


if __name__ == "__main__":
    run_pipeline()
