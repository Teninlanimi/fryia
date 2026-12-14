"""Streamlit research workspace for cNGN SEO, conversion and retention intelligence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACTS_DIR, FINTECH_GSC_PATH
from src.data.gsc_loader import load_gsc_csv
from src.features.cannibalization_features import (
    CANNIBALIZATION_FEATURE_COLUMNS,
    build_cannibalization_clusters,
)
from src.models.cannibalization_model import recommend_seo_action
from src.retention.analytics import build_retention_summary
from src.retention.synthetic_data import generate_synthetic_users

st.set_page_config(
    page_title="Fryia — cNGN SEO & Customer Intelligence",
    page_icon="🪙",
    layout="wide",
)

SAMPLE_QUERIES = [
    "what is cNGN and how does it work",
    "how to buy cNGN in Nigeria",
    "cNGN wallet supported networks",
    "how can my business accept cNGN payments",
    "cNGN merchant payment integration",
    "is cNGN backed by naira",
    "cNGN reserve attestation report",
    "cNGN transaction fees",
    "cNGN API documentation",
    "cNGN vs USDT for naira payments",
]


@st.cache_resource
def load_artifacts():
    intent_model = joblib.load(ARTIFACTS_DIR / "intent_model.joblib")
    cannibal_model = joblib.load(ARTIFACTS_DIR / "cannibalization_model.joblib")
    summary = json.loads((ARTIFACTS_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    return intent_model, cannibal_model, summary


def cluster_queries_by_similarity(queries: list[str], distance_threshold: float = 0.72) -> list[int]:
    """Group semantically/lexically related queries into content clusters."""
    if len(queries) <= 1:
        return [0] * len(queries)
    vec = TfidfVectorizer(ngram_range=(1, 2), analyzer="word", lowercase=True)
    mat = vec.fit_transform(queries)
    dist = cosine_distances(mat)
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=distance_threshold,
    )
    return clustering.fit_predict(dist).tolist()


def main() -> None:
    st.title("Fryia — cNGN SEO & Customer Intelligence")
    st.caption(
        "ML-powered cNGN discovery, content prioritisation, conversion measurement and retention intelligence"
    )

    if not (ARTIFACTS_DIR / "intent_model.joblib").exists():
        st.error("Trained model artifacts not found. Run `python scripts/run_pipeline.py` first.")
        return

    intent_model, cannibal_model, summary = load_artifacts()
    classes = [str(c) for c in intent_model.classes_]

    tab_intent, tab_cannibal, tab_eval, tab_nigeria, tab_retention = st.tabs(
        [
            "1. cNGN SEO Intent & Keyword Clustering",
            "2. Content & GSC Audit (external benchmark)",
            "3. Model Validation",
            "4. cNGN Search Evidence",
            "5. Retention Demo (synthetic)",
        ]
    )

    # --- TAB 1: Intent Classification & Clustering ---
    with tab_intent:
        st.subheader("Bulk Query Intent Classification & Topic Clustering")
        col_left, col_right = st.columns([2, 1])

        with col_left:
            raw_text = st.text_area(
                "Enter cNGN search queries (one per line):",
                value="\n".join(SAMPLE_QUERIES),
                height=220,
            )
        with col_right:
            uploaded_kw = st.file_uploader(
                "Or upload a CSV with a `query` column", type=["csv"], key="kw_upload"
            )
            dist_thresh = st.slider(
                "Clustering distance threshold (lower = tighter clusters)",
                min_value=0.40,
                max_value=0.90,
                value=0.72,
                step=0.02,
            )

        queries: list[str] = []
        if uploaded_kw is not None:
            kw_df = pd.read_csv(uploaded_kw)
            col_name = next((c for c in kw_df.columns if c.strip().lower() in {"query", "keyword"}), None)
            if col_name is None:
                st.warning("Uploaded CSV must contain a `query` or `keyword` column.")
            else:
                queries = kw_df[col_name].dropna().astype(str).str.strip().tolist()
        else:
            queries = [line.strip() for line in raw_text.splitlines() if line.strip()]

        if queries:
            preds = intent_model.predict(queries)
            proba = intent_model.predict_proba(queries)
            clusters = cluster_queries_by_similarity(queries, distance_threshold=dist_thresh)

            out_rows = []
            for idx, q in enumerate(queries):
                row_p = proba[idx]
                top_conf = float(np.max(row_p))
                row_dict = {
                    "query": q,
                    "predicted_intent": str(preds[idx]),
                    "confidence": round(top_conf, 3),
                    "topic_cluster": f"Cluster {clusters[idx] + 1}",
                }
                for c_idx, cls_name in enumerate(classes):
                    row_dict[f"p_{cls_name}"] = round(float(row_p[c_idx]), 3)
                out_rows.append(row_dict)

            result_df = pd.DataFrame(out_rows)
            m1, m2, m3 = st.columns(3)
            m1.metric("Queries Analyzed", len(result_df))
            m2.metric("Distinct Topic Clusters", result_df["topic_cluster"].nunique())
            m3.metric("Avg Confidence", f"{result_df['confidence'].mean():.1%}")

            st.dataframe(result_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Intent & Cluster CSV",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="fintech_intent_clusters.csv",
                mime="text/csv",
            )

    # --- TAB 2: GSC Cannibalization & Query-Page Audit ---
    with tab_cannibal:
        st.subheader("Google Search Console Cannibalization & Intent-Mismatch Audit")
        c1, c2 = st.columns([2, 1])
        with c1:
            gsc_file = st.file_uploader(
                "Upload GSC Query+Page CSV (`query`, `page`, `clicks`, `impressions`, `position`)",
                type=["csv"],
                key="gsc_upload",
            )
        with c2:
            min_impr = st.number_input("Minimum cluster impressions", min_value=0, value=100, step=50)

        if gsc_file is not None:
            gsc_df = load_gsc_csv(gsc_file)
            source_label = "Uploaded GSC Export"
        else:
            gsc_df = pd.read_csv(FINTECH_GSC_PATH)
            sites = sorted(gsc_df["site_id"].unique().tolist())
            selected_site = st.selectbox("Sample Fintech Site", ["All Sites (12)"] + sites)
            if selected_site != "All Sites (12)":
                gsc_df = gsc_df[gsc_df["site_id"] == selected_site].copy()
            source_label = f"Built-in Fintech GSC Benchmark ({selected_site})"

        cluster_df = build_cannibalization_clusters(gsc_df, intent_predictor=intent_model)
        cluster_df = cluster_df[cluster_df["total_impressions"] >= min_impr].reset_index(drop=True)

        if len(cluster_df) == 0:
            st.info("No query clusters meet the minimum impression threshold.")
        else:
            X_feat = cluster_df[CANNIBALIZATION_FEATURE_COLUMNS].astype(float)
            risk_probs = cannibal_model.predict_proba(X_feat)[:, 1]
            cluster_df["cannibalization_risk"] = np.round(risk_probs, 3)
            cluster_df["priority_score"] = np.round(
                risk_probs * np.log1p(cluster_df["total_impressions"]), 2
            )
            cluster_df["recommended_action"] = [
                recommend_seo_action(row, float(prob))
                for (_, row), prob in zip(cluster_df.iterrows(), risk_probs)
            ]

            audit_cols = [
                "site_id",
                "query",
                "predicted_intent",
                "n_urls",
                "total_impressions",
                "top_url_impression_share",
                "hhi",
                "top_url_intent_mismatch",
                "cannibalization_risk",
                "priority_score",
                "recommended_action",
                "top_url",
                "runner_up_url",
            ]
            audit_view = (
                cluster_df[audit_cols]
                .sort_values("priority_score", ascending=False)
                .reset_index(drop=True)
            )

            flagged = int((cluster_df["cannibalization_risk"] >= 0.5).sum())
            intent_mismatches = int((cluster_df["top_url_intent_mismatch"] >= 0.5).sum())
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Data Source", source_label.split("(")[0].strip())
            k2.metric("Query Clusters", len(audit_view))
            k3.metric("Flagged Cannibalized", flagged)
            k4.metric("Top-URL Intent Mismatches", intent_mismatches)

            st.dataframe(audit_view, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Prioritized Cannibalization Audit CSV",
                data=audit_view.to_csv(index=False).encode("utf-8"),
                file_name="seo_cannibalization_audit.csv",
                mime="text/csv",
            )

    # --- TAB 3: Honest Evaluation & Leakage Audit ---
    with tab_eval:
        st.subheader("Honest Evaluation, GroupKFold Splits & Leakage Audit")
        st.markdown(
            f"- **Selected Intent Model:** `{summary['best_intent_model']}`  \n"
            f"- **Selected Cannibalization Model:** `{summary['best_cannibalization_model']}`  \n"
            "- **Leakage Rule:** Intent models are strictly evaluated via **Entity-Grouped 5-Fold CV** "
            "on non-paraphrased original queries (zero brand/coin overlap across folds), and cannibalization "
            "models are evaluated via **Site-Grouped 4-Fold CV** on unseen domains using predicted intents."
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Fintech Intent — Honest Entity-Grouped CV**")
            st.dataframe(
                pd.DataFrame(summary["fintech_intent_group_cv"]),
                use_container_width=True,
                hide_index=True,
            )
        with col_b:
            st.markdown("**Fintech Intent — Inflated Random CV (Leakage Demo)**")
            st.dataframe(
                pd.DataFrame(summary["fintech_intent_random_cv"]),
                use_container_width=True,
                hide_index=True,
            )

        col_c, col_d = st.columns(2)
        with col_c:
            st.markdown("**External Benchmark: ORCAS-I Gold (Domain-Grouped CV)**")
            st.dataframe(
                pd.DataFrame(summary["orcas_gold_group_cv"]),
                use_container_width=True,
                hide_index=True,
            )
            ood = summary["ood_fintech_to_orcas_stress_test"]
            st.caption(
                f"Zero-shot out-of-domain stress test (Fintech -> ORCAS-I Gold): "
                f"Accuracy={ood['accuracy']:.3f}, Macro-F1={ood['macro_f1']:.3f}"
            )
        with col_d:
            st.markdown("**GSC Cannibalization — Unseen-Site 4-Fold CV**")
            st.dataframe(
                pd.DataFrame(summary["cannibalization_site_group_cv"]),
                use_container_width=True,
                hide_index=True,
            )


    # --- TAB 4: NIGERIA MARKET INTELLIGENCE ---
    with tab_nigeria:
        st.subheader("cNGN Search & AI Discovery Evidence")
        st.caption("Source-labelled snapshots and discovery gaps. Issuer/provider statements are not independent verification; missing quotes are not treated as zero-cost.")
        nigeria_dir = PROJECT_ROOT / "data" / "nigeria" / "benchmarks"
        metrics_path = nigeria_dir / "cngn_official_snapshot_2026-12-10.csv"
        fees_path = nigeria_dir / "nigeria_provider_fee_observations.csv"
        breet_fees_path = nigeria_dir / "breet_fee_observations.csv"
        search_path = nigeria_dir / "cngn_search_audit_index_2026-12-07.csv"
        ai_path = nigeria_dir / "cngn_ai_visibility_index_2026-12-07.csv"
        scores_path = nigeria_dir / "nigeria_opportunity_scores_2026-12-07.csv"

        if metrics_path.exists():
            metrics_df = pd.read_csv(metrics_path)
            metric_map = {row["metric"]: row for _, row in metrics_df.iterrows()}
            cols = st.columns(4)
            for col, key, label, fmt in [
                (cols[0], "circulating_supply_approx", "cNGN circulation (issuer)", "₦{:,.0f}"),
                (cols[1], "reserve_total", "Reported reserves", "₦{:,.0f}"),
                (cols[2], "holders", "On-chain holders", "{:,.0f}"),
                (cols[3], "total_traded_volume", "Total traded volume", "₦{:,.0f}"),
            ]:
                if key in metric_map:
                    col.metric(label, fmt.format(float(metric_map[key]["value"])))
            st.caption("Snapshot: 10 Dec 2026. Source: cNGN transparency page. Holder count is not unique people.")
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        else:
            st.info("No cNGN issuer snapshot file found in data/nigeria/benchmarks.")

        if fees_path.exists():
            st.markdown("**Published Quidax fee observations**")
            st.dataframe(pd.read_csv(fees_path), use_container_width=True, hide_index=True)
        if breet_fees_path.exists():
            st.markdown("**Published Breet fee observations**")
            st.dataframe(pd.read_csv(breet_fees_path), use_container_width=True, hide_index=True)

        if search_path.exists():
            search_df = pd.read_csv(search_path)
            st.markdown("**cNGN Google discovery audit — 7 Dec 2026**")
            st.caption("Manual search snapshot; not search volume or current live rankings.")
            st.dataframe(search_df, use_container_width=True, hide_index=True)
        else:
            st.info("Import the supplied workbook with scripts/import_cngn_audit_workbook.py to load its exact query-level search and AI observations.")

        if ai_path.exists():
            st.markdown("**AI assistant visibility audit**")
            st.dataframe(pd.read_csv(ai_path), use_container_width=True, hide_index=True)

        if scores_path.exists():
            st.markdown("**Opportunity prioritisation (heuristic, not a prediction)**")
            st.dataframe(pd.read_csv(scores_path), use_container_width=True, hide_index=True)
        else:
            st.caption("Opportunity scores are generated after workbook import by scripts/score_nigeria_opportunities.py. They do not estimate demand or adoption.")

    # --- TAB 5: SYNTHETIC RETENTION DEMONSTRATION ---
    with tab_retention:
        st.subheader("Customer Retention Intelligence — Synthetic Demonstration")
        st.warning("All user records and metrics in this tab are synthetic. They are not actual cNGN customer data.")
        demo_rows = generate_synthetic_users(n_users=600, seed=42)
        retention = build_retention_summary(demo_rows)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Synthetic users", retention["user_count"])
        k2.metric("Eligible cohort users", retention["eligible_users"])
        k3.metric("30-day cohort retention", f"{retention['retention_rate']:.1%}")
        k4.metric("Medium/high risk bands", retention["at_risk_users"])
        st.markdown("**Monthly cohort retention**")
        st.dataframe(pd.DataFrame(retention["cohorts"]), use_container_width=True, hide_index=True)
        st.markdown("**Illustrative inactivity-risk segments**")
        st.dataframe(pd.DataFrame(retention["risk_segments"]), use_container_width=True, hide_index=True)
        st.info("Risk bands in this dashboard use transparent heuristic signals. Run python scripts/train_retention_demo.py to train and evaluate the separate Logistic Regression demonstration on synthetic labels. Neither result is validated on actual cNGN customers.")


if __name__ == "__main__":
    main()
