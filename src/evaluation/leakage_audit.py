"""Honest evaluation & leakage audit utilities (Random vs GroupKFold checks)."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, StratifiedKFold

from src.config import RANDOM_SEED
from src.evaluation.metrics import compute_cannibalization_metrics, compute_intent_metrics


def assert_zero_group_overlap(
    groups: pd.Series,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    label: str = "group",
) -> None:
    """Verify strict group isolation between train and validation folds."""
    train_groups = set(groups.iloc[train_idx].tolist())
    val_groups = set(groups.iloc[val_idx].tolist())
    overlap = train_groups & val_groups
    if overlap:
        raise AssertionError(
            f"Leakage detected: {len(overlap)} overlapping {label}(s) across train/val: {sorted(overlap)[:5]}"
        )


def cross_validate_intent_model(
    estimator_factory: Callable[[], object],
    df: pd.DataFrame,
    target_col: str = "seo_intent",
    group_col: str = "entity_group",
    n_splits: int = 5,
    use_group_split: bool = True,
    eval_original_only: bool = True,
) -> dict[str, float]:
    """Cross-validate an intent model with either GroupKFold or StratifiedKFold.

    When `eval_original_only=True` and `is_paraphrase` exists, paraphrases may stay in
    training folds (within their group!) while validation metrics are measured strictly
    on non-paraphrased original queries to avoid paraphrase-inflation.
    """
    X_all = df["query"].astype(str).reset_index(drop=True)
    y_all = df[target_col].astype(str).reset_index(drop=True)
    groups = df[group_col].astype(str).reset_index(drop=True)

    if use_group_split:
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(X_all, y_all, groups=groups))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
        splits = list(splitter.split(X_all, y_all))

    oof_true: list[str] = []
    oof_pred: list[str] = []
    oof_proba: list[np.ndarray] = []
    classes_ref: np.ndarray | None = None

    for train_idx, val_idx in splits:
        if use_group_split:
            assert_zero_group_overlap(groups, train_idx, val_idx, label=group_col)

        if eval_original_only and "is_paraphrase" in df.columns:
            orig_mask = df["is_paraphrase"].iloc[val_idx].astype(str).str.lower() == "false"
            eval_idx = val_idx[orig_mask.to_numpy()]
            if len(eval_idx) == 0:
                eval_idx = val_idx
        else:
            eval_idx = val_idx

        model = estimator_factory()
        model.fit(X_all.iloc[train_idx].tolist(), y_all.iloc[train_idx].tolist())

        val_queries = X_all.iloc[eval_idx].tolist()
        preds = np.asarray(model.predict(val_queries)).astype(str)
        proba = np.asarray(model.predict_proba(val_queries), dtype=float)
        if classes_ref is None:
            classes_ref = np.asarray(model.classes_).astype(str)

        oof_true.extend(y_all.iloc[eval_idx].tolist())
        oof_pred.extend(preds.tolist())
        oof_proba.append(proba)

    return compute_intent_metrics(
        np.asarray(oof_true),
        np.asarray(oof_pred),
        np.vstack(oof_proba) if oof_proba else None,
        classes_ref,
    )


def cross_validate_cannibalization_model(
    estimator_factory: Callable[[], object],
    cluster_df: pd.DataFrame,
    feature_cols: list[str],
    group_col: str = "site_id",
    n_splits: int = 4,
    use_group_split: bool = True,
) -> dict[str, float]:
    """Evaluate a cannibalization model using site-grouped GroupKFold vs random StratifiedKFold."""
    X_all = cluster_df[feature_cols].astype(float).reset_index(drop=True)
    y_all = cluster_df["is_cannibalized"].astype(int).reset_index(drop=True)
    groups = cluster_df[group_col].astype(str).reset_index(drop=True)

    if use_group_split:
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(X_all, y_all, groups=groups))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
        splits = list(splitter.split(X_all, y_all))

    oof_true: list[int] = []
    oof_pred: list[int] = []
    oof_score: list[float] = []

    for train_idx, val_idx in splits:
        if use_group_split:
            assert_zero_group_overlap(groups, train_idx, val_idx, label=group_col)

        model = estimator_factory()
        model.fit(X_all.iloc[train_idx], y_all.iloc[train_idx])
        preds = np.asarray(model.predict(X_all.iloc[val_idx]), dtype=int)
        proba = np.asarray(model.predict_proba(X_all.iloc[val_idx]), dtype=float)[:, 1]

        oof_true.extend(y_all.iloc[val_idx].tolist())
        oof_pred.extend(preds.tolist())
        oof_score.extend(proba.tolist())

    return compute_cannibalization_metrics(
        np.asarray(oof_true),
        np.asarray(oof_pred),
        np.asarray(oof_score),
        k=20,
    )
