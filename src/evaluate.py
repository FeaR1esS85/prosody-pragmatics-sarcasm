"""
evaluate.py
===========
Evaluation metrics, acoustic hypothesis testing (Mann-Whitney U + BH-FDR + Cohen's d),
McNemar paired significance tests, and prosody-rescued error analysis.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute core binary classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5,
    }


def summarize_cv_metrics(fold_metrics: List[Dict[str, float]]) -> pd.DataFrame:
    """Aggregate cross-validation metrics as Mean ± SD."""
    df = pd.DataFrame(fold_metrics)
    return pd.DataFrame(
        {
            "mean": df.mean(),
            "std": df.std(ddof=1),
            "formatted": [f"{m:.4f} ± {s:.4f}" for m, s in zip(df.mean(), df.std(ddof=1))],
        }
    )


def run_acoustic_hypothesis_tests(
    prosody_df: pd.DataFrame,
    labels: np.ndarray,
    feature_cols: List[str] | None = None,
) -> pd.DataFrame:
    """Test H1 via two-sided Mann-Whitney U, Benjamini-Hochberg FDR, and Cohen's d."""
    cols = feature_cols if feature_cols is not None else list(prosody_df.columns)
    y = np.asarray(labels)
    rows = []

    for col in cols:
        x_sarc = prosody_df.loc[y == 1, col].dropna().values
        x_lit = prosody_df.loc[y == 0, col].dropna().values
        if len(x_sarc) < 3 or len(x_lit) < 3:
            continue

        stat, p_val = mannwhitneyu(x_sarc, x_lit, alternative="two-sided")
        pooled_std = np.sqrt(((np.std(x_sarc, ddof=1) ** 2) + (np.std(x_lit, ddof=1) ** 2)) / 2.0)
        cohens_d = (np.mean(x_sarc) - np.mean(x_lit)) / pooled_std if pooled_std > 1e-8 else 0.0

        rows.append(
            {
                "feature": col,
                "sarcastic_mean": float(np.mean(x_sarc)),
                "literal_mean": float(np.mean(x_lit)),
                "cohens_d": float(cohens_d),
                "u_stat": float(stat),
                "p_value": float(p_val),
            }
        )

    res_df = pd.DataFrame(rows)
    if len(res_df) > 0:
        _, p_adj, _, _ = multipletests(res_df["p_value"].values, method="fdr_bh")
        res_df["p_fdr"] = p_adj
        res_df["significant_05"] = res_df["p_fdr"] < 0.05
        res_df = res_df.sort_values("p_value").reset_index(drop=True)
    return res_df


def run_mcnemar_test(
    y_true: np.ndarray,
    prob_model_a: np.ndarray,
    prob_model_b: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Run paired McNemar's test comparing two models' error patterns."""
    a_correct = (prob_model_a >= threshold).astype(int) == y_true
    b_correct = (prob_model_b >= threshold).astype(int) == y_true

    both_correct = int(np.sum(a_correct & b_correct))
    a_only = int(np.sum(a_correct & ~b_correct))
    b_only = int(np.sum(~a_correct & b_correct))
    both_wrong = int(np.sum(~a_correct & ~b_correct))

    result = mcnemar([[both_correct, a_only], [b_only, both_wrong]], exact=(a_only + b_only < 25))
    return {
        "both_correct": both_correct,
        "model_a_only_correct": a_only,
        "model_b_rescued": b_only,
        "both_wrong": both_wrong,
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
    }


def find_prosody_rescued_cases(
    meta_df: pd.DataFrame,
    y_true: np.ndarray,
    prob_text: np.ndarray,
    prob_fusion: np.ndarray,
    top_k: int = 10,
) -> pd.DataFrame:
    """Identify utterances misclassified by Text-Only but correctly predicted by Multimodal Fusion."""
    rescued_mask = ((prob_text >= 0.5).astype(int) != y_true) & ((prob_fusion >= 0.5).astype(int) == y_true)
    df = meta_df.copy()
    df["y_true"] = y_true
    df["prob_text"] = np.round(prob_text, 4)
    df["prob_fusion"] = np.round(prob_fusion, 4)
    df["prob_gain"] = np.where(y_true == 1, prob_fusion - prob_text, prob_text - prob_fusion)
    return df.loc[rescued_mask].sort_values("prob_gain", ascending=False).head(top_k).reset_index(drop=True)
