"""
tests/test_pipeline.py
======================
Offline, deterministic unit tests for the Prosody-to-Pragmatics speech and
language processing pipeline using synthetic harmonic waveforms (no network
downloads required).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.data_loader import build_cv_splits, format_contextual_text, normalize_waveform
from src.evaluate import (
    compute_classification_metrics,
    find_prosody_rescued_cases,
    run_acoustic_hypothesis_tests,
    run_mcnemar_test,
)
from src.models import (
    BayesianPragmaticFusion,
    GatedMultimodalFusion,
    train_gated_fusion_fold,
    train_logistic_with_oof,
)
from src.prosody_features import extract_praat_features, trim_to_voiced_speech_core


def _make_synthetic_voiced_signal(
    f0_hz: float = 180.0,
    duration_sec: float = 1.5,
    sr: int = 16000,
) -> np.ndarray:
    """Synthesize a clean vowel-like harmonic tone at f0_hz."""
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    sig = (
        0.6 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.3 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t)
        + 0.1 * np.sin(2.0 * np.pi * 3.0 * f0_hz * t)
    )
    return sig.astype(np.float32)


def test_normalize_waveform_stereo_resampling_and_peak():
    orig_sr = 24000
    t = np.linspace(0.0, 2.5, int(orig_sr * 2.5), endpoint=False)
    stereo = np.vstack([0.2 * np.sin(2 * np.pi * 200 * t), 0.4 * np.sin(2 * np.pi * 200 * t)])

    norm = normalize_waveform(stereo, orig_sr=orig_sr, target_sr=16000, max_seconds=2.0)

    assert norm.ndim == 1
    assert norm.dtype == np.float32
    assert len(norm) == 32000
    assert np.isclose(np.max(np.abs(norm)), 1.0, atol=1e-4)


def test_format_contextual_text_variants():
    ctx_list = ["Turn 1", "Turn 2", "Turn 3"]
    formatted = format_contextual_text("Oh great.", ctx_list, context_turns=2)
    assert formatted == "Context: Turn 2 | Turn 3 </s> Utterance: Oh great."

    assert format_contextual_text("Hello", "Prior line") == "Context: Prior line </s> Utterance: Hello"
    assert format_contextual_text("Hello", None) == "Hello"


def test_build_cv_splits_stratified_and_speaker_independent():
    rng = np.random.default_rng(42)
    speakers = np.repeat([f"SPK_{i}" for i in range(10)], 6)
    labels = np.tile([0, 1], 30)
    meta_df = pd.DataFrame({"speaker": speakers, "label": labels})

    strat_splits = build_cv_splits(meta_df, n_splits=5, mode="stratified", seed=42)
    assert len(strat_splits) == 5
    for tr, va in strat_splits:
        assert len(set(tr).intersection(set(va))) == 0
        assert 0.35 <= meta_df.iloc[va]["label"].mean() <= 0.65

    spk_splits = build_cv_splits(meta_df, n_splits=5, mode="speaker_independent", seed=42)
    assert len(spk_splits) == 5
    for tr, va in spk_splits:
        tr_speakers = set(meta_df.iloc[tr]["speaker"])
        va_speakers = set(meta_df.iloc[va]["speaker"])
        assert tr_speakers.isdisjoint(va_speakers)

    _ = rng  # keep deterministic fixture explicit


def test_extract_praat_features_synthetic_harmonic():
    sr = 16000
    wav = _make_synthetic_voiced_signal(f0_hz=180.0, duration_sec=1.5, sr=sr)
    feats = extract_praat_features(wav, sr=sr, pitch_floor=75.0, pitch_ceiling=500.0)

    expected_keys = {
        "duration_sec",
        "voiced_fraction",
        "f0_mean_hz",
        "f0_range_st",
        "f0_slope_st",
        "intensity_std_db",
        "hnr_mean_db",
        "silence_ratio",
        "zcr_mean",
    }
    assert expected_keys.issubset(feats.keys())
    assert np.isclose(feats["duration_sec"], 1.5, atol=0.02)
    assert 165.0 <= feats["f0_mean_hz"] <= 195.0
    assert feats["voiced_fraction"] > 0.7
    assert all(np.isfinite(v) for v in feats.values())


def test_trim_to_voiced_speech_core_removes_silence_and_tail_noise():
    sr = 16000
    rng = np.random.default_rng(7)
    lead_silence = np.zeros(int(1.0 * sr), dtype=np.float32)
    voiced = _make_synthetic_voiced_signal(f0_hz=160.0, duration_sec=1.5, sr=sr)
    # Broadband unvoiced noise simulating trailing audience laugh track
    tail_noise = (0.15 * rng.normal(size=int(1.5 * sr))).astype(np.float32)
    full_clip = np.concatenate([lead_silence, voiced, tail_noise])

    trimmed = trim_to_voiced_speech_core(full_clip, sr=sr, pad_sec=0.15)
    assert len(trimmed) < len(full_clip)
    assert int(0.8 * sr) <= len(trimmed) <= int(3.4 * sr)


def test_bayesian_pragmatic_fusion_learns_informative_modality():
    rng = np.random.default_rng(42)
    n = 120
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    # Modality 1 strongly predicts y; Modality 2 is pure random noise
    p_informative = np.where(y == 1, rng.uniform(0.7, 0.95, n), rng.uniform(0.05, 0.3, n))
    p_noise = rng.uniform(0.4, 0.6, n)

    fusion = BayesianPragmaticFusion().fit([p_informative, p_noise], y)
    probs = fusion.predict_proba([p_informative, p_noise])

    assert fusion.weights_ is not None
    assert np.all(fusion.weights_ >= 0.0)
    assert fusion.weights_[0] > fusion.weights_[1]
    assert np.all((probs > 0.0) & (probs < 1.0))
    metrics = compute_classification_metrics(y, probs)
    assert metrics["roc_auc"] > 0.95


def test_gated_multimodal_fusion_and_logistic_oof():
    rng = np.random.default_rng(123)
    n_tr, n_va = 60, 20
    y_tr = np.tile([0, 1], n_tr // 2)
    y_va = np.tile([0, 1], n_va // 2)

    X_t_tr = rng.normal(size=(n_tr, 32)).astype(np.float32) + y_tr[:, None] * 0.5
    X_t_va = rng.normal(size=(n_va, 32)).astype(np.float32) + y_va[:, None] * 0.5
    X_a_tr = rng.normal(size=(n_tr, 10)).astype(np.float32) + y_tr[:, None] * 0.4
    X_a_va = rng.normal(size=(n_va, 10)).astype(np.float32) + y_va[:, None] * 0.4

    # Check forward pass gate simplex constraint
    net = GatedMultimodalFusion({"text": 16, "audio": 10}, hidden_dim=16, dropout=0.1)
    logits, gates = net(
        {"text": torch.randn(4, 16), "audio": torch.randn(4, 10)},
        return_gates=True,
    )
    assert logits.shape == (4,)
    assert gates.shape == (4, 2)
    assert torch.allclose(gates.sum(dim=-1), torch.ones(4), atol=1e-5)

    # Check fold trainer with in-fold PCA compression
    probs_va, fold_gates = train_gated_fusion_fold(
        {"text": X_t_tr, "audio": X_a_tr},
        y_tr,
        {"text": X_t_va, "audio": X_a_va},
        y_va,
        max_pca_dim=12,
        hidden_dim=16,
        epochs=6,
        patience=3,
        seed=42,
    )
    assert probs_va.shape == (n_va,)
    assert fold_gates.shape == (n_va, 2)
    assert np.all((probs_va >= 0.0) & (probs_va <= 1.0))

    # Check OOF logistic wrapper
    va_p, oof_p = train_logistic_with_oof(X_t_tr, y_tr, X_t_va, C=0.1, inner_cv=3)
    assert va_p.shape == (n_va,)
    assert oof_p.shape == (n_tr,)


def test_acoustic_hypothesis_tests_mcnemar_and_case_mining():
    rng = np.random.default_rng(0)
    n = 80
    y = np.array([0] * 40 + [1] * 40)
    df = pd.DataFrame(
        {
            "f0_mean_hz": np.concatenate([rng.normal(220, 15, 40), rng.normal(185, 15, 40)]),
            "noise_feat": rng.normal(0, 1, n),
        }
    )

    stat_df = run_acoustic_hypothesis_tests(df, y)
    f0_row = stat_df.loc[stat_df["feature"] == "f0_mean_hz"].iloc[0]
    assert f0_row["cohens_d"] < -1.0
    assert bool(f0_row["significant_05"]) is True

    y_small = np.array([1, 1, 0, 0, 1, 0])
    p_text = np.array([0.2, 0.8, 0.9, 0.1, 0.7, 0.2])
    p_fusion = np.array([0.85, 0.82, 0.15, 0.2, 0.75, 0.25])
    mc = run_mcnemar_test(y_small, p_text, p_fusion)
    assert mc["model_b_rescued"] == 2
    assert mc["model_a_only_correct"] == 0

    meta = pd.DataFrame({"sample_id": [f"u{i}" for i in range(6)], "text": ["x"] * 6})
    rescued = find_prosody_rescued_cases(meta, y_small, p_text, p_fusion, top_k=5)
    assert list(rescued["sample_id"]) == ["u2", "u0"]
