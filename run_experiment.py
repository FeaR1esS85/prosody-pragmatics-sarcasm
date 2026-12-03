"""
run_experiment.py
=================
End-to-end CLI benchmark runner for Prosody-to-Pragmatics:
- Loads MUStARD spoken utterances, dialogue context, and speaker metadata
- Extracts Praat + openSMILE eGeMAPS features (plus speech-core trimmed control)
- Extracts and caches RoBERTa (contextual text) and Wav2Vec2 (SSL speech) embeddings
- Evaluates M1-M5 across Stratified or Speaker-Independent 5-fold CV
- Runs H1 (Mann-Whitney U + BH-FDR) & H2 (McNemar) statistical tests and exports plots
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data_loader import build_cv_splits, load_mustard_from_hf
from src.embeddings import extract_speech_embeddings, extract_text_embeddings
from src.evaluate import (
    compute_classification_metrics,
    find_prosody_rescued_cases,
    run_acoustic_hypothesis_tests,
    run_mcnemar_test,
    summarize_cv_metrics,
)
from src.models import (
    BayesianPragmaticFusion,
    train_gated_fusion_fold,
    train_logistic_with_oof,
)
from src.prosody_features import extract_prosody_dataframe
from src.visualize import plot_prosody_boxplots, plot_utterance_prosody


def main():
    parser = argparse.ArgumentParser(description="Run Prosody-to-Pragmatics Sarcasm Benchmark")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config")
    parser.add_argument(
        "--split-mode",
        type=str,
        default="stratified",
        choices=["stratified", "speaker_independent"],
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap for quick smoke tests")
    parser.add_argument("--skip-ssl", action="store_true", help="Skip Wav2Vec2 extraction for fast CPU runs")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cache_dir = Path(cfg["paths"]["cache_dir"])
    out_dir = Path(cfg["paths"]["outputs_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"])
    for d in (cache_dir, out_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset
    samples, meta_df = load_mustard_from_hf(
        dataset_name=cfg["dataset"]["hf_name"],
        fallback_name=cfg["dataset"]["hf_fallback"],
        target_sr=cfg["dataset"]["target_sample_rate"],
        max_seconds=cfg["dataset"]["max_audio_seconds"],
        context_turns=cfg["dataset"].get("context_turns", 2),
        max_samples=args.max_samples,
    )
    y = meta_df["label"].values

    # 2. Extract acoustic features (full clip + speech-core trimmed control)
    prosody_full_df = extract_prosody_dataframe(
        samples,
        use_opensmile=cfg["prosody"]["use_opensmile"],
        trim_speech_core=False,
        pitch_floor=cfg["prosody"]["pitch_floor_hz"],
        pitch_ceiling=cfg["prosody"]["pitch_ceiling_hz"],
    )
    praat_cols = [c for c in prosody_full_df.columns if not c.startswith("egemaps_")]
    praat_df = prosody_full_df[praat_cols]

    praat_trim_df = extract_prosody_dataframe(
        samples,
        use_opensmile=False,
        trim_speech_core=True,
        pitch_floor=cfg["prosody"]["pitch_floor_hz"],
        pitch_ceiling=cfg["prosody"]["pitch_ceiling_hz"],
    )
    prosody_full_df.to_csv(out_dir / "acoustic_features.csv", index=False)

    stat_df = run_acoustic_hypothesis_tests(praat_df, y)
    stat_df.to_csv(out_dir / "h1_acoustic_stats.csv", index=False)
    print("\n=== H1: Interpretable Acoustic Correlates ===")
    print(stat_df[["feature", "sarcastic_mean", "literal_mean", "cohens_d", "p_value", "p_fdr"]])

    plot_prosody_boxplots(praat_df, y, save_path=str(fig_dir / "fig1_prosody_boxplots.png"))

    X_praat = praat_df.values.astype(np.float32)
    X_praat_trim = praat_trim_df.values.astype(np.float32)
    X_ac96 = prosody_full_df.values.astype(np.float32)

    # 3. Extract contextual text & SSL speech embeddings
    suffix = f"n{len(samples)}"
    X_text = extract_text_embeddings(
        meta_df["full_text"].tolist(),
        model_name=cfg["models"]["text_backbone"],
        cache_path=str(cache_dir / f"text_roberta_ctx_{suffix}.npy"),
    )

    X_speech = None
    if not args.skip_ssl:
        X_speech = extract_speech_embeddings(
            [s.waveform for s in samples],
            sr=cfg["dataset"]["target_sample_rate"],
            model_name=cfg["models"]["speech_backbone"],
            cache_path=str(cache_dir / f"speech_wav2vec2_{suffix}.npy"),
        )

    # 4. 5-Fold Cross-Validation
    splits = build_cv_splits(
        meta_df,
        n_splits=cfg["evaluation"]["n_splits"],
        mode=args.split_mode,
        seed=cfg["seed"],
    )

    model_names = [
        "M1_Text_Only",
        "M2a_Praat_Only",
        "M2a_Trimmed_SpeechCore",
        "M2b_Full_Acoustic_96d",
        "M4_Gated_Fusion",
        "M5a_Bayesian_Text_Praat",
        "M5b_Bayesian_Text_Ac96",
    ]
    if X_speech is not None:
        model_names.insert(4, "M3_SSL_Wav2Vec2_Only")
        model_names.append("M5c_Bayesian_Text_Ac96_SSL")

    oof_probs = {name: np.zeros(len(y), dtype=np.float32) for name in model_names}
    fold_records = {name: [] for name in model_names}

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        print(f"\n--- Fold {fold_idx + 1}/{len(splits)} ({args.split_mode}) ---")
        y_tr, y_va = y[tr_idx], y[va_idx]

        p_text_va, p_text_oof = train_logistic_with_oof(
            X_text[tr_idx], y_tr, X_text[va_idx], C=cfg["models"].get("text_reg_c", 0.05)
        )
        p_praat_va, p_praat_oof = train_logistic_with_oof(
            X_praat[tr_idx], y_tr, X_praat[va_idx], C=cfg["models"].get("praat_reg_c", 0.5)
        )
        p_trim_va, _ = train_logistic_with_oof(
            X_praat_trim[tr_idx], y_tr, X_praat_trim[va_idx], C=cfg["models"].get("praat_reg_c", 0.5)
        )
        p_ac96_va, p_ac96_oof = train_logistic_with_oof(
            X_ac96[tr_idx], y_tr, X_ac96[va_idx], C=cfg["models"].get("acoustic_reg_c", 0.05)
        )

        oof_probs["M1_Text_Only"][va_idx] = p_text_va
        oof_probs["M2a_Praat_Only"][va_idx] = p_praat_va
        oof_probs["M2a_Trimmed_SpeechCore"][va_idx] = p_trim_va
        oof_probs["M2b_Full_Acoustic_96d"][va_idx] = p_ac96_va

        fusion_tr = {"text": X_text[tr_idx], "ac96": X_ac96[tr_idx]}
        fusion_va = {"text": X_text[va_idx], "ac96": X_ac96[va_idx]}
        if X_speech is not None:
            p_ssl_va, p_ssl_oof = train_logistic_with_oof(
                X_speech[tr_idx], y_tr, X_speech[va_idx], C=cfg["models"].get("ssl_reg_c", 0.02)
            )
            oof_probs["M3_SSL_Wav2Vec2_Only"][va_idx] = p_ssl_va
            fusion_tr["ssl"] = X_speech[tr_idx]
            fusion_va["ssl"] = X_speech[va_idx]

        p_gated_va, _ = train_gated_fusion_fold(
            fusion_tr,
            y_tr,
            fusion_va,
            y_va,
            hidden_dim=cfg["models"].get("hidden_dim", 32),
            dropout=cfg["models"].get("dropout", 0.4),
            lr=cfg["models"].get("learning_rate", 2e-3),
            batch_size=cfg["models"].get("batch_size", 32),
            epochs=cfg["models"].get("epochs", 45),
            patience=cfg["models"].get("patience", 8),
            seed=cfg["seed"] + fold_idx,
        )
        oof_probs["M4_Gated_Fusion"][va_idx] = p_gated_va

        bayes_5a = BayesianPragmaticFusion().fit([p_text_oof, p_praat_oof], y_tr)
        oof_probs["M5a_Bayesian_Text_Praat"][va_idx] = bayes_5a.predict_proba([p_text_va, p_praat_va])

        bayes_5b = BayesianPragmaticFusion().fit([p_text_oof, p_ac96_oof], y_tr)
        oof_probs["M5b_Bayesian_Text_Ac96"][va_idx] = bayes_5b.predict_proba([p_text_va, p_ac96_va])

        if X_speech is not None:
            bayes_5c = BayesianPragmaticFusion().fit([p_text_oof, p_ac96_oof, p_ssl_oof], y_tr)
            oof_probs["M5c_Bayesian_Text_Ac96_SSL"][va_idx] = bayes_5c.predict_proba(
                [p_text_va, p_ac96_va, p_ssl_va]
            )

        for name in model_names:
            fold_records[name].append(compute_classification_metrics(y_va, oof_probs[name][va_idx]))

    # 5. Export benchmark table
    rows = []
    for name in model_names:
        summary = summarize_cv_metrics(fold_records[name])
        rows.append(
            {
                "Model": name,
                "Accuracy": summary.loc["accuracy", "formatted"],
                "Macro-F1": summary.loc["macro_f1", "formatted"],
                "ROC-AUC": summary.loc["roc_auc", "formatted"],
            }
        )
    results_table = pd.DataFrame(rows)
    results_table.to_csv(out_dir / f"results_{args.split_mode}.csv", index=False)
    print("\n================ Final 5-Fold Benchmark ================")
    print(results_table.to_string(index=False))

    # 6. Paired significance test & prosody-rescued case plots
    best_fusion = "M5b_Bayesian_Text_Ac96"
    mcnemar_res = run_mcnemar_test(y, oof_probs["M1_Text_Only"], oof_probs[best_fusion])
    print(f"\n=== McNemar Test (M1_Text_Only vs. {best_fusion}) ===")
    print(mcnemar_res)

    rescued_df = find_prosody_rescued_cases(
        meta_df, y, oof_probs["M1_Text_Only"], oof_probs[best_fusion], top_k=5
    )
    rescued_df.to_csv(out_dir / f"prosody_rescued_{args.split_mode}.csv", index=False)

    sample_lookup = {s.sample_id: s for s in samples}
    for i, row in rescued_df.head(3).iterrows():
        s = sample_lookup[row["sample_id"]]
        label_str = "Sarcastic" if row["y_true"] == 1 else "Non-sarcastic"
        plot_utterance_prosody(
            s.waveform,
            sr=s.sample_rate,
            title=f"Rescued Case #{i+1} ({label_str}) | Text p={row['prob_text']:.2f} -> Fusion p={row['prob_fusion']:.2f}",
            transcript=s.text,
            save_path=str(fig_dir / f"fig4_rescued_case_{i+1}.png"),
        )
    print(f"\n[Done] Results and figures saved to {out_dir}/ and {fig_dir}/")


if __name__ == "__main__":
    main()
