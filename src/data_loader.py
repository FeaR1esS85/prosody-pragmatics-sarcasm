"""
data_loader.py
==============
Loads the MUStARD spoken sarcasm corpus from Hugging Face, normalizes audio
to 16 kHz mono waveforms, formats preceding dialogue context, and constructs
Stratified and Speaker-Independent (GroupKFold) cross-validation splits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold


@dataclass
class UtteranceSample:
    """Standardized spoken utterance record."""

    sample_id: str
    waveform: np.ndarray
    sample_rate: int
    text: str
    full_text: str
    label: int  # 1 = sarcastic, 0 = non-sarcastic
    speaker: Optional[str] = None
    context: Optional[str] = None


def normalize_waveform(
    waveform: np.ndarray,
    orig_sr: int,
    target_sr: int = 16000,
    max_seconds: Optional[float] = 15.0,
) -> np.ndarray:
    """Convert audio to 16 kHz mono float32 and apply peak normalization."""
    audio = np.asarray(waveform, dtype=np.float32)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=0)

    if orig_sr != target_sr:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)

    if max_seconds is not None:
        max_len = int(target_sr * max_seconds)
        if len(audio) > max_len:
            audio = audio[:max_len]

    peak = np.max(np.abs(audio))
    if peak > 1e-6:
        audio = audio / peak

    return audio.astype(np.float32)


def _infer_label(raw_label) -> int:
    """Normalize heterogeneous label encodings into binary integers (0 or 1)."""
    if isinstance(raw_label, bool):
        return int(raw_label)
    if isinstance(raw_label, (int, np.integer)):
        return int(raw_label)
    text_val = str(raw_label).strip().lower()
    if text_val in {"1", "true", "yes", "sarcastic", "sarcasm"}:
        return 1
    if text_val in {"0", "false", "no", "non-sarcastic", "not_sarcastic", "literal"}:
        return 0
    raise ValueError(f"Unsupported label value: {raw_label!r}")


def _extract_field(row: Dict, candidates: List[str], default=None):
    for key in candidates:
        if key in row and row[key] is not None:
            return row[key]
    return default


def format_contextual_text(utterance: str, raw_context, context_turns: int = 2) -> str:
    """Prepend the most recent dialogue turns separated by RoBERTa's </s> token."""
    if isinstance(raw_context, list) and len(raw_context) > 0:
        ctx_str = " | ".join(str(c).strip() for c in raw_context[-context_turns:])
        return f"Context: {ctx_str} </s> Utterance: {utterance}"
    if isinstance(raw_context, str) and raw_context.strip():
        return f"Context: {raw_context.strip()} </s> Utterance: {utterance}"
    return utterance


def load_mustard_from_hf(
    dataset_name: str = "DynamicSuperb/SarcasmDetection_Mustard",
    fallback_name: str = "macabdul9/SarcasmDetection_Mustard",
    target_sr: int = 16000,
    max_seconds: float = 15.0,
    context_turns: int = 2,
    max_samples: Optional[int] = None,
) -> Tuple[List[UtteranceSample], pd.DataFrame]:
    """Load and standardize MUStARD audio, transcripts, context, and speaker metadata."""
    from datasets import load_dataset

    try:
        ds_dict = load_dataset(dataset_name)
    except Exception as err:
        print(f"[Info] Failed to load {dataset_name} ({err}); falling back to {fallback_name}...")
        ds_dict = load_dataset(fallback_name)

    samples: List[UtteranceSample] = []
    meta_rows: List[Dict] = []

    idx_counter = 0
    for split in ds_dict.keys():
        for row in ds_dict[split]:
            if max_samples is not None and idx_counter >= max_samples:
                break

            audio_obj = _extract_field(row, ["audio", "speech", "wav"])
            if audio_obj is None:
                continue

            waveform = normalize_waveform(
                waveform=audio_obj["array"],
                orig_sr=audio_obj["sampling_rate"],
                target_sr=target_sr,
                max_seconds=max_seconds,
            )

            utt = str(
                _extract_field(row, ["utterance", "text", "transcript", "sentence"], default="")
            ).strip()
            raw_ctx = _extract_field(row, ["context", "dialogue_context"], default=None)
            full_text = format_contextual_text(utt, raw_ctx, context_turns=context_turns)

            raw_label = _extract_field(row, ["label", "sarcasm", "is_sarcastic"])
            if raw_label is None:
                continue
            label = _infer_label(raw_label)

            speaker = _extract_field(row, ["speaker", "speaker_id", "actor"], default=None)
            sample_id = str(_extract_field(row, ["id", "file", "utt_id"], default=f"utt_{idx_counter:04d}"))

            samples.append(
                UtteranceSample(
                    sample_id=sample_id,
                    waveform=waveform,
                    sample_rate=target_sr,
                    text=utt,
                    full_text=full_text,
                    label=label,
                    speaker=str(speaker).strip() if speaker is not None else None,
                    context=str(raw_ctx) if raw_ctx is not None else None,
                )
            )
            meta_rows.append(
                {
                    "sample_id": sample_id,
                    "text": utt,
                    "full_text": full_text,
                    "label": label,
                    "speaker": str(speaker).strip() if speaker is not None else None,
                    "duration_sec": round(len(waveform) / target_sr, 3),
                }
            )
            idx_counter += 1

    meta_df = pd.DataFrame(meta_rows)
    print(
        f"[Loaded] {len(samples)} utterances | "
        f"Sarcastic={int(meta_df['label'].sum())}, "
        f"Non-sarcastic={int((meta_df['label'] == 0).sum())}"
    )
    return samples, meta_df


def build_cv_splits(
    meta_df: pd.DataFrame,
    n_splits: int = 5,
    mode: str = "stratified",
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create Stratified or Speaker-Independent (GroupKFold) split indices."""
    y = meta_df["label"].values
    if mode == "speaker_independent":
        if "speaker" not in meta_df.columns or meta_df["speaker"].isna().all():
            raise ValueError("Speaker metadata is required for speaker-independent splits.")
        groups = meta_df["speaker"].fillna("UNKNOWN").values
        if len(np.unique(groups)) < n_splits:
            raise ValueError(f"Unique speaker count ({len(np.unique(groups))}) is smaller than n_splits ({n_splits}).")
        return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(y)), y, groups=groups))

    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
