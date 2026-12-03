"""
prosody_features.py
===================
Acoustic-phonetic feature extraction module:
1. Praat (parselmouth): Extracts interpretable prosodic markers (F0 statistics
   and contour slope, intensity variability, HNR, voiced fraction, duration, rate).
2. Voiced Speech-Core Trimming: Isolates voiced speech intervals to control for
   leading silence and trailing sitcom audience laughter.
3. openSMILE (eGeMAPSv02): Extracts the standard 88-dim affective acoustic set.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm


def trim_to_voiced_speech_core(
    waveform: np.ndarray,
    sr: int = 16000,
    pitch_floor: float = 75.0,
    pitch_ceiling: float = 500.0,
    pad_sec: float = 0.15,
) -> np.ndarray:
    """Trim leading silence and trailing unvoiced/laughter tails using Praat voiced frames."""
    try:
        import parselmouth

        snd = parselmouth.Sound(waveform.astype(np.float64), sampling_frequency=sr)
        pitch = snd.to_pitch(pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
        f0 = pitch.selected_array["frequency"]
        xs = pitch.xs()
        voiced_times = xs[f0 > 0]
        if len(voiced_times) >= 5:
            t_start = max(0.0, float(np.percentile(voiced_times, 2)) - pad_sec)
            t_end = min(len(waveform) / float(sr), float(np.percentile(voiced_times, 96)) + pad_sec)
            core = waveform[int(t_start * sr) : int(t_end * sr)]
            if len(core) > int(0.25 * sr):
                return core
    except ImportError:
        pass

    trimmed, _ = librosa.effects.trim(waveform, top_db=25)
    return trimmed if len(trimmed) > int(0.2 * sr) else waveform


def extract_praat_features(
    waveform: np.ndarray,
    sr: int = 16000,
    pitch_floor: float = 75.0,
    pitch_ceiling: float = 500.0,
) -> Dict[str, float]:
    """Extract interpretable phonetic prosody features via Praat (with librosa fallback)."""
    duration = len(waveform) / float(sr)
    feats: Dict[str, float] = {"duration_sec": float(duration)}

    try:
        import parselmouth

        snd = parselmouth.Sound(waveform.astype(np.float64), sampling_frequency=sr)

        # Fundamental frequency (F0 / Pitch)
        pitch = snd.to_pitch(pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
        f0_all = pitch.selected_array["frequency"]
        f0_voiced = f0_all[f0_all > 0]

        feats["voiced_fraction"] = float(len(f0_voiced) / max(len(f0_all), 1))
        if len(f0_voiced) >= 2:
            f0_st = 12.0 * np.log2(f0_voiced / 100.0)
            feats["f0_mean_hz"] = float(np.mean(f0_voiced))
            feats["f0_std_hz"] = float(np.std(f0_voiced))
            feats["f0_median_hz"] = float(np.median(f0_voiced))
            feats["f0_range_st"] = float(np.percentile(f0_st, 95) - np.percentile(f0_st, 5))
            feats["f0_iqr_st"] = float(np.percentile(f0_st, 75) - np.percentile(f0_st, 25))
            feats["f0_slope_st"] = float(np.polyfit(np.linspace(0.0, 1.0, len(f0_st)), f0_st, 1)[0])
        else:
            for k in ["f0_mean_hz", "f0_std_hz", "f0_median_hz", "f0_range_st", "f0_iqr_st", "f0_slope_st"]:
                feats[k] = 0.0

        # Intensity (dB)
        intensity = snd.to_intensity(minimum_pitch=pitch_floor)
        int_vals = intensity.values[0]
        int_vals = int_vals[np.isfinite(int_vals)]
        if len(int_vals) > 0:
            feats["intensity_mean_db"] = float(np.mean(int_vals))
            feats["intensity_std_db"] = float(np.std(int_vals))
            feats["intensity_range_db"] = float(np.percentile(int_vals, 95) - np.percentile(int_vals, 5))
        else:
            feats["intensity_mean_db"] = 0.0
            feats["intensity_std_db"] = 0.0
            feats["intensity_range_db"] = 0.0

        # Harmonics-to-Noise Ratio (HNR)
        harmonicity = snd.to_harmonicity()
        hnr_vals = harmonicity.values[0]
        hnr_vals = hnr_vals[hnr_vals > -200]
        feats["hnr_mean_db"] = float(np.mean(hnr_vals)) if len(hnr_vals) > 0 else 0.0

    except ImportError:
        f0, _, _ = librosa.pyin(waveform, fmin=pitch_floor, fmax=pitch_ceiling, sr=sr)
        f0_voiced = f0[~np.isnan(f0)]
        feats["voiced_fraction"] = float(len(f0_voiced) / max(len(f0), 1))
        if len(f0_voiced) >= 2:
            f0_st = 12.0 * np.log2(f0_voiced / 100.0)
            feats["f0_mean_hz"] = float(np.mean(f0_voiced))
            feats["f0_std_hz"] = float(np.std(f0_voiced))
            feats["f0_median_hz"] = float(np.median(f0_voiced))
            feats["f0_range_st"] = float(np.percentile(f0_st, 95) - np.percentile(f0_st, 5))
            feats["f0_iqr_st"] = float(np.percentile(f0_st, 75) - np.percentile(f0_st, 25))
            feats["f0_slope_st"] = float(np.polyfit(np.linspace(0, 1, len(f0_st)), f0_st, 1)[0])
        else:
            for k in ["f0_mean_hz", "f0_std_hz", "f0_median_hz", "f0_range_st", "f0_iqr_st", "f0_slope_st"]:
                feats[k] = 0.0

        rms = librosa.feature.rms(y=waveform)[0]
        rms_db = librosa.amplitude_to_db(rms + 1e-6)
        feats["intensity_mean_db"] = float(np.mean(rms_db))
        feats["intensity_std_db"] = float(np.std(rms_db))
        feats["intensity_range_db"] = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 5))
        feats["hnr_mean_db"] = 0.0

    rms = librosa.feature.rms(y=waveform)[0]
    silence_thresh = 0.1 * np.max(rms) if np.max(rms) > 0 else 0.0
    feats["silence_ratio"] = float(np.mean(rms < silence_thresh))
    feats["zcr_mean"] = float(np.mean(librosa.feature.zero_crossing_rate(y=waveform)[0]))
    return feats


def extract_opensmile_egemaps(
    waveform: np.ndarray,
    sr: int = 16000,
    smile_extractor=None,
) -> Dict[str, float]:
    """Extract 88-dim eGeMAPSv02 functional acoustic features via openSMILE."""
    if smile_extractor is None:
        import opensmile

        smile_extractor = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
    df = smile_extractor.process_signal(waveform, sr)
    row = df.iloc[0].to_dict()
    return {f"egemaps_{k}": float(v) if np.isfinite(v) else 0.0 for k, v in row.items()}


def extract_prosody_dataframe(
    samples: List,
    use_opensmile: bool = True,
    trim_speech_core: bool = False,
    pitch_floor: float = 75.0,
    pitch_ceiling: float = 500.0,
) -> pd.DataFrame:
    """Batch-extract acoustic features across all utterances."""
    smile_extractor = None
    if use_opensmile:
        try:
            import opensmile

            smile_extractor = opensmile.Smile(
                feature_set=opensmile.FeatureSet.eGeMAPSv02,
                feature_level=opensmile.FeatureLevel.Functionals,
            )
        except ImportError:
            print("[Warning] opensmile not installed; using Praat features only.")
            use_opensmile = False

    rows: List[Dict[str, float]] = []
    for sample in tqdm(samples, desc="Extracting acoustic features"):
        wav = (
            trim_to_voiced_speech_core(sample.waveform, sample.sample_rate, pitch_floor, pitch_ceiling)
            if trim_speech_core
            else sample.waveform
        )
        feat_dict = extract_praat_features(
            wav,
            sr=sample.sample_rate,
            pitch_floor=pitch_floor,
            pitch_ceiling=pitch_ceiling,
        )
        n_words = max(len(sample.text.split()), 1)
        feat_dict["speech_rate_wps"] = float(n_words / max(feat_dict["duration_sec"], 0.1))

        if use_opensmile and smile_extractor is not None:
            feat_dict.update(extract_opensmile_egemaps(wav, sample.sample_rate, smile_extractor))
        rows.append(feat_dict)

    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def normalize_features_by_speaker(
    feat_df: pd.DataFrame,
    speakers: Optional[pd.Series] = None,
    min_utterances: int = 10,
) -> pd.DataFrame:
    """
    Optional per-speaker Z-score normalization.
    Caution: only recommended when each speaker has sufficient balanced utterances
    (e.g., >= min_utterances); small, class-skewed speaker clusters can erase class signal.
    """
    if speakers is None or speakers.isna().all():
        return feat_df.copy()

    norm_df = feat_df.copy()
    for spk in speakers.dropna().unique():
        mask = speakers == spk
        if mask.sum() >= min_utterances:
            sub = norm_df.loc[mask]
            std = sub.std(ddof=0).replace(0, 1.0)
            norm_df.loc[mask] = (sub - sub.mean()) / std
    return norm_df.fillna(0.0)
