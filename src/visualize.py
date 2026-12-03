"""
visualize.py
============
Publication-ready acoustic visualization utilities:
1. plot_utterance_prosody(): Synchronized Waveform + Mel-Spectrogram + Praat F0 pitch contour
2. plot_prosody_boxplots(): Group comparison boxplots for Sarcastic vs. Non-sarcastic utterances
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _extract_f0_curve(
    waveform: np.ndarray,
    sr: int = 16000,
    pitch_floor: float = 75.0,
    pitch_ceiling: float = 500.0,
):
    """Extract time axis and F0 pitch contour (Praat preferred, librosa.pyin fallback)."""
    try:
        import parselmouth

        snd = parselmouth.Sound(waveform.astype(np.float64), sampling_frequency=sr)
        pitch = snd.to_pitch(pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
        times = pitch.xs()
        f0 = pitch.selected_array["frequency"].astype(float)
        f0[f0 == 0] = np.nan
        return times, f0
    except ImportError:
        f0, _, _ = librosa.pyin(waveform, fmin=pitch_floor, fmax=pitch_ceiling, sr=sr)
        return librosa.times_like(f0, sr=sr), f0


def plot_utterance_prosody(
    waveform: np.ndarray,
    sr: int = 16000,
    title: str = "Utterance Acoustic & Prosodic Profile",
    transcript: str = "",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot synchronized Waveform, Mel-Spectrogram, and F0 Pitch Contour."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.0), sharex=True)
    duration = len(waveform) / float(sr)
    time_axis = np.linspace(0, duration, len(waveform))

    axes[0].plot(time_axis, waveform, color="#2563eb", linewidth=0.8)
    axes[0].set_ylabel("Amplitude")
    full_title = f"{title}\n\"{transcript}\"" if transcript else title
    axes[0].set_title(full_title, fontsize=11, fontweight="bold")
    axes[0].grid(alpha=0.25)

    S = librosa.feature.melspectrogram(y=waveform, sr=sr, n_mels=64, fmax=8000)
    S_db = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="mel", ax=axes[1], cmap="magma")
    axes[1].set_ylabel("Mel Freq (Hz)")

    f0_times, f0_vals = _extract_f0_curve(waveform, sr=sr)
    axes[2].plot(f0_times, f0_vals, color="#dc2626", marker="o", markersize=2.5, linewidth=1.6)
    axes[2].set_ylabel("Pitch F0 (Hz)")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig


def plot_prosody_boxplots(
    prosody_df: pd.DataFrame,
    labels: np.ndarray,
    features: Optional[List[str]] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot acoustic feature distributions for Sarcastic vs. Non-sarcastic speech."""
    default_feats = [
        "hnr_mean_db",
        "duration_sec",
        "voiced_fraction",
        "f0_mean_hz",
        "f0_range_st",
        "speech_rate_wps",
    ]
    selected = [f for f in (features or default_feats) if f in prosody_df.columns]
    ncols = 3
    nrows = int(np.ceil(len(selected) / ncols))

    plot_df = prosody_df[selected].copy()
    plot_df["Condition"] = np.where(np.asarray(labels) == 1, "Sarcastic", "Non-sarcastic")

    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4 * nrows))
    axes = np.atleast_1d(axes).flatten()

    palette = {"Non-sarcastic": "#3b82f6", "Sarcastic": "#ef4444"}
    for ax, feat in zip(axes, selected):
        sns.boxplot(
            data=plot_df,
            x="Condition",
            y=feat,
            hue="Condition",
            palette=palette,
            legend=False,
            ax=ax,
            width=0.5,
        )
        ax.set_title(feat, fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=0.25)

    for ax in axes[len(selected) :]:
        ax.axis("off")

    fig.suptitle("Acoustic & Prosodic Distribution: Sarcastic vs. Non-sarcastic", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=220, bbox_inches="tight")
    return fig
