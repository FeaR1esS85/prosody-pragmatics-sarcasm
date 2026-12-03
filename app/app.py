"""
app/app.py
==========
Interactive Gradio Demo for Hugging Face Spaces.
Upload or record a spoken English utterance and enter its transcript to inspect:
1. Synchronized Waveform, Mel-Spectrogram, and Praat F0 Pitch Contour
2. Interpretable phonetic & prosodic feature diagnostics
3. Acoustic cue summary (ready to plug in trained fusion weights)
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import gradio as gr
import numpy as np
import pandas as pd

from src.data_loader import normalize_waveform
from src.prosody_features import extract_praat_features
from src.visualize import plot_utterance_prosody


def analyze_utterance(audio_input, transcript: str):
    if audio_input is None:
        return None, pd.DataFrame(), "Please upload a `.wav`/`.mp3` file or record a short English utterance."

    sr, raw_audio = audio_input
    if np.issubdtype(raw_audio.dtype, np.integer):
        raw_audio = raw_audio.astype(np.float32) / np.iinfo(raw_audio.dtype).max

    waveform = normalize_waveform(raw_audio, orig_sr=sr, target_sr=16000, max_seconds=15.0)
    feats = extract_praat_features(waveform, sr=16000)
    n_words = max(len((transcript or "").split()), 1)
    feats["speech_rate_wps"] = float(n_words / max(feats["duration_sec"], 0.1))

    fig = plot_utterance_prosody(
        waveform,
        sr=16000,
        title="Acoustic & Prosodic Profile (Praat F0 + Mel-Spectrogram)",
        transcript=transcript or "(No transcript provided)",
    )

    display_rows = [
        ("Duration (sec)", round(feats["duration_sec"], 2), "Total utterance length"),
        ("Mean F0 (Hz)", round(feats["f0_mean_hz"], 1), "Mean fundamental frequency (often lowered in English sarcasm)"),
        ("F0 Range (semitones)", round(feats["f0_range_st"], 2), "95th-5th percentile pitch span"),
        ("F0 Slope (st/utt)", round(feats["f0_slope_st"], 2), "Global pitch trajectory (negative = falling)"),
        ("Intensity Std (dB)", round(feats["intensity_std_db"], 2), "Loudness variability across the utterance"),
        ("Voiced Fraction", round(feats["voiced_fraction"], 2), "Proportion of voiced speech frames"),
        ("HNR Mean (dB)", round(feats["hnr_mean_db"], 2), "Harmonics-to-Noise Ratio (voice quality / breathiness)"),
        ("Speech Rate (words/s)", round(feats["speech_rate_wps"], 2), "Approximate articulation rate"),
    ]
    metrics_df = pd.DataFrame(display_rows, columns=["Acoustic Feature", "Value", "Phonetic Interpretation"])

    cues = []
    if feats["f0_range_st"] < 6.0:
        cues.append("compressed/flat pitch range")
    if feats["f0_slope_st"] < -1.0:
        cues.append("falling global intonation contour")
    if feats["speech_rate_wps"] < 2.2 and transcript:
        cues.append("slowed speaking rate")
    cue_text = ", ".join(cues) if cues else "prosodic contour close to neutral declarative speech"

    summary_md = (
        f"### Acoustic-Prosodic Diagnostic\n"
        f"- **Observed prosodic cues**: {cue_text}.\n"
        f"- **Model integration**: Run `run_experiment.py` or `notebooks/01_final_experiments_colab.ipynb` to plug "
        f"your trained RoBERTa + Bayesian/Gated Fusion weights directly into this interface."
    )
    return fig, metrics_df, summary_md


with gr.Blocks(title="Prosody-to-Pragmatics Demo", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Prosody-to-Pragmatics: Spoken Sarcasm Acoustic Analyzer
        Upload or record a spoken English utterance (e.g., *"Oh, great, just what I needed today."*) to visualize its
        **Waveform, Mel-Spectrogram, and Praat $F_0$ Pitch Contour** alongside interpretable phonetic features.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            audio_in = gr.Audio(sources=["upload", "microphone"], type="numpy", label="Spoken Utterance (.wav / Mic)")
            text_in = gr.Textbox(
                label="Utterance Transcript",
                placeholder="e.g., It's just a privilege to watch your mind at work.",
            )
            run_btn = gr.Button("Analyze Prosody & Pragmatics", variant="primary")

        with gr.Column(scale=2):
            plot_out = gr.Plot(label="Waveform, Mel-Spectrogram & F0 Pitch Contour")

    with gr.Row():
        table_out = gr.Dataframe(label="Extracted Phonetic & Prosodic Features", interactive=False)
        summary_out = gr.Markdown()

    run_btn.click(
        fn=analyze_utterance,
        inputs=[audio_in, text_in],
        outputs=[plot_out, table_out, summary_out],
    )


if __name__ == "__main__":
    demo.launch()
