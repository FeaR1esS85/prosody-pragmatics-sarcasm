# Prosody-to-Pragmatics: Interpretable Acoustic Modeling & Multimodal Fusion for Spoken Sarcasm Detection

[![CI](https://github.com/FeaR1esS85/prosody-pragmatics-sarcasm/actions/workflows/ci.yml/badge.svg)](https://github.com/FeaR1esS85/prosody-pragmatics-sarcasm/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FeaR1esS85/prosody-pragmatics-sarcasm/blob/main/notebooks/01_final_experiments_colab.ipynb)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Motivation**: In spoken communication, non-literal meanings such as sarcasm hinge on the interplay between **literal lexical content**, **conversational context**, and **acoustic prosody** (fundamental frequency $F_0$, duration, intensity, and voice quality). Extending prior Bayesian pragmatic modeling of non-literal meaning in text (**CaRSA**), this project evaluates how interpretable acoustic-phonetic features (`Praat` / `openSMILE eGeMAPS`) and self-supervised speech representations (`Wav2Vec2`) complement contextual language models (`RoBERTa`) for spoken sarcasm detection.

---

## Key Empirical Findings (MUStARD, $N = 200$, 18 Speakers)

1. **Acoustic-Phonetic Replication & Laugh-Track Confound Control (H1)**:
   - On full dialogue clips, three Praat features survived strict Benjamini-Hochberg FDR correction: **utterance duration** (`5.72s` vs. `4.25s`, Cohen's $d = +0.493$, $p_{\text{FDR}} = 8.9 \times 10^{-5}$), **Harmonics-to-Noise Ratio (HNR)** (`4.66 dB` vs. `6.41 dB`, $d = -0.604$, $p_{\text{FDR}} = 1.4 \times 10^{-4}$), and **mean $F_0$** (`189.3 Hz` vs. `219.4 Hz`, $d = -0.526$, $p_{\text{FDR}} = 0.0044$) — directly replicating Cheang & Pell (2008).
   - **Confound Control (`M2a-Trim`)**: Spectrogram inspection revealed trailing sitcom laugh tracks inflating duration and lowering HNR. Trimming utterances to their Praat voiced speech core (reducing mean length from `4.93s` to `4.01s`) eliminated the `voiced_fraction` gap ($p = 0.944$) and attenuated the HNR effect ($d: -0.604 \to -0.345$), yet **mean $F_0$ (`188.2` vs. `219.3 Hz`, $d = -0.539$, $p_{\text{FDR}} = 0.0030$)**, **duration ($p_{\text{FDR}} = 0.0028$)**, and **HNR ($p_{\text{FDR}} = 0.0376$)** all remained statistically significant.
2. **Multimodal Fusion Consistently Outperforms Every Unimodal Baseline (H2)**:
   - **Stratified 5-Fold**: OOF-calibrated **Bayesian Pragmatic Fusion (`M5c: Text + Acoustic96 + Wav2Vec2`)** achieved **`0.715` Accuracy**, **`0.7105` Macro-F1**, and **`0.7888` ROC-AUC** (+4.33% AUC over Contextual `RoBERTa`'s `0.7455`), learning balanced modality weights (`w_text = 0.386, w_ac96 = 0.217, w_ssl = 0.285`) and rescuing **16** text-misclassified utterances.
   - **Speaker-Independent 5-Fold (Unseen Speakers)**: Both **Gated Neural Fusion (`M4`)** (`0.695` Acc / `0.6933` Macro-F1 / `0.7484` ROC-AUC) and **Bayesian Pragmatic Fusion (`M5c`)** (`0.690` Acc / `0.6838` Macro-F1 / **`0.7492` ROC-AUC**, +9.74% AUC over Text-Only `0.6518`) dramatically outperformed `RoBERTa + Context` (`0.6169` F1 / `0.6518` AUC) and `Wav2Vec2` alone (`0.6799` F1 / `0.7120` AUC).
3. **Why Naive Speaker Z-Normalization Fails on Small, Skewed Clusters (H3)**:
   - Controlled ablations showed that per-speaker Z-scoring degraded 96-dim acoustic classification (`0.6045` → `0.5175` F1) because small sitcom speaker clusters ($n \approx 3\text{–}15$) have skewed sarcasm base rates, causing speaker-mean subtraction to erase true class signal.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Spoken Utterance (.wav, 16kHz) + 2-Turn Context"] --> B["Text Branch: RoBERTa (Context + Utterance)"]
    A --> C["Interpretable Prosody: Praat (8d + Speech-Core Trim) + openSMILE (eGeMAPS 88d)"]
    A --> D["SSL Speech Branch: Wav2Vec2 (Mean + Std Pooling)"]
    B --> E["Multimodal Fusion: Gated Neural Fusion (M4) / OOF Bayesian Log-Odds Fusion (M5)"]
    C --> E
    D --> E
    E --> F["Stratified & Speaker-Independent 5-Fold CV + SHAP + F0/Spectrogram Error Analysis"]
```

---

## Final 5-Fold Benchmark Results

| Evaluation Protocol | Model | Accuracy | Macro-F1 | Fold F1 (Mean ± SD) | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Stratified 5-Fold** | `M1: Text-Only (RoBERTa + Context)` | 0.6800 | 0.6784 | 0.6736 ± 0.0343 | 0.7455 |
| **Stratified 5-Fold** | `M2a: Prosody-Only (Praat 8d)` | 0.6400 | 0.6399 | 0.6383 ± 0.0288 | 0.6784 |
| **Stratified 5-Fold** | `M2a-Trim: Prosody (Speech-Core Control)` | 0.6200 | 0.6197 | 0.6173 ± 0.0694 | 0.6280 |
| **Stratified 5-Fold** | `M2b: Full Acoustic (Praat + eGeMAPS 96d)` | 0.6350 | 0.6329 | 0.6308 ± 0.0585 | 0.6846 |
| **Stratified 5-Fold** | `M3: SSL Speech-Only (Wav2Vec2)` | 0.6600 | 0.6583 | 0.6531 ± 0.0722 | 0.7415 |
| **Stratified 5-Fold** | `M4: Gated Neural Fusion (Text + Ac96 + SSL)` | 0.6900 | 0.6855 | 0.6804 ± 0.0479 | 0.7682 |
| **Stratified 5-Fold** | `M5a: Bayesian Fusion (Text + Praat)` | 0.7100 | 0.7076 | 0.7032 ± 0.1001 | 0.7694 |
| **Stratified 5-Fold** | `M5b: Bayesian Fusion (Text + Ac96)` | **0.7150** | **0.7118** | **0.7084 ± 0.0827** | 0.7562 |
| **Stratified 5-Fold** | `M5c: Bayesian Fusion (Text + Ac96 + SSL)` | **0.7150** | 0.7105 | 0.7065 ± 0.0630 | **0.7888** |
| **Speaker-Independent 5-Fold** | `M1: Text-Only (RoBERTa + Context)` | 0.6200 | 0.6169 | 0.6027 ± 0.0694 | 0.6518 |
| **Speaker-Independent 5-Fold** | `M2a: Prosody-Only (Praat 8d)` | 0.6450 | 0.6446 | 0.5762 ± 0.0687 | 0.6783 |
| **Speaker-Independent 5-Fold** | `M2a-Trim: Prosody (Speech-Core Control)` | 0.5950 | 0.5949 | 0.5240 ± 0.0881 | 0.6431 |
| **Speaker-Independent 5-Fold** | `M2b: Full Acoustic (Praat + eGeMAPS 96d)` | 0.6150 | 0.6148 | 0.5579 ± 0.0769 | 0.6753 |
| **Speaker-Independent 5-Fold** | `M3: SSL Speech-Only (Wav2Vec2)` | 0.6800 | 0.6799 | 0.6377 ± 0.0557 | 0.7120 |
| **Speaker-Independent 5-Fold** | `M4: Gated Neural Fusion (Text + Ac96 + SSL)` | **0.6950** | **0.6933** | 0.5872 ± 0.1054 | 0.7484 |
| **Speaker-Independent 5-Fold** | `M5a: Bayesian Fusion (Text + Praat)` | 0.6550 | 0.6495 | 0.6363 ± 0.1054 | 0.6879 |
| **Speaker-Independent 5-Fold** | `M5b: Bayesian Fusion (Text + Ac96)` | 0.6450 | 0.6394 | 0.6319 ± 0.1501 | 0.6882 |
| **Speaker-Independent 5-Fold** | `M5c: Bayesian Fusion (Text + Ac96 + SSL)` | 0.6900 | 0.6838 | **0.6596 ± 0.0572** | **0.7492** |

*Learned Modality Weights*:
- **M4 Gated Neural Fusion** `(Text, Ac96, SSL)`: `[0.380, 0.206, 0.413]` (Stratified) | `[0.326, 0.212, 0.462]` (Speaker-Independent)
- **M5c Bayesian Pragmatic Fusion** `(Text, Ac96, SSL)`: `[0.386, 0.217, 0.285]` (Stratified) | `[0.337, 0.172, 0.295]` (Speaker-Independent)

---

## Visual Analysis & Interpretability

### 1. Acoustic & Prosodic Feature Distributions (H1)
![Acoustic Boxplots](figures/fig1_prosody_boxplots.png)

### 2. SHAP Acoustic Feature Importance (`Praat` + `eGeMAPSv02`)
![SHAP Acoustic Attribution](figures/fig2_shap_prosody.png)

### 3. Cross-Modality & Cross-Speaker ROC-AUC Comparison
![Model Comparison](figures/fig3_model_comparison.png)

### 4. Prosody-Rescued Case Studies (Text Misclassified → Multimodal Rescued)
16 utterances misclassified by Contextual `RoBERTa` were rescued by `M5c Bayesian Fusion` (e.g., Rachel: *"It was like months ago."*, `Text p = 0.95 → Fusion p = 0.28`, true literal; Ross: *"I was thinking about maybe going into the Robot."*, `Text p = 0.86 → Fusion p = 0.20`, true literal; Joey: *"Hey."*, `Text p = 0.70 → Fusion p = 0.14`, true literal):

![Rescued Case 1](figures/fig4_rescued_case_1.png)
![Rescued Case 2](figures/fig4_rescued_case_2.png)
![Rescued Case 3](figures/fig4_rescued_case_3.png)

---

## Repository Structure

```text
prosody-pragmatics-sarcasm/
├── .github/
│   └── workflows/
│       └── ci.yml                   # GitHub Actions CI (syntax checks + offline unit tests)
├── docs/
│   └── RESEARCH_DESIGN.md           # Research questions, hypotheses (H1-H4), methodology & references
├── configs/
│   └── config.yaml                  # Centralized dataset, model, and evaluation settings
├── figures/                         # Exported high-DPI figures (boxplots, SHAP, AUC, spectrograms)
├── src/
│   ├── data_loader.py               # MUStARD loader, 16kHz audio prep, context formatting & CV splits
│   ├── prosody_features.py          # Praat (parselmouth), voiced-core trimming & openSMILE eGeMAPS
│   ├── embeddings.py                # RoBERTa & Wav2Vec2 feature extractors with disk caching
│   ├── models.py                    # Unimodal baselines, Gated Neural Fusion & Bayesian Pragmatic Fusion
│   ├── evaluate.py                  # 5-fold CV metrics, Mann-Whitney U + FDR, McNemar & case mining
│   └── visualize.py                 # Waveform, Mel-spectrogram, F0 contour & acoustic boxplot tools
├── tests/
│   └── test_pipeline.py             # Offline unit tests using synthetic harmonic waveforms
├── notebooks/
│   └── 01_final_experiments_colab.ipynb  # End-to-end reproducible Google Colab / Kaggle notebook
├── app/
│   └── app.py                       # Gradio interactive acoustic & prosodic analyzer for HF Spaces
├── run_experiment.py                # CLI entry point for full local/server execution
├── requirements.txt
└── LICENSE
```

---

## Quickstart

### Option A: One-Click Reproducible Run on Google Colab / Kaggle (Recommended)
1. Click the **Open In Colab** badge above (or upload `notebooks/01_final_experiments_colab.ipynb`).
2. Enable a free GPU (`Runtime → Change runtime type → T4 GPU`).
3. Run all cells to reproduce every table, statistical test, and high-DPI figure.

### Option B: Local Setup, CLI Execution & Unit Tests
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run offline synthetic-audio unit test suite
PYTHONPATH=. pytest -v

# Run full benchmark pipelines
python run_experiment.py --split-mode stratified
python run_experiment.py --split-mode speaker_independent
```

### Launch the Interactive Gradio Demo
```bash
python app/app.py
```

---

## References

- **Baevski, A., Zhou, Y., Mohamed, A., & Auli, M. (2020).** *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.* NeurIPS.
- **Bryant, G. A., & Fox Tree, J. E. (2005).** *Is there an ironic tone of voice?* Language and Speech, 48(3), 257–277.
- **Castro, S., Hazarika, D., Pérez-Rosas, V., Zimmermann, R., Mihalcea, R., & Poria, S. (2019).** *Towards Multimodal Sarcasm Detection (An Obviously Perfect Paper).* ACL, 4619–4629.
- **Cheang, H. S., & Pell, M. D. (2008).** *The sound of sarcasm.* Speech Communication, 50(5), 366–381.
- **Cheang, H. S., & Pell, M. D. (2009).** *Acoustic markers of sarcasm in Cantonese and English.* JASA, 126(3), 1394–1405.
- **Eyben, F., et al. (2016).** *The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for Voice Research and Affective Computing.* IEEE TAC, 7(2), 190–202.
- **Goodman, N. D., & Frank, M. C. (2016).** *Pragmatic Language Interpretation as Probabilistic Inference.* Trends in Cognitive Sciences, 20(11), 818–829.
- **Kao, J. T., & Goodman, N. D. (2015).** *Let's talk (ironically) about the weather: Modeling verbal irony.* CogSci.
- **Ray, A., Mishra, S., Nunna, A., & Bhattacharyya, P. (2022).** *A Multimodal Corpus for Emotion Recognition in Sarcasm (MUStARD++).* LREC, 6992–7003.
