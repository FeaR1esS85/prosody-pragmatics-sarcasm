# Research Design, Hypotheses & Literature Review

**Project Title**: *Prosody-to-Pragmatics: Interpretable Acoustic Modeling and Multimodal Fusion for Spoken Sarcasm Detection*

---

## 1. Motivation & Theoretical Background

Prior computational pragmatics work — including Bayesian Rational Speech Act (RSA) models for verbal irony (Kao & Goodman, 2015) and context-aware numeral hyperbole (**CaRSA**) — has primarily operated on **text transcripts**. However, spoken communication conveys critical pragmatic signals through the **acoustic-prosodic channel**. An ostensibly positive utterance such as *"It's just a privilege to watch your mind at work."* is lexically indistinguishable from sincere praise without conversational context and prosodic modulation (e.g., lowered pitch $F_0$, compressed pitch range, slowed speaking rate, or voice quality shifts).

This study bridges **acoustic phonetics**, **self-supervised speech representation learning**, and **probabilistic pragmatic modeling** on naturalistic sitcom dialogue (MUStARD).

---

## 2. Research Questions & Testable Hypotheses

### Research Questions
- **RQ1 (Acoustic Phonetics)**: Which prosodic parameters ($F_0$ mean/range/slope, intensity variability, HNR, voiced fraction, speaking rate) statistically distinguish sarcastic from non-sarcastic speech, and do those effects persist after controlling for sitcom trailing laughter?
- **RQ2 (Multimodal Fusion)**: How do interpretable phonetic features (`Praat` + `openSMILE eGeMAPS`) and self-supervised speech representations (`Wav2Vec2`) complement contextual text encoders (`RoBERTa`)?
- **RQ3 (Cross-Speaker Generalization)**: How does performance change under strict **Speaker-Independent GroupKFold** splits compared to random stratified splits, and how does per-speaker acoustic normalization behave on small, class-imbalanced speaker clusters?
- **RQ4 (Probabilistic Pragmatic Fusion)**: Can an out-of-fold (OOF) calibrated **Bayesian Log-Odds Fusion** module — extending the MLE Bayesian inference framework of CaRSA — match or exceed neural fusion while yielding transparent modality weights?

### Hypotheses
- **H1 (English Prosodic Markers)**: Following Cheang & Pell (2008), sarcastic English utterances are expected to exhibit lower mean $F_0$, reduced HNR, slower speaking rate, and longer utterance duration relative to literal utterances (tested via Mann-Whitney U with Benjamini-Hochberg FDR correction and Cohen's $d$).
- **H2 (Multimodal Complementarity)**: Following Bryant & Fox Tree (2005), neither isolated text nor isolated prosody suffices; fusing contextual text with acoustic features will outperform unimodal baselines (evaluated via Macro-F1, ROC-AUC, and McNemar's test).
- **H3 (Speaker Generalization & Normalization Sensitivity)**: Unseen-speaker splits will reduce absolute accuracy relative to stratified splits due to speaker-specific baseline traits; furthermore, naive per-speaker Z-scoring on small, sarcasm-skewed character subsets can attenuate true class signal.
- **H4 (Calibrated Bayesian Attribution)**: Fitting Bayesian log-odds weights on nested OOF probabilities prevents high-dimensional text overfitting from drowning out acoustic likelihoods, allowing interpretable modality weighting.

---

## 3. Experimental Protocol

### Dataset & Audio Preprocessing
- **Corpus**: MUStARD (Castro et al., 2019), accessed via `DynamicSuperb/SarcasmDetection_Mustard` ($N = 200$ dialogue utterances across 18 speakers with target utterance, preceding dialogue context, speaker ID, show metadata, and `.wav` audio).
- **Standardization**: Converted to mono, resampled to `16 kHz`, peak-normalized, and capped at `15.0 s`.
- **Laugh-Track Confound Control**: A parallel speech-core set (`M2a-Trim`) trims leading silence and trailing unvoiced/broadband audience laughter using Praat voiced-frame percentiles (2nd–96th percentile + 150 ms padding).

### Evaluation Splits
1. **Stratified 5-Fold Cross-Validation**: Preserves label balance across folds.
2. **Speaker-Independent 5-Fold GroupKFold**: Ensures zero speaker overlap between training and validation sets.

### Model Suite
| Model ID | Modality & Representation | Classifier / Fusion |
| :--- | :--- | :--- |
| **M1** | Contextual Text (`2-turn context </s> utterance` → `roberta-base`) | StandardScaler + L2 Logistic Regression (`C=0.05`) |
| **M2a** | Interpretable Phonetics (`Praat`: $F_0$, intensity, HNR, voiced fraction, rate) | StandardScaler + L2 Logistic Regression (`C=0.5`) |
| **M2a-Trim** | Speech-Core Trimmed `Praat` (Laugh-track control) | StandardScaler + L2 Logistic Regression (`C=0.5`) |
| **M2b** | Full Acoustic (`Praat` 8d + `openSMILE eGeMAPSv02` 88d = 96d) | StandardScaler + L2 Logistic Regression (`C=0.05`) |
| **M3** | Self-Supervised Speech (`facebook/wav2vec2-base`, Mean+Std pooling) | StandardScaler + L2 Logistic Regression (`C=0.02`) |
| **M4** | Multimodal Neural Fusion (`Text` + `Acoustic96` + `Wav2Vec2`) | In-fold PCA + `GatedMultimodalFusion` (PyTorch) |
| **M5a/b/c** | Calibrated Bayesian Pragmatic Fusion (CaRSA-inspired) | Nested 3-fold OOF MLE Log-Odds Fusion with non-negative weights |

---

## 4. Future Cross-Linguistic Extension

Cheang & Pell (2009) demonstrated that while **English** speakers lower mean $F_0$ to mark sarcasm, **Cantonese** speakers raise mean $F_0$ due to lexical tone constraints. A natural extension of this pipeline is evaluating cross-linguistic and code-switched (Cantonese/Mandarin–English) spoken irony corpora to test whether acoustic-pragmatic transfer holds across tonal and non-tonal languages.

---

## 5. Core Literature

1. **Cheang, H. S., & Pell, M. D. (2008).** *The sound of sarcasm.* Speech Communication, 50(5), 366–381.
2. **Cheang, H. S., & Pell, M. D. (2009).** *Acoustic markers of sarcasm in Cantonese and English.* JASA, 126(3), 1394–1405.
3. **Bryant, G. A., & Fox Tree, J. E. (2005).** *Is there an ironic tone of voice?* Language and Speech, 48(3), 257–277.
4. **Castro, S., et al. (2019).** *Towards Multimodal Sarcasm Detection (An Obviously Perfect Paper).* ACL, 4619–4629.
5. **Ray, A., Mishra, S., Nunna, A., & Bhattacharyya, P. (2022).** *A Multimodal Corpus for Emotion Recognition in Sarcasm (MUStARD++).* LREC, 6992–7003.
6. **Eyben, F., et al. (2016).** *The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for Voice Research and Affective Computing.* IEEE TAC, 7(2), 190–202.
7. **Baevski, A., et al. (2020).** *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.* NeurIPS.
8. **Kao, J. T., & Goodman, N. D. (2015).** *Let's talk (ironically) about the weather: Modeling verbal irony.* CogSci.
9. **Goodman, N. D., & Frank, M. C. (2016).** *Pragmatic Language Interpretation as Probabilistic Inference.* TiCS, 20(11), 818–829.
