"""
embeddings.py
=============
Extracts fixed-length representations with disk caching (.npy):
1. Text representations: RoBERTa (attention-masked mean pooling)
2. Self-supervised speech representations: Wav2Vec2 / HuBERT (mean + std pooling)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from tqdm import tqdm


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def extract_text_embeddings(
    texts: List[str],
    model_name: str = "roberta-base",
    batch_size: int = 32,
    max_length: int = 192,
    cache_path: Optional[str] = None,
) -> np.ndarray:
    """Extract utterance embeddings via a pre-trained Transformer encoder."""
    if cache_path and Path(cache_path).exists():
        print(f"[Cache Hit] Loading text embeddings from {cache_path}")
        return np.load(cache_path)

    from transformers import AutoModel, AutoTokenizer

    device = get_device()
    print(f"[Text] Loading {model_name} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    all_embs: List[np.ndarray] = []
    for start in tqdm(range(0, len(texts), batch_size), desc="Text embeddings"):
        batch_texts = [t if t else "[empty]" for t in texts[start : start + batch_size]]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        out = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        all_embs.append(pooled.cpu().numpy())

    embs = np.vstack(all_embs).astype(np.float32)
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embs)
    return embs


@torch.no_grad()
def extract_speech_embeddings(
    waveforms: List[np.ndarray],
    sr: int = 16000,
    model_name: str = "facebook/wav2vec2-base",
    cache_path: Optional[str] = None,
) -> np.ndarray:
    """Extract self-supervised speech embeddings using Mean + Std temporal pooling."""
    if cache_path and Path(cache_path).exists():
        print(f"[Cache Hit] Loading speech embeddings from {cache_path}")
        return np.load(cache_path)

    from transformers import AutoFeatureExtractor, AutoModel

    device = get_device()
    print(f"[Speech] Loading {model_name} on {device}...")
    feat_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    all_embs: List[np.ndarray] = []
    for wav in tqdm(waveforms, desc="Wav2Vec2 embeddings"):
        if len(wav) < int(0.1 * sr):
            wav = np.pad(wav, (0, int(0.1 * sr) - len(wav)))

        inputs = feat_extractor(wav, sampling_rate=sr, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        hidden = model(**inputs).last_hidden_state.squeeze(0)

        mean_pool = hidden.mean(dim=0)
        std_pool = hidden.std(dim=0) if hidden.size(0) > 1 else torch.zeros_like(mean_pool)
        pooled = torch.cat([mean_pool, std_pool], dim=-1)
        all_embs.append(pooled.cpu().numpy())

    embs = np.vstack(all_embs).astype(np.float32)
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embs)
    return embs
