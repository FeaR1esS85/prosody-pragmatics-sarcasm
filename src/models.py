"""
models.py
=========
Model suite for Prosody-to-Pragmatics:
- Unimodal regularized baselines (Text / Prosody / SSL Speech)
- GatedMultimodalFusion (M4): PyTorch gated attention fusion with in-fold PCA compression
- BayesianPragmaticFusion (M5): OOF-calibrated MLE Bayesian log-odds fusion (CaRSA-inspired)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


class GatedMultimodalFusion(nn.Module):
    """Modality-gated neural fusion network outputting interpretable per-sample gate weights."""

    def __init__(
        self,
        modality_dims: Dict[str, int],
        hidden_dim: int = 32,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.modality_names = list(modality_dims.keys())
        self.encoders = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for name, dim in modality_dims.items()
            }
        )
        n_mod = len(self.modality_names)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * n_mod, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, n_mod),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, inputs: Dict[str, torch.Tensor], return_gates: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        encoded = [self.encoders[name](inputs[name]) for name in self.modality_names]
        stacked = torch.stack(encoded, dim=1)
        concat = torch.cat(encoded, dim=-1)

        weights = torch.softmax(self.gate(concat), dim=-1)
        fused = (stacked * weights.unsqueeze(-1)).sum(dim=1)
        logits = self.classifier(fused).squeeze(-1)

        if return_gates:
            return logits, weights
        return logits


class BayesianPragmaticFusion:
    """
    OOF-calibrated Bayesian Log-Odds Pragmatic Fusion (CaRSA-inspired):
    Combines modality-specific probabilities via non-negative MLE log-odds weights:

        logit P(S | m_1, ..., m_K) = sum_k (w_k * logit P(S | m_k)) + bias

    Always fit on nested out-of-fold (OOF) training probabilities to prevent
    high-dimensional modalities from dominating weights via in-sample overfitting.
    """

    def __init__(self, l2_reg: float = 1e-2, eps: float = 1e-5):
        self.l2_reg = l2_reg
        self.eps = eps
        self.weights_: Optional[np.ndarray] = None
        self.bias_: float = 0.0

    def _to_logit_matrix(self, probs_list: List[np.ndarray]) -> np.ndarray:
        return np.column_stack([logit(np.clip(p, self.eps, 1.0 - self.eps)) for p in probs_list])

    def fit(self, probs_list: List[np.ndarray], y: np.ndarray) -> "BayesianPragmaticFusion":
        y_arr = np.asarray(y, dtype=np.float64)
        L = self._to_logit_matrix(probs_list)
        n_mod = L.shape[1]

        def neg_log_likelihood(params: np.ndarray) -> float:
            w, b = params[:-1], params[-1]
            p = np.clip(expit(L @ w + b), self.eps, 1.0 - self.eps)
            nll = -np.mean(y_arr * np.log(p) + (1.0 - y_arr) * np.log(1.0 - p))
            return float(nll + self.l2_reg * float(np.sum(w ** 2)))

        bounds = [(0.0, 5.0)] * n_mod + [(-3.0, 3.0)]
        x0 = [1.0 / n_mod] * n_mod + [0.0]
        res = minimize(neg_log_likelihood, x0=x0, bounds=bounds)
        self.weights_ = res.x[:-1]
        self.bias_ = float(res.x[-1])
        return self

    def predict_proba(self, probs_list: List[np.ndarray]) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Call .fit() before .predict_proba().")
        L = self._to_logit_matrix(probs_list)
        return expit(L @ self.weights_ + self.bias_)


def train_logistic_with_oof(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    C: float = 0.05,
    inner_cv: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit an L2-regularized Logistic Regression baseline and return:
    (validation probabilities, nested out-of-fold training probabilities).
    """
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, max_iter=1000, class_weight="balanced", random_state=42),
    )
    pipe.fit(X_train, y_train)
    val_probs = pipe.predict_proba(X_val)[:, 1]
    tr_oof_probs = cross_val_predict(pipe, X_train, y_train, cv=inner_cv, method="predict_proba")[:, 1]
    return val_probs, tr_oof_probs


def train_gated_fusion_fold(
    modalities_train: Dict[str, np.ndarray],
    y_train: np.ndarray,
    modalities_val: Dict[str, np.ndarray],
    y_val: np.ndarray,
    max_pca_dim: int = 24,
    hidden_dim: int = 32,
    dropout: float = 0.4,
    lr: float = 2e-3,
    batch_size: int = 32,
    epochs: int = 45,
    patience: int = 8,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train GatedMultimodalFusion on one fold with in-fold PCA for high-dim modalities."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    names: List[str] = list(modalities_train.keys())
    tr_tensors: List[torch.Tensor] = []
    va_tensors: List[torch.Tensor] = []
    modality_dims: Dict[str, int] = {}

    for name in names:
        sc = StandardScaler()
        x_tr = sc.fit_transform(modalities_train[name])
        x_va = sc.transform(modalities_val[name])
        if x_tr.shape[1] > max_pca_dim:
            n_comp = min(max_pca_dim, x_tr.shape[0] - 2)
            pca = PCA(n_components=n_comp, random_state=seed)
            x_tr = pca.fit_transform(x_tr)
            x_va = pca.transform(x_va)
        modality_dims[name] = x_tr.shape[1]
        tr_tensors.append(torch.tensor(x_tr, dtype=torch.float32))
        va_tensors.append(torch.tensor(x_va, dtype=torch.float32))

    y_tr_t = torch.tensor(y_train, dtype=torch.float32)
    y_va_t = torch.tensor(y_val, dtype=torch.float32).to(device)
    loader = DataLoader(TensorDataset(*tr_tensors, y_tr_t), batch_size=batch_size, shuffle=True)

    model = GatedMultimodalFusion(modality_dims, hidden_dim=hidden_dim, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2)
    criterion = nn.BCEWithLogitsLoss()

    va_dict = {name: t.to(device) for name, t in zip(names, va_tensors)}
    best_loss = float("inf")
    best_probs = np.zeros(len(y_val), dtype=np.float32)
    best_gates = np.zeros((len(y_val), len(names)), dtype=np.float32)
    wait = 0

    for _ in range(epochs):
        model.train()
        for *xs, yb in loader:
            inp = {name: x.to(device) for name, x in zip(names, xs)}
            optimizer.zero_grad()
            loss = criterion(model(inp), yb.to(device))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits, val_gates = model(va_dict, return_gates=True)
            val_loss = float(criterion(val_logits, y_va_t).item())
            if val_loss < best_loss:
                best_loss = val_loss
                best_probs = torch.sigmoid(val_logits).cpu().numpy()
                best_gates = val_gates.cpu().numpy()
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

    return best_probs, best_gates
