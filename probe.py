from __future__ import annotations

import numpy as np, torch, torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASELINE_DIM = 7242
ENRICH_DIM = 91
EXPECTED_DIM = BASELINE_DIM + ENRICH_DIM
INNER_FOLDS = 5
RNG = 42


def lr_pca(C, pca_dim):
    return Pipeline([
        ("sc", StandardScaler()),
        ("pca", PCA(n_components=pca_dim, random_state=RNG)),
        ("clf", LogisticRegression(C=C, max_iter=5000, solver="lbfgs", random_state=RNG))])


def hgb():
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_depth=4,
        l2_regularization=2.0, random_state=RNG)


def rbf(pca_dim):
    return Pipeline([
        ("sc", StandardScaler()),
        ("pca", PCA(n_components=pca_dim, random_state=RNG)),
        ("rbf", Nystroem(gamma=1.0 / pca_dim, n_components=200, random_state=RNG)),
        ("clf", LogisticRegression(C=0.5, max_iter=5000, random_state=RNG))])


def mlp(pca_dim):
    return Pipeline([
        ("sc", StandardScaler()),
        ("pca", PCA(n_components=pca_dim, random_state=RNG)),
        ("clf", MLPClassifier(hidden_layer_sizes=(64,), activation="relu",
                              alpha=1e-2, max_iter=400, early_stopping=True,
                              validation_fraction=0.15, batch_size=64,
                              random_state=RNG))])


def lr(C): return Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=C, max_iter=5000, random_state=RNG))])


def slice_baseline(X): return X[:, :BASELINE_DIM]
def slice_enrich(X): return X[:, BASELINE_DIM:]
def slice_all(X): return X


BASE_SPECS = [
    ("lr_pca32",  slice_baseline, lambda: lr_pca(C=1e-3, pca_dim=32)),
    ("lr_pca128", slice_baseline, lambda: lr_pca(C=1e-3, pca_dim=128)),
    ("hgb_full",  slice_all,      hgb),
    ("rbf_pca64", slice_baseline, lambda: rbf(pca_dim=64)),
    ("mlp_pca64", slice_baseline, lambda: mlp(pca_dim=64)),
    ("lr_enrich", slice_enrich,   lambda: lr(C=1.0)),
]


class HallucinationProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_models = []
        self.meta_model = None
        self.threshold = 0.5
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x):
        return torch.zeros(x.shape[0])

    @staticmethod
    def meta_factory():
        return LogisticRegression(C=1.0, max_iter=5000, random_state=RNG)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(int)

        n_bases = len(BASE_SPECS)
        oof = np.zeros((len(y), n_bases), dtype=np.float64)
        skf = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RNG)
        for itr, ite in skf.split(X, y):
            for j, (_, slicer, factory) in enumerate(BASE_SPECS):
                m = factory()
                
                m.fit(slicer(X[itr]), y[itr])
                oof[ite, j] = m.predict_proba(slicer(X[ite]))[:, 1]

        meta = self.meta_factory()
        meta.fit(oof, y)
        self.meta_model = meta

        self.base_models = []
        for _, slicer, factory in BASE_SPECS:
            m = factory()
            m.fit(slicer(X), y)
            self.base_models.append((slicer, m))

        meta_oof = np.zeros(len(y), dtype=np.float64)
        for itr, ite in skf.split(oof, y):
            m2 = self.meta_factory()
            m2.fit(oof[itr], y[itr])
            meta_oof[ite] = m2.predict_proba(oof[ite])[:, 1]

        grid = np.linspace(0.05, 0.95, 91)
        best_t, best_f1 = 0.5, -1.0




        for t in grid:
            f = f1_score(y, (meta_oof >= t).astype(int), zero_division=0)
            if f > best_f1:
                best_f1, best_t = f, float(t)
        self.threshold = best_t
        return self

    def fit_hyperparameters(self, X_val, y_val):
        X_val = np.asarray(X_val, dtype=np.float32)
        y_val = np.asarray(y_val).astype(int)
        probs = self.predict_proba(X_val)[:, 1]
        candidates = np.unique(np.concatenate([probs, np.linspace(0.0, 1.0, 101)]))
        best_t = self.threshold
        best_f1 = f1_score(y_val, (probs >= self.threshold).astype(int), zero_division=0)



        for t in candidates:
            score = f1_score(y_val, (probs >= t).astype(int), zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        self.threshold = best_t
        return self

    def predict(self, X): return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        base_p = np.column_stack([
            m.predict_proba(slicer(X))[:, 1]
            for slicer, m in self.base_models
        ])
        p = self.meta_model.predict_proba(base_p)[:, 1]
        return np.stack([1.0 - p, p], axis=1)
