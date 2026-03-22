import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class SNVTransformer(TransformerMixin, BaseEstimator):
    def __init__(self, eps: float = 1e-8):
        self.eps = float(eps)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        mu = X.mean(axis=1, keepdims=True)
        sd = X.std(axis=1, keepdims=True)
        return (X - mu) / (sd + self.eps)
