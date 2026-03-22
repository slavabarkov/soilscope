import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class Log1pTransformer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self._validate_input(X)
        return self

    def transform(self, X):
        X = np.asarray(X)
        self._validate_input(X)
        return np.log1p(X)

    def inverse_transform(self, X):
        return np.expm1(np.asarray(X))

    def _validate_input(self, X):
        if np.any(X < 0):
            raise ValueError("Log1pTransformer encountered negative values.")
