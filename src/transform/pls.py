from typing import Optional

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression


class PLSTransformer(TransformerMixin, BaseEstimator):
    def __init__(self, n_components: int = 10, scale: bool = False):
        self.n_components = int(n_components)
        self.scale = bool(scale)
        self._pls: Optional[PLSRegression] = None

    def fit(self, X, y):
        self._pls = PLSRegression(n_components=self.n_components, scale=self.scale)
        self._pls.fit(X, y)
        return self

    def transform(self, X):
        if self._pls is None:
            raise RuntimeError("PLSTransformer not fitted.")
        return self._pls.transform(X)
