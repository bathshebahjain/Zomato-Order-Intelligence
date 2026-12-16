
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.features import build_features


class FeatureBuilder(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        self.freq_counts_ = X["restaurant_id"].value_counts()
        return self

    def transform(self, X):
        X = X.copy()
        return build_features(X, self.freq_counts_)
