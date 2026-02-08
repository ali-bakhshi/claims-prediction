import logging
from abc import ABC, abstractmethod

import pandas as pd

logger = logging.getLogger(__name__)


class BaseFeatureExtractor(ABC):
    """Abstract base class for feature extractors"""

    def __init__(self, config):
        self.config = config
        self.feature_names = []
        self.is_fitted = False

    @abstractmethod
    def fit(self, df: pd.DataFrame) -> 'BaseFeatureExtractor':
        """Fit the feature extractor"""
        pass

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform data to extract features"""
        pass

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step"""
        return self.fit(df).transform(df)

    def get_feature_names(self) -> list:
        """Get names of extracted features"""
        return self.feature_names.copy()
