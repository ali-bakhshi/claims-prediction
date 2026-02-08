import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """Abstract base class for all models"""

    def __init__(self, config):
        self.config = config
        self.model = None
        self.is_fitted = False
        self.feature_importance_ = None
        self.training_metrics = {}

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'BaseModel':
        """Fit the model"""
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions"""
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probabilities"""
        pass

    def evaluate(self, X: pd.DataFrame, y: pd.Series,
                 dataset_name: str = "test") -> Dict[str, Any]:
        """Evaluate model performance"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")

        y_pred = self.predict(X)
        y_pred_proba = self.predict_proba(X)

        # Calculate metrics
        metrics = {
            'accuracy': (y_pred == y).mean(),
            'classification_report': classification_report(y, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(y, y_pred).tolist(),
        }

        # Add AUC if probabilities available
        if y_pred_proba.shape[1] > 1:
            metrics['roc_auc'] = roc_auc_score(y, y_pred_proba[:, 1])

        logger.info(f"{dataset_name.title()} Accuracy: {metrics['accuracy']:.4f}")
        if 'roc_auc' in metrics:
            logger.info(f"{dataset_name.title()} ROC-AUC: {metrics['roc_auc']:.4f}")

        return metrics

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Get feature importance if available"""
        return self.feature_importance_
