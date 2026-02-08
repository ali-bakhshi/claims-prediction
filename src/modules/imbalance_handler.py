import logging
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE, BorderlineSMOTE

logger = logging.getLogger(__name__)


class ImbalanceHandler:
    """Advanced class imbalance handling"""

    def __init__(self, config):
        self.config = config

    def analyze_imbalance(self, y: pd.Series, dataset_name: str = "") -> Dict[str, Any]:
        """Comprehensive imbalance analysis"""

        class_counts = y.value_counts().sort_index()
        class_props = y.value_counts(normalize=True).sort_index()

        analysis = {
            'class_counts': class_counts.to_dict(),
            'class_proportions': class_props.to_dict(),
            'total_samples': len(y),
            'num_classes': len(class_counts),
            'imbalance_ratio': class_counts.max() / class_counts.min() if len(class_counts) > 1 else 1.0,
            'minority_class_percentage': class_props.min() * 100
        }

        # Determine severity
        if analysis['imbalance_ratio'] > 10:
            analysis['severity'] = 'severe'
        elif analysis['imbalance_ratio'] > 3:
            analysis['severity'] = 'moderate'
        else:
            analysis['severity'] = 'mild'

        logger.info(f"{dataset_name} class analysis:")
        for class_val, count in class_counts.items():
            prop = class_props[class_val]
            logger.info(f"  Class {class_val}: {count:,} ({prop:.1%})")
        logger.info(f"  Imbalance: {analysis['severity']} (ratio: {analysis['imbalance_ratio']:.1f})")

        return analysis

    def handle_imbalance(self, X: pd.DataFrame, y: pd.Series,
                         strategy: str = 'adaptive') -> Tuple[pd.DataFrame, pd.Series]:
        """Handle imbalance with multiple strategies"""

        analysis = self.analyze_imbalance(y, "training")

        if analysis['severity'] == 'mild':
            logger.info("Mild imbalance - using class weights only")
            return X, y

        elif analysis['severity'] == 'moderate':
            return self._handle_moderate_imbalance(X, y)

        else:  # severe
            return self._handle_severe_imbalance(X, y)

    def _handle_moderate_imbalance(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Handle moderate imbalance with BorderlineSMOTE"""

        try:
            logger.info("Applying BorderlineSMOTE for moderate imbalance...")

            # Calculate appropriate k_neighbors
            minority_count = y.value_counts().min()
            k_neighbors = min(5, minority_count - 1)

            if k_neighbors < 1:
                logger.warning("Too few minority samples for SMOTE")
                return X, y

            smote = BorderlineSMOTE(
                random_state=42,
                k_neighbors=k_neighbors,
                sampling_strategy='auto'
            )

            X_clean = X.fillna(0).replace([np.inf, -np.inf], 0)
            X_resampled, y_resampled = smote.fit_resample(X_clean, y)

            logger.info(f"BorderlineSMOTE: {len(X)} -> {len(X_resampled)} samples")

            return pd.DataFrame(X_resampled, columns=X.columns), pd.Series(y_resampled)

        except Exception as e:
            logger.warning(f"BorderlineSMOTE failed: {e}. Using original data.")
            return X, y

    def _handle_severe_imbalance(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Handle severe imbalance with combined approach"""

        try:
            logger.info("Applying SMOTETomek for severe imbalance...")

            minority_count = y.value_counts().min()
            k_neighbors = min(3, minority_count - 1)

            if k_neighbors < 1:
                logger.warning("Too few minority samples for resampling")
                return X, y

            # Use SMOTETomek (SMOTE + Tomek link removal)
            smote_tomek = SMOTETomek(
                smote=SMOTE(random_state=42, k_neighbors=k_neighbors),
                random_state=42
            )

            X_clean = X.fillna(0).replace([np.inf, -np.inf], 0)
            X_resampled, y_resampled = smote_tomek.fit_resample(X_clean, y)

            logger.info(f"SMOTETomek: {len(X)} -> {len(X_resampled)} samples")

            # Analyze post-resampling distribution
            self.analyze_imbalance(pd.Series(y_resampled), "post-resampling")

            return pd.DataFrame(X_resampled, columns=X.columns), pd.Series(y_resampled)

        except Exception as e:
            logger.warning(f"SMOTETomek failed: {e}. Trying simple SMOTE...")
            return self._fallback_smote(X, y)

    def _fallback_smote(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """Fallback to simple SMOTE"""
        try:
            minority_count = y.value_counts().min()
            k_neighbors = min(2, minority_count - 1)

            if k_neighbors < 1:
                return X, y

            smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
            X_clean = X.fillna(0).replace([np.inf, -np.inf], 0)
            X_resampled, y_resampled = smote.fit_resample(X_clean, y)

            return pd.DataFrame(X_resampled, columns=X.columns), pd.Series(y_resampled)

        except Exception as e:
            logger.warning(f"All resampling methods failed: {e}")
            return X, y
