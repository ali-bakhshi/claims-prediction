import logging
from pathlib import Path
from typing import Dict, Any

import joblib
import pandas as pd

logger = logging.getLogger(__name__)


class PredictionPipeline:
    """Pipeline for making predictions on new data"""

    def __init__(self, model_path: str):
        self.model_path = Path(model_path)
        self.feature_pipeline = None
        self.model = None
        self.config = None

        self._load_artifacts()

    def _load_artifacts(self):
        """Load trained model and feature pipeline"""
        try:
            # Load feature pipeline
            feature_pipeline_path = self.model_path / "feature_pipeline.pkl"
            if feature_pipeline_path.exists():
                self.feature_pipeline = joblib.load(feature_pipeline_path)
                logger.info("Feature pipeline loaded successfully")

            # Load model
            model_path = self.model_path / "final_model.pkl"
            if model_path.exists():
                self.model = joblib.load(model_path)
                logger.info("Model loaded successfully")

            # Load configuration
            config_path = self.model_path / "config.yaml"
            if config_path.exists():
                import yaml
                with open(config_path, 'r') as f:
                    config_dict = yaml.safe_load(f)
                logger.info("Configuration loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load artifacts: {e}")
            raise

    def predict(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Make predictions on new data"""
        if self.feature_pipeline is None or self.model is None:
            raise ValueError("Model artifacts not properly loaded")

        try:
            # Extract features
            logger.info("Extracting features...")
            features = self.feature_pipeline.transform(data)

            # Make predictions
            logger.info("Making predictions...")
            predictions = self.model.predict(features)
            probabilities = self.model.predict_proba(features)

            # Prepare results
            results = {
                'predictions': predictions.tolist(),
                'probabilities': probabilities.tolist(),
                'feature_count': len(features.columns)
            }

            # Add prediction explanations if available
            if hasattr(self.model, 'get_feature_importance'):
                feature_importance = self.model.get_feature_importance()
                if feature_importance:
                    top_features = sorted(
                        feature_importance.items(),
                        key=lambda x: x[1],
                        reverse=True
                    )[:10]
                    results['top_influential_features'] = top_features

            logger.info(f"Generated predictions for {len(data)} records")
            return results

        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise
