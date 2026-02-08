"""
Claims Inference Pipeline with Rulebook Integration
"""
import logging
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional

from ..modules.rulebook.core import ClaimsRulebook
from ..modules.rulebook.australian_rules import create_australian_insurance_rulebook
from ..modules.rulebook.monitor import RuleMonitor

logger = logging.getLogger(__name__)


class ClaimsInferencePipeline:
    """
    Production inference pipeline with integrated rulebook
    """

    def __init__(self, model_path: str, feature_pipeline_path: str):
        """
        Initialize inference pipeline

        Args:
            model_path: Path to saved model
            feature_pipeline_path: Path to saved feature pipeline
        """
        # Load model and feature pipeline (your existing code)
        self.model = self._load_model(model_path)
        self.feature_pipeline = self._load_feature_pipeline(feature_pipeline_path)

        # Initialize rulebook
        self.rulebook = create_australian_insurance_rulebook()
        self.rule_monitor = RuleMonitor(self.rulebook)

        logger.info("Inference pipeline initialized with rulebook")

    def predict_single_claim(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a single claim with full rulebook integration

        Args:
            claim_data: Raw claim data dictionary

        Returns:
            Decision result with explanation
        """
        # STEP 1: Apply hard reject rules (highest priority)
        hard_reject = self.rulebook.apply_hard_rejects(claim_data)
        if hard_reject:
            logger.info(f"Claim {claim_data.get('claimnumber')} rejected by rule {hard_reject['rule_id']}")
            self.rule_monitor.log_decision(claim_data, hard_reject)
            return hard_reject

        # STEP 2: Apply hard approve rules
        hard_approve = self.rulebook.apply_hard_approves(claim_data)
        if hard_approve:
            logger.info(f"Claim {claim_data.get('claimnumber')} approved by rule {hard_approve['rule_id']}")
            self.rule_monitor.log_decision(claim_data, hard_approve)
            return hard_approve

        # STEP 3: Apply soft feature rules to enhance data
        enhanced_features = self.rulebook.apply_soft_features(claim_data)

        # Merge enhanced features with original claim data
        enhanced_claim_data = {**claim_data, **enhanced_features}

        # STEP 4: Process through feature pipeline
        processed_features = self.feature_pipeline.transform(
            pd.DataFrame([enhanced_claim_data])
        )

        # STEP 5: Get ML prediction
        ml_probability = self.model.predict_proba(processed_features)[0, 1]
        ml_decision = 'approve' if ml_probability >= 0.5 else 'reject'

        ml_prediction = {
            'decision': ml_decision,
            'probability': ml_probability,
            'confidence': max(ml_probability, 1 - ml_probability)
        }

        # STEP 6: Apply override rules (can change ML prediction)
        override = self.rulebook.apply_overrides(
            claim_data=claim_data,
            ml_prediction=ml_prediction,
            enhanced_features=enhanced_features
        )

        if override:
            logger.info(f"Claim {claim_data.get('claimnumber')} overridden by rule {override['rule_id']}")
            final_result = override
        else:
            # Use ML prediction
            final_result = ml_prediction
            final_result['decision_source'] = 'ml_model'

        # Add metadata
        final_result.update({
            'claim_id': claim_data.get('claimnumber'),
            'enhanced_features_applied': list(enhanced_features.keys()),
            'processing_timestamp': pd.Timestamp.now().isoformat()
        })

        # Log for monitoring
        self.rule_monitor.log_decision(claim_data, final_result)

        return final_result

    def predict_batch(self, claims_df: pd.DataFrame) -> pd.DataFrame:
        """
        Process multiple claims efficiently

        Args:
            claims_df: DataFrame with claim data

        Returns:
            DataFrame with predictions and explanations
        """
        results = []

        for idx, claim_row in claims_df.iterrows():
            claim_data = claim_row.to_dict()
            result = self.predict_single_claim(claim_data)
            results.append(result)

        return pd.DataFrame(results)

    def _load_model(self, model_path: str):
        """Load trained model"""
        import joblib
        return joblib.load(model_path)

    def _load_feature_pipeline(self, pipeline_path: str):
        """Load feature pipeline"""
        import joblib
        return joblib.load(pipeline_path)