"""
New file: src/modules/cost_configuration.py
Contains centralized cost configuration and data contracts
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional
import logging
import json
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class CostConfiguration:
    """Centralized cost configuration used across all modules"""
    false_positive_cost: float = 5000.0
    false_negative_cost: float = 1500.0
    processing_cost_per_claim: float = 250.0
    average_claim_amount: float = 8500.0
    fraud_investigation_cost: float = 2000.0
    implementation_cost_base: float = 150000.0

    def validate(self) -> bool:
        required_fields = ['false_positive_cost', 'false_negative_cost', 'processing_cost_per_claim']
        for field in required_fields:
            if getattr(self, field) <= 0:
                logger.error(f"Invalid cost configuration: {field} must be positive")
                return False
        return True

    def get_business_costs_dict(self) -> Dict[str, float]:
        return {
            'false_positive_cost': self.false_positive_cost,
            'false_negative_cost': self.false_negative_cost,
            'processing_cost_per_claim': self.processing_cost_per_claim,
            'average_claim_amount': self.average_claim_amount,
            'fraud_investigation_cost': self.fraud_investigation_cost
        }


class CostConfigurationManager:
    """Singleton manager for cost configuration"""
    _instance = None
    _config = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def initialize(self, config: Optional[CostConfiguration] = None):
        if config is None:
            config = CostConfiguration()
        if not config.validate():
            raise ValueError("Invalid cost configuration")
        self._config = config
        logger.info("Cost configuration initialized")

    def get_config(self) -> CostConfiguration:
        if self._config is None:
            self.initialize()
        return self._config


@dataclass
class ModelEvaluationData:
    """Standardized data structure for model evaluation"""
    X_test: Any
    y_test: Any
    predictions: Any
    probabilities: Any
    feature_names: list
    test_claims_data: Optional[Any] = None
    demographics: Optional[Any] = None

    def validate(self) -> tuple[bool, list]:
        errors = []
        if self.X_test is None or self.y_test is None:
            errors.append("Missing required test data")
        if self.predictions is None or self.probabilities is None:
            errors.append("Missing model predictions")
        if not self.feature_names:
            errors.append("Feature names not provided")

        # Shape consistency checks
        try:
            if hasattr(self.X_test, 'shape') and len(self.X_test) != len(self.y_test):
                errors.append(f"Data length mismatch: {len(self.X_test)} vs {len(self.y_test)}")
            if len(self.predictions) != len(self.y_test):
                errors.append("Predictions length mismatch")
        except Exception as e:
            errors.append(f"Validation error: {str(e)}")

        return len(errors) == 0, errors


class BasicAuditTrail:
    """Basic audit trail for decision tracking"""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.audit_file = self.output_dir / 'audit_trail.jsonl'

    def record_prediction(self, category_name: str, sample_id: int,
                          prediction: float, actual_outcome: int = None):
        audit_record = {
            'timestamp': datetime.now().isoformat(),
            'category': category_name,
            'sample_id': sample_id,
            'prediction_probability': float(prediction),
            'predicted_class': int(prediction >= 0.5),
            'actual_outcome': actual_outcome,
            'audit_id': f"{category_name}_{sample_id}_{datetime.now().timestamp()}"
        }

        try:
            with open(self.audit_file, 'a') as f:
                f.write(json.dumps(audit_record) + '\n')
        except Exception as e:
            logger.error(f"Failed to write audit record: {e}")


class DataFlowValidator:
    """Validates data flow between modules"""

    def prepare_model_evaluation_data(self, model, X_test, y_test, feature_names=None,
                                      test_claims_data=None, demographics=None) -> ModelEvaluationData:
        # Generate predictions
        try:
            predictions = model.predict(X_test)
            probabilities = model.predict_proba(X_test)
        except Exception as e:
            raise ValueError(f"Model prediction failed: {str(e)}")

        # Extract feature names
        if feature_names is None:
            if hasattr(X_test, 'columns'):
                feature_names = list(X_test.columns)
            elif hasattr(model, 'feature_names_in_'):
                feature_names = list(model.feature_names_in_)
            else:
                feature_names = [f'feature_{i}' for i in
                                 range(X_test.shape[1] if hasattr(X_test, 'shape') else len(X_test[0]))]

        eval_data = ModelEvaluationData(
            X_test=X_test, y_test=y_test, predictions=predictions,
            probabilities=probabilities, feature_names=feature_names,
            test_claims_data=test_claims_data, demographics=demographics
        )

        # Validate
        is_valid, errors = eval_data.validate()
        if not is_valid:
            error_msg = "Data validation failed:\n" + "\n".join(f"- {error}" for error in errors)
            raise ValueError(error_msg)

        return eval_data