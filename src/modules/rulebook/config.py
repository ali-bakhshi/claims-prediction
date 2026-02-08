"""
Rule configuration constants
Centralized thresholds and business parameters
"""

from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class RuleThresholds:
    """Centralized rule thresholds - easily adjustable per environment"""

    # Fraud Detection Thresholds
    fraud_risk_critical: float = 0.8
    fraud_risk_high: float = 0.7
    fraud_risk_medium: float = 0.5
    fraud_risk_low: float = 0.3

    # LLM Confidence Thresholds
    llm_high_confidence: float = 0.85
    llm_medium_confidence: float = 0.6
    llm_low_confidence: float = 0.3

    # Pre-existing Condition
    pre_existing_high_confidence: float = 0.85
    pre_existing_medium_confidence: float = 0.6

    # Documentation Quality
    documentation_excellent: float = 0.8
    documentation_good: float = 0.6
    documentation_poor: float = 0.3
    evidence_quality_minimum: float = 0.4

    # Temporal Thresholds (days)
    suspicious_delay_days: int = 365
    policy_cooling_off_days: int = 14
    policy_very_new_days: int = 30
    policy_first_year_days: int = 365
    immediate_report_days: int = 7

    # Communication Patterns
    excessive_communications: int = 20
    excessive_timespan_days: int = 30
    sparse_communications: int = 3
    sparse_timespan_days: int = 90

    # Financial Thresholds (AUD)
    small_claim_limit: float = 500.0
    medium_claim_limit: float = 5000.0
    large_claim_limit: float = 10000.0
    very_large_claim_limit: float = 50000.0
    high_premium_tier: float = 2000.0

    # Risk Ratios
    claim_to_premium_suspicious: float = 5.0
    claim_to_premium_high_risk: float = 10.0

    # Customer Scores
    excellent_customer_score: int = 850
    good_customer_score: int = 700
    poor_customer_score: int = 500

    # Medical Evidence
    medical_terminology_strong: float = 0.5
    functional_impact_strong: float = 0.6
    rtw_score_ready: float = 0.7

    # Occupation Risk
    occupation_risk_low_alignment: float = 0.3
    occupation_risk_high_alignment: float = 0.7

    # Coaching/Fraud Indicators
    coaching_indicators_high: float = 0.8
    inconsistency_high: float = 0.7

    def to_dict(self) -> Dict[str, Any]:
        """Export thresholds as dictionary"""
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}


# Default thresholds instance
DEFAULT_THRESHOLDS = RuleThresholds()


def get_thresholds(environment: str = 'production') -> RuleThresholds:
    """
    Get environment-specific thresholds

    Args:
        environment: 'development', 'staging', or 'production'

    Returns:
        RuleThresholds instance
    """
    if environment == 'development':
        # More lenient for testing
        thresholds = RuleThresholds()
        thresholds.fraud_risk_high = 0.8  # Higher bar in dev
        return thresholds

    elif environment == 'staging':
        # Closer to production
        return RuleThresholds()

    else:  # production
        return DEFAULT_THRESHOLDS