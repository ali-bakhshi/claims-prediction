"""
Helper functions for rule conditions and actions
Feature-specific assessment logic
"""

import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)


def assess_llm_fraud_risk(claim: Dict[str, Any]) -> Dict[str, Any]:
    """
    Composite LLM fraud risk assessment

    Args:
        claim: Claim data with LLM features

    Returns:
        Dictionary with fraud risk metrics
    """
    fraud_score = claim.get('fraud_risk_score', 0)
    inconsistency = claim.get('inconsistency_score', 0)
    coaching = claim.get('coaching_indicators', 0)

    # Weighted composite score
    composite_score = (
            fraud_score * 0.5 +
            inconsistency * 0.3 +
            coaching * 0.2
    )

    return {
        'ai_fraud_composite': composite_score,
        'high_ai_fraud_risk': fraud_score > 0.7 or coaching > 0.8,
        'fraud_score': fraud_score,
        'inconsistency_score': inconsistency,
        'coaching_indicators': coaching
    }


def assess_documentation_quality(claim: Dict[str, Any]) -> Dict[str, Any]:
    """
    Assess claim documentation quality

    Args:
        claim: Claim data with text and LLM features

    Returns:
        Documentation quality metrics
    """
    evidence_quality = claim.get('evidence_quality_score', 0)
    information_density = claim.get('information_density', 0)
    coherence = claim.get('coherence_score', 0)

    # Composite quality score
    composite = (
            evidence_quality * 0.4 +
            information_density * 0.3 +
            coherence * 0.3
    )

    return {
        'documentation_quality_composite': composite,
        'poor_documentation': evidence_quality < 0.3 or information_density < 0.2,
        'excellent_documentation': evidence_quality > 0.8 and coherence > 0.7,
        'evidence_quality': evidence_quality,
        'information_density': information_density,
        'coherence': coherence
    }


def assess_communication_patterns(claim: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyze communication patterns for risk indicators

    Args:
        claim: Claim data with communication features

    Returns:
        Communication pattern analysis
    """
    total_comms = claim.get('total_communications', 0)
    span_days = claim.get('communication_span_days', 1)
    intensity = claim.get('communication_intensity', 0)

    # Suspicious patterns
    excessive = total_comms > 20 and span_days < 30
    sparse = total_comms < 3 and span_days > 90

    risk_score = (
        0.7 if excessive else
        0.5 if sparse else
        0.2
    )

    return {
        'communication_risk_score': risk_score,
        'communication_pattern': (
            'excessive' if excessive else
            'sparse' if sparse else
            'normal'
        ),
        'is_excessive_communication': excessive,
        'is_sparse_communication': sparse
    }


def assess_medical_evidence_strength(claim: Dict[str, Any]) -> Dict[str, Any]:
    """
    Assess medical evidence completeness and quality

    Args:
        claim: Claim data with medical features

    Returns:
        Medical evidence assessment
    """
    has_rtw = claim.get('medicalrtw_provided', False)
    rtw_score = claim.get('rtw_readiness_score', 0)
    medical_density = claim.get('medical_terminology_density', 0)
    functional_impact = claim.get('functional_impact_score', 0)

    # Evidence strength
    strong_evidence = (
            has_rtw and
            medical_density > 0.5 and
            functional_impact > 0.6
    )

    weak_evidence = (
            not has_rtw and
            medical_density < 0.2
    )

    # Composite score
    completeness = (
            (1.0 if has_rtw else 0.0) * 0.3 +
            medical_density * 0.3 +
            functional_impact * 0.4
    )

    return {
        'medical_evidence_strength': (
            0.9 if strong_evidence else
            0.3 if weak_evidence else
            0.6
        ),
        'has_rtw_documentation': has_rtw,
        'medical_completeness_score': completeness,
        'strong_medical_evidence': strong_evidence,
        'weak_medical_evidence': weak_evidence
    }


def assess_temporal_risk_patterns(claim: Dict[str, Any]) -> Dict[str, Any]:
    """
    Assess temporal risk patterns (EOFY, holidays, etc.)

    Args:
        claim: Claim data with temporal features

    Returns:
        Temporal risk assessment
    """
    eofy = claim.get('end_of_financial_year', False)
    eofy_period = claim.get('claim_eofy_period', False)
    holiday = claim.get('holiday_season', False)
    weekend = claim.get('weekend_claim', False)

    # Risk scoring
    risk_factors = []
    if eofy or eofy_period:
        risk_factors.append('end_of_financial_year')
    if holiday:
        risk_factors.append('holiday_season')
    if weekend:
        risk_factors.append('weekend_claim')

    risk_score = len(risk_factors) * 0.2  # Max 0.6 for all three

    return {
        'temporal_risk_score': risk_score,
        'temporal_risk_factors': risk_factors,
        'eofy_claim': eofy or eofy_period,
        'holiday_claim': holiday,
        'weekend_claim': weekend
    }


def assess_llm_confidence_alignment(claim: Dict[str, Any]) -> Dict[str, Any]:
    """
    Check if multiple LLM assessments are aligned

    Args:
        claim: Claim data with LLM features

    Returns:
        LLM confidence alignment metrics
    """
    legitimacy = claim.get('llm_claim_legitimacy_score', 0.5)
    approval_likelihood = claim.get('approval_likelihood_score', 0.5)
    fraud_risk = claim.get('fraud_risk_score', 0)

    # Check alignment (legitimacy should be inverse of fraud)
    alignment_score = 1 - abs(legitimacy - (1 - fraud_risk))

    # Confident assessments
    confident_approval = legitimacy > 0.7 and fraud_risk < 0.3
    confident_rejection = legitimacy < 0.3 or fraud_risk > 0.7
    uncertain = 0.4 <= legitimacy <= 0.6 and 0.4 <= fraud_risk <= 0.6

    return {
        'llm_assessment_alignment': alignment_score,
        'llm_confident_approval': confident_approval,
        'llm_confident_rejection': confident_rejection,
        'llm_uncertainty': uncertain,
        'legitimacy_score': legitimacy,
        'fraud_risk_score': fraud_risk
    }