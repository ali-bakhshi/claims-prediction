"""
Australian insurance business rules implementation
Domain-specific rules for claims processing
"""

import logging
from datetime import datetime
from typing import Dict, Any

from .core import ClaimsRulebook, Rule, RuleType, RulePriority
from .config import get_thresholds, DEFAULT_THRESHOLDS
from .helpers import (
    assess_llm_fraud_risk,
    assess_documentation_quality,
    assess_communication_patterns,
    assess_medical_evidence_strength,
    assess_temporal_risk_patterns,
    assess_llm_confidence_alignment
)

logger = logging.getLogger(__name__)


def _identify_exclusion_type(claim: Dict[str, Any]) -> str:
    """Identify specific type of exclusion"""
    exclusion_indicators = {
        'suicide': ['suicide', 'self-inflicted', 'intentional self-harm'],
        'dangerous_activity': ['skydiving', 'racing', 'extreme sport', 'aviation'],
        'war': ['war', 'terrorism', 'military action'],
        'substance_abuse': ['drug use', 'alcohol abuse', 'substance abuse'],
        'criminal': ['criminal activity', 'illegal act'],
        'pre_existing': ['pre-existing', 'known condition', 'prior diagnosis']
    }

    claim_text = str(claim.get('notetext_clean', '')).lower()

    for exclusion_type, indicators in exclusion_indicators.items():
        if any(indicator in claim_text for indicator in indicators):
            return exclusion_type

    return 'other_exclusion'

def _calculate_dynamic_approval_threshold(claim: Dict[str, Any], ml_prediction: Dict[str, Any]) -> float:
    """Calculate context-aware approval threshold"""
    base_threshold = 0.5

    # Claim amount adjustment
    claim_amount = claim.get('claim_amount', 0)
    if claim_amount > 100000:
        base_threshold += 0.15
    elif claim_amount > 50000:
        base_threshold += 0.10
    elif claim_amount < 5000:
        base_threshold -= 0.05

    # Policy tenure adjustment
    policy_tenure_years = claim.get('policy_tenure_years', 0)
    if policy_tenure_years < 1:
        base_threshold += 0.10
    elif policy_tenure_years >= 5:
        base_threshold -= 0.05

    # Customer loyalty adjustment
    customer_score = claim.get('customer_score', 500)
    if customer_score >= 850:
        base_threshold -= 0.10
    elif customer_score <= 600:
        base_threshold += 0.05

    # LLM risk factors adjustment
    exclusion_risk = claim.get('llm_exclusion_risk_score', 0)
    if exclusion_risk > 0.5:
        base_threshold += (exclusion_risk * 0.2)

    fraud_risk = claim.get('llm_fraud_risk_score', 0)
    if fraud_risk > 0.6:
        base_threshold += (fraud_risk * 0.15)

    # Bound the threshold
    return max(0.3, min(0.85, base_threshold))


def _calculate_temporal_risk_score(claim: Dict[str, Any]) -> float:
    """Calculate comprehensive temporal risk score"""
    risk_score = 0.0

    # Anniversary proximity risk
    if claim.get('near_anniversary', 0) == 1:
        risk_score += 0.3

    # Cooling-off period claims (suspicious)
    if claim.get('policy_cooling_off', 0) == 1:
        risk_score += 0.4

    # End of financial year timing (tax-motivated)
    if claim.get('end_of_financial_year', 0) == 1:
        risk_score += 0.2

    # Same-day reporting for non-urgent conditions
    if claim.get('same_day_reporting', 0) == 1:
        claim_type = str(claim.get('primarynatureofclaim', '')).lower()
        if claim_type not in ['injury', 'trauma', 'accident']:
            risk_score += 0.25

    # Very new policy claims
    if claim.get('policy_tenure_days', 365) < 30:
        risk_score += 0.35

    # Combine with LLM temporal assessment
    llm_temporal_risk = claim.get('llm_temporal_risk_score', 0)
    combined_risk = (risk_score * 0.6) + (llm_temporal_risk * 0.4)

    return min(1.0, combined_risk)


def _create_llm_composite_risk_score(claim: Dict[str, Any]) -> float:
    """Create weighted composite risk score from LLM features"""
    weights = {
        'llm_exclusion_risk_score': 0.25,
        'llm_fraud_risk_score': 0.20,
        'llm_pre_existing_condition_likelihood': 0.20,
        'temporal_risk_composite': 0.15,
        'llm_inconsistency_score': 0.10,
        'llm_coaching_indicators': 0.10
    }

    composite_score = 0.0
    total_weight = 0.0

    for feature, weight in weights.items():
        if feature in claim:
            composite_score += claim[feature] * weight
            total_weight += weight

    # Normalize by total weight used
    if total_weight > 0:
        composite_score = composite_score / total_weight

    return composite_score

def create_australian_insurance_rulebook() -> ClaimsRulebook:
    """
    Create rulebook with Australian insurance business rules

    Returns:
        Configured ClaimsRulebook with all business rules
    """
    rulebook = ClaimsRulebook()
    thresholds = DEFAULT_THRESHOLDS  # Use centralized thresholds

    # ========== HARD REJECT RULES (Critical Priority) ==========

    rulebook.add_rule(Rule(
        rule_id="HR001",
        name="Policy Not Active",
        description="Automatically reject claims on inactive policies",
        rule_type=RuleType.HARD_REJECT,
        priority=RulePriority.CRITICAL,
        condition=lambda claim: not claim.get('policy_active', True),
        action=lambda claim: {
            'decision': 'reject',
            'reason': 'Policy not active at claim date',
            'requires_notification': True
        },
        rationale="Regulatory requirement - cannot approve claims on inactive policies per Insurance Act",
        created_by="Compliance Team",
        created_date="2024-01-01",
        last_modified="2024-01-01",
        tags=['regulatory', 'critical', 'policy_status']
    ))

    rulebook.add_rule(Rule(
        rule_id="HR002",
        name="Confirmed Fraud History",
        description="Reject claims from claimants with confirmed fraud history",
        rule_type=RuleType.HARD_REJECT,
        priority=RulePriority.CRITICAL,
        condition=lambda claim: claim.get('fraud_flag', False) is True,
        action=lambda claim: {
            'decision': 'reject',
            'reason': 'Confirmed fraud history on record',
            'escalate_to': 'fraud_investigation',
            'requires_legal_review': True
        },
        rationale="Zero-tolerance fraud policy - claimants with confirmed fraud cannot make claims",
        created_by="Risk Management",
        created_date="2024-01-01",
        last_modified="2024-01-01",
        tags=['fraud', 'critical', 'risk_management']
    ))

    rulebook.add_rule(Rule(
        rule_id="HR003",
        name="Exceeds Policy Limit",
        description="Reject claims exceeding maximum policy limit",
        rule_type=RuleType.HARD_REJECT,
        priority=RulePriority.CRITICAL,
        condition=lambda claim: (
                claim.get('claim_amount', 0) > claim.get('policy_limit', float('inf'))
        ),
        action=lambda claim: {
            'decision': 'reject',
            'reason': f"Claim amount ${claim.get('claim_amount', 0):,.0f} exceeds policy limit ${claim.get('policy_limit', 0):,.0f}",
            'partial_approval_possible': True,
            'approved_amount': claim.get('policy_limit', 0)
        },
        rationale="Policy contract terms - cannot approve amounts above contractual limit",
        created_by="Legal Team",
        created_date="2024-01-01",
        last_modified="2024-01-01",
        tags=['policy_terms', 'critical', 'financial']
    ))

    rulebook.add_rule(Rule(
        rule_id="HR004",
        name="Outside Coverage Period",
        description="Reject claims for incidents outside policy coverage dates",
        rule_type=RuleType.HARD_REJECT,
        priority=RulePriority.CRITICAL,
        condition=lambda claim: _is_outside_coverage_period(claim),
        action=lambda claim: {
            'decision': 'reject',
            'reason': 'Incident date outside policy coverage period',
            'incident_date': claim.get('incident_date'),
            'policy_start': claim.get('policy_start_date'),
            'policy_end': claim.get('policy_end_date')
        },
        rationale="Policy contract - coverage only applies to incidents within active period",
        created_by="Claims Department",
        created_date="2024-01-01",
        last_modified="2024-01-01",
        tags=['policy_terms', 'critical', 'temporal']
    ))

    rulebook.add_rule(Rule(
        rule_id="HR005",
        name="Excessive Reporting Delay - Policy Breach",
        description="Reject claims with suspicious reporting delays exceeding policy terms",
        rule_type=RuleType.HARD_REJECT,
        priority=RulePriority.HIGH,
        required_features=['suspicious_delay', 'days_to_report'],
        condition=lambda claim: (
                claim.get('suspicious_delay', False) is True and
                claim.get('days_to_report', 0) > thresholds.suspicious_delay_days
        ),
        action=lambda claim: {
            'decision': 'reject',
            'reason': f"Claim reported {claim.get('days_to_report', 0)} days after incident - exceeds policy notification requirement",
            'policy_breach': 'timely_notification',
            'days_delay': claim.get('days_to_report', 0)
        },
        rationale="Policy requires prompt notification per Insurance Contracts Act 1984 (Cth)",
        created_by="Compliance Team",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['regulatory', 'temporal', 'notification', 'policy_breach']
    ))

    rulebook.add_rule(Rule(
        rule_id="HR006",
        name="Pre-Existing Condition - High Confidence",
        description="Reject claims with high-confidence pre-existing condition identification",
        rule_type=RuleType.HARD_REJECT,
        priority=RulePriority.HIGH,
        required_features=['is_pre_existing_condition', 'pre_existing_condition_likelihood'],
        condition=lambda claim: (
                claim.get('is_pre_existing_condition', False) is True and
                claim.get('pre_existing_condition_likelihood', 0) > thresholds.pre_existing_high_confidence
        ),
        action=lambda claim: {
            'decision': 'reject',
            'reason': 'AI assessment identified pre-existing condition with high confidence',
            'confidence': claim.get('pre_existing_condition_likelihood', 0),
            'exclusion_type': 'pre_existing_condition',
            'ai_assessment': True
        },
        rationale="Pre-existing conditions are standard policy exclusions - AI provides reliable detection",
        created_by="Medical Review Team",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['llm', 'medical', 'exclusions', 'pre_existing']
    ))

    rulebook.add_rule(Rule(
        rule_id="HR007",
        name="LLM-Detected Policy Exclusion",
        description="Reject claims with high exclusion risk from LLM analysis",
        rule_type=RuleType.HARD_REJECT,
        priority=RulePriority.CRITICAL,
        condition=lambda claim: (
                claim.get('llm_exclusion_risk_score', 0) >= 0.8 and
                claim.get('llm_policy_exclusion_match', 0) >= 0.7
        ),
        action=lambda claim: {
            'decision': 'reject',
            'reason': f"Claim matches policy exclusion: {_identify_exclusion_type(claim)}",
            'exclusion_type': _identify_exclusion_type(claim),
            'llm_confidence': claim.get('llm_exclusion_risk_score', 0),
            'requires_legal_review': True,
            'policy_reference': claim.get('policy_exclusions', 'See policy document')
        },
        rationale="LLM analysis indicates strong match with documented policy exclusions",
        created_by="ML & Compliance Team",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['exclusion', 'critical', 'llm_enhanced', 'policy_terms']
    ))

    rulebook.add_rule(Rule(
        rule_id="HR008",
        name="Confirmed Pre-existing Condition",
        description="Reject claims with documented pre-existing conditions",
        rule_type=RuleType.HARD_REJECT,
        priority=RulePriority.CRITICAL,
        condition=lambda claim: (
                claim.get('llm_is_pre_existing_condition', 0) == 1.0 or
                claim.get('llm_pre_existing_condition_likelihood', 0) >= 0.85
        ),
        action=lambda claim: {
            'decision': 'reject',
            'reason': 'Condition documented as pre-existing',
            'llm_likelihood': claim.get('llm_pre_existing_condition_likelihood', 0),
            'timeline_evidence': f"Policy tenure: {claim.get('policy_tenure_days', 0)} days, "
                                 f"Claim within: {claim.get('days_to_report', 0)} days",
            'requires_disclosure_review': True,
            'uw_notes_reference': claim.get('uw_notes', 'Review underwriting records')
        },
        rationale="Pre-existing conditions documented in underwriting or identified by timeline analysis",
        created_by="Underwriting & ML Team",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['pre_existing', 'critical', 'llm_enhanced', 'underwriting']
    ))

    # ========== HARD APPROVE RULES (High Priority) ==========

    rulebook.add_rule(Rule(
        rule_id="HA001",
        name="Small Claim Fast Track",
        description="Auto-approve small claims from excellent customers",
        rule_type=RuleType.HARD_APPROVE,
        priority=RulePriority.HIGH,
        condition=lambda claim: (
                claim.get('claim_amount', float('inf')) < 500 and
                claim.get('customer_score', 0) >= 850 and
                claim.get('previous_claims_count', 0) <= 1 and
                claim.get('policy_tenure_years', 0) >= 2
        ),
        action=lambda claim: {
            'decision': 'approve',
            'reason': 'Fast-track approval for small claim from excellent customer',
            'processing_time': '24_hours',
            'confidence': 0.99
        },
        rationale="Operational efficiency - low-risk small claims from excellent customers",
        created_by="Operations Team",
        created_date="2024-01-01",
        last_modified="2024-01-01",
        tags=['efficiency', 'customer_service', 'fast_track']
    ))

    rulebook.add_rule(Rule(
        rule_id="HA002",
        name="Pre-Authorized Service Provider",
        description="Auto-approve claims from pre-authorized service providers",
        rule_type=RuleType.HARD_APPROVE,
        priority=RulePriority.HIGH,
        condition=lambda claim: (
                claim.get('service_provider_id') in claim.get('pre_authorized_providers', []) and
                claim.get('claim_amount', 0) <= claim.get('pre_authorized_limit', 0) and
                claim.get('claim_category') in ['health', 'dental', 'optical']
        ),
        action=lambda claim: {
            'decision': 'approve',
            'reason': 'Pre-authorized service provider within approved limit',
            'direct_payment': True,
            'confidence': 0.95
        },
        rationale="Network provider agreement - pre-vetted providers reduce fraud risk",
        created_by="Network Management",
        created_date="2024-01-01",
        last_modified="2024-01-01",
        tags=['network_provider', 'efficiency', 'health']
    ))

    # ========== SOFT FEATURE RULES (Medium Priority) ==========

    rulebook.add_rule(Rule(
        rule_id="SF001",
        name="High Risk Pattern Indicator",
        description="Flag high-risk patterns for ML model attention",
        rule_type=RuleType.SOFT_FEATURE,
        priority=RulePriority.MEDIUM,
        condition=lambda claim: _has_high_risk_pattern(claim),
        action=lambda claim: {
            'high_risk_indicator': 1.0,
            'risk_factors': _identify_risk_factors(claim),
            'recommended_fraud_check': True
        },
        rationale="Pattern recognition - common fraud indicators from historical analysis",
        created_by="Data Science Team",
        created_date="2024-01-01",
        last_modified="2024-01-01",
        tags=['risk_assessment', 'fraud_detection', 'ml_feature']
    ))

    rulebook.add_rule(Rule(
        rule_id="SF002",
        name="Customer Loyalty Score",
        description="Create loyalty score feature based on customer history",
        rule_type=RuleType.SOFT_FEATURE,
        priority=RulePriority.MEDIUM,
        condition=lambda claim: 'policy_tenure_years' in claim,
        action=lambda claim: {
            'customer_loyalty_score': _calculate_loyalty_score(claim),
            'tenure_band': _get_tenure_band(claim.get('policy_tenure_years', 0))
        },
        rationale="Customer lifetime value - longer tenure correlates with lower fraud risk",
        created_by="Data Science Team",
        created_date="2024-01-01",
        last_modified="2024-01-01",
        tags=['customer_value', 'ml_feature', 'loyalty']
    ))

    rulebook.add_rule(Rule(
        rule_id="SF003",
        name="Claim Frequency Analysis",
        description="Add claim frequency risk indicators",
        rule_type=RuleType.SOFT_FEATURE,
        priority=RulePriority.MEDIUM,
        condition=lambda claim: 'previous_claims_count' in claim,
        action=lambda claim: {
            'claim_frequency_risk': _assess_claim_frequency(claim),
            'is_frequent_claimant': claim.get('previous_claims_count', 0) > 3
        },
        rationale="Frequency analysis - multiple claims in short period increase fraud likelihood",
        created_by="Risk Analytics",
        created_date="2024-01-01",
        last_modified="2024-01-01",
        tags=['frequency', 'risk_assessment', 'ml_feature']
    ))

    rulebook.add_rule(Rule(
        rule_id="SF004",
        name="Text Quality Indicator",
        description="Assess claim description quality and completeness",
        rule_type=RuleType.SOFT_FEATURE,
        priority=RulePriority.MEDIUM,
        condition=lambda claim: 'notetext_clean' in claim or 'claim_description' in claim,
        action=lambda claim: _assess_text_quality(claim),
        rationale="Text analysis - vague/incomplete descriptions correlate with fraudulent claims",
        created_by="NLP Team",
        created_date="2024-01-01",
        last_modified="2024-01-01",
        tags=['text_analysis', 'ml_feature', 'quality']
    ))

    rulebook.add_rule(Rule(
        rule_id="SF005",
        name="Temporal Risk Pattern Analysis",
        description="Enhanced temporal risk scoring combining rules and LLM",
        rule_type=RuleType.SOFT_FEATURE,
        priority=RulePriority.MEDIUM,
        condition=lambda claim: True,
        action=lambda claim: {
            'temporal_risk_composite': _calculate_temporal_risk_score(claim),
            'temporal_risk_factors': {
                'near_anniversary': claim.get('near_anniversary', 0),
                'cooling_off_period': claim.get('policy_cooling_off', 0),
                'eofy_timing': claim.get('end_of_financial_year', 0),
                'immediate_reporting': claim.get('same_day_reporting', 0),
                'policy_age_days': claim.get('policy_tenure_days', 0),
                'llm_assessment': claim.get('llm_temporal_risk_score', 0)
            },
            'temporal_risk_category': 'high' if _calculate_temporal_risk_score(claim) > 0.7
            else 'medium' if _calculate_temporal_risk_score(claim) > 0.4
            else 'low'
        },
        rationale="Temporal patterns combined with LLM analysis improve fraud detection",
        created_by="Fraud Prevention & ML Team",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['temporal', 'fraud_detection', 'ml_enhanced', 'risk_scoring']
    ))

    rulebook.add_rule(Rule(
        rule_id="SF006",
        name="LLM Composite Risk Scoring",
        description="Weighted composite of all LLM risk indicators",
        rule_type=RuleType.SOFT_FEATURE,
        priority=RulePriority.HIGH,
        condition=lambda claim: any(
            claim.get(f) is not None
            for f in ['llm_exclusion_risk_score', 'llm_fraud_risk_score',
                      'llm_pre_existing_condition_likelihood']
        ),
        action=lambda claim: {
            'llm_composite_risk_score': _create_llm_composite_risk_score(claim),
            'llm_risk_category': 'critical' if _create_llm_composite_risk_score(claim) > 0.8
            else 'high' if _create_llm_composite_risk_score(claim) > 0.6
            else 'medium' if _create_llm_composite_risk_score(claim) > 0.4
            else 'low',
            'llm_features_used': [k for k in [
                'llm_exclusion_risk_score', 'llm_fraud_risk_score',
                'llm_pre_existing_condition_likelihood', 'temporal_risk_composite'
            ] if k in claim and claim[k] is not None]
        },
        rationale="Composite LLM risk score provides single comprehensive risk indicator",
        created_by="ML Team",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['llm', 'composite', 'risk_scoring', 'ml_feature']
    ))

    # ========== OVERRIDE RULES (High Priority) ==========

    rulebook.add_rule(Rule(
        rule_id="OR001",
        name="High Value Manual Review",
        description="Route high-value borderline cases to manual review",
        rule_type=RuleType.OVERRIDE,
        priority=RulePriority.HIGH,
        condition=lambda data: (
                0.4 <= data['ml_prediction'].get('probability', 0.5) <= 0.6 and
                data['claim_data'].get('claim_amount', 0) > 10000
        ),
        action=lambda data: {
            'decision': 'manual_review',
            'reason': 'High-value claim with borderline ML confidence',
            'original_ml_prediction': data['ml_prediction'],
            'assign_to': 'senior_adjuster',
            'priority': 'high'
        },
        rationale="Risk management - human oversight for uncertain high-value claims",
        created_by="Senior Management",
        created_date="2024-01-01",
        last_modified="2024-01-01",
        tags=['manual_review', 'high_value', 'risk_management']
    ))

    rulebook.add_rule(Rule(
        rule_id="OR002",
        name="Fraud Score Override",
        description="Override ML with fraud investigation for high fraud scores",
        rule_type=RuleType.OVERRIDE,
        priority=RulePriority.HIGH,
        condition=lambda data: (
                data['enhanced_features'].get('high_risk_indicator', 0) >= 1.0 and
                data['ml_prediction'].get('probability', 0) > 0.3
        ),
        action=lambda data: {
            'decision': 'fraud_investigation',
            'reason': 'High fraud risk indicators detected',
            'original_ml_prediction': data['ml_prediction'],
            'risk_factors': data['enhanced_features'].get('risk_factors', []),
            'assign_to': 'fraud_investigation_team'
        },
        rationale="Fraud prevention - rule-based fraud indicators override optimistic ML predictions",
        created_by="Fraud Prevention Team",
        created_date="2024-01-01",
        last_modified="2024-01-01",
        tags=['fraud_detection', 'override', 'investigation']
    ))

    rulebook.add_rule(Rule(
        rule_id="OR003",
        name="Customer Satisfaction Override",
        description="Fast-track approval for VIP customers with minor disputes",
        rule_type=RuleType.OVERRIDE,
        priority=RulePriority.MEDIUM,
        condition=lambda data: (
                data['claim_data'].get('customer_score', 0) >= 900 and
                data['claim_data'].get('claim_amount', 0) < 2000 and
                0.45 <= data['ml_prediction'].get('probability', 0) <= 0.55
        ),
        action=lambda data: {
            'decision': 'approve',
            'reason': 'VIP customer service - borderline case approved for customer retention',
            'original_ml_prediction': data['ml_prediction'],
            'customer_service_override': True
        },
        rationale="Customer retention - minor borderline claims for VIP customers approved for satisfaction",
        created_by="Customer Experience Team",
        created_date="2024-01-01",
        last_modified="2024-01-01",
        tags=['customer_service', 'vip', 'retention']
    ))

    rulebook.add_rule(Rule(
        rule_id="OR004",
        name="LLM Fraud Score Override",
        description="Override optimistic ML predictions when AI detects high fraud risk",
        rule_type=RuleType.OVERRIDE,
        priority=RulePriority.CRITICAL,
        required_features=[],  # Uses enhanced features
        condition=lambda data: (
                data['enhanced_features'].get('ai_fraud_composite', 0) > thresholds.fraud_risk_critical and
                data['ml_prediction'].get('probability', 0) > 0.4
        ),
        action=lambda data: {
            'decision': 'fraud_investigation',
            'reason': 'High AI fraud risk detected - multiple red flags identified by LLM',
            'fraud_signals': {
                'composite_score': data['enhanced_features'].get('ai_fraud_composite'),
                'fraud_score': data['enhanced_features'].get('fraud_score'),
                'inconsistency': data['enhanced_features'].get('inconsistency_score'),
                'coaching': data['enhanced_features'].get('coaching_indicators')
            },
            'original_ml_prediction': data['ml_prediction'],
            'assign_to': 'fraud_investigation_team',
            'priority': 'urgent'
        },
        rationale="LLM-detected fraud patterns override optimistic ML predictions - AI provides nuanced fraud detection",
        created_by="Fraud Prevention Team",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['llm', 'fraud_detection', 'override', 'critical']
    ))

    rulebook.add_rule(Rule(
        rule_id="OR005",
        name="Occupation Risk Mismatch - Specialist Review",
        description="Route occupation-related claims with risk misalignment to specialists",
        rule_type=RuleType.OVERRIDE,
        priority=RulePriority.HIGH,
        required_features=['is_injury_related_to_occupation', 'occupation_risk_alignment'],
        condition=lambda data: (
                data['claim_data'].get('is_injury_related_to_occupation', False) is True and
                data['claim_data'].get('occupation_risk_alignment', 0) < thresholds.occupation_risk_low_alignment
        ),
        action=lambda data: {
            'decision': 'specialist_review',
            'reason': 'Occupation-related injury with low risk profile alignment - requires specialist assessment',
            'occupation_causation': data['claim_data'].get('occupation_injury_causation_score', 0),
            'risk_alignment': data['claim_data'].get('occupation_risk_alignment', 0),
            'assign_to': 'occupational_health_specialist',
            'priority': 'high',
            'original_ml_prediction': data['ml_prediction']
        },
        rationale="Occupation-related claims need specialist review when AI detects risk profile mismatch",
        created_by="Occupational Health Team",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['occupation', 'specialist_review', 'llm', 'risk_alignment']
    ))

    rulebook.add_rule(Rule(
        rule_id="OR006",
        name="Work-Related Injury Coordination",
        description="Route work-related injuries to WorkCover coordination",
        rule_type=RuleType.OVERRIDE,
        priority=RulePriority.HIGH,
        condition=lambda data: (
                data['enhanced_features'].get('llm_is_injury_related_to_occupation', 0) == 1.0 or
                data['enhanced_features'].get('llm_occupation_injury_causation_score', 0) >= 0.75
        ),
        action=lambda data: {
            'decision': 'workcover_coordination',
            'reason': 'Strong evidence of work-related injury requiring statutory coordination',
            'causation_score': data['enhanced_features'].get('llm_occupation_injury_causation_score', 0),
            'risk_alignment': data['enhanced_features'].get('llm_occupation_risk_alignment', 0),
            'occupation_category': data['claim_data'].get('occupationcategory', 'unknown'),
            'assign_to': 'workcover_coordination_team',
            'priority': 'high',
            'coordination_required': ['WorkCover', 'State Insurance']
        },
        rationale="Work-related injuries require coordination with statutory workers compensation",
        created_by="Claims Operations & ML Team",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['workcover', 'occupational', 'coordination', 'llm_enhanced']
    ))

    rulebook.add_rule(Rule(
        rule_id="OR007",
        name="Context-Aware ML Threshold",
        description="Apply dynamic ML threshold based on claim context",
        rule_type=RuleType.OVERRIDE,
        priority=RulePriority.MEDIUM,
        condition=lambda data: True,  # Always evaluate
        action=lambda data: {
            'decision': 'approve' if data['ml_prediction']['probability'] >=
                                     _calculate_dynamic_approval_threshold(data['claim_data'], data['ml_prediction'])
            else None,
            'dynamic_threshold': _calculate_dynamic_approval_threshold(data['claim_data'], data['ml_prediction']),
            'base_threshold': 0.5,
            'threshold_adjustments': {
                'claim_amount': data['claim_data'].get('claim_amount', 0),
                'policy_tenure': data['claim_data'].get('policy_tenure_years', 0),
                'customer_score': data['claim_data'].get('customer_score', 500),
                'exclusion_risk': data['claim_data'].get('llm_exclusion_risk_score', 0),
                'fraud_risk': data['claim_data'].get('llm_fraud_risk_score', 0)
            },
            'reason': 'Dynamic threshold based on claim risk profile',
            'ml_probability': data['ml_prediction']['probability']
        } if data['ml_prediction']['probability'] >=
             _calculate_dynamic_approval_threshold(data['claim_data'], data['ml_prediction'])
        else {},
        rationale="Risk-adjusted thresholds improve decision quality for different claim profiles",
        created_by="ML & Risk Management Team",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['dynamic', 'context_aware', 'risk_adjusted', 'ml_enhanced']
    ))

    rulebook.add_rule(Rule(
        rule_id="SF005",
        name="Policy Cooling-Off Period Risk",
        description="Flag high-risk claims during policy cooling-off period",
        rule_type=RuleType.SOFT_FEATURE,
        priority=RulePriority.HIGH,
        required_features=['policy_cooling_off'],
        condition=lambda claim: claim.get('policy_cooling_off', False) is True,
        action=lambda claim: {
            'cooling_off_risk': 1.0,
            'cooling_off_claim_ratio': claim.get('claim_amount', 0) / max(claim.get('annual_premium', 1), 1),
            'early_policy_claim': True,
            'policy_tenure_band': 'cooling_off'
        },
        rationale="Claims during cooling-off period have 5x higher fraud likelihood historically",
        created_by="Risk Analytics",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['temporal', 'fraud_risk', 'policy_lifecycle', 'cooling_off']
    ))

    rulebook.add_rule(Rule(
        rule_id="SF006",
        name="LLM Fraud Risk Composite",
        description="Create composite fraud risk score from multiple LLM signals",
        rule_type=RuleType.SOFT_FEATURE,
        priority=RulePriority.HIGH,
        required_features=['fraud_risk_score'],
        condition=lambda claim: 'fraud_risk_score' in claim,
        action=lambda claim: assess_llm_fraud_risk(claim),
        rationale="Composite AI fraud score combining fraud detection, inconsistency, and coaching indicators",
        created_by="AI/ML Team",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['llm', 'fraud_detection', 'ai_assessment', 'composite']
    ))

    rulebook.add_rule(Rule(
        rule_id="SF007",
        name="Claim Documentation Quality Assessment",
        description="Assess completeness and quality of claim documentation",
        rule_type=RuleType.SOFT_FEATURE,
        priority=RulePriority.MEDIUM,
        required_features=['evidence_quality_score'],
        condition=lambda claim: 'evidence_quality_score' in claim,
        action=lambda claim: assess_documentation_quality(claim),
        rationale="Documentation quality is strong predictor of claim legitimacy",
        created_by="AI/ML Team",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['text_analysis', 'quality', 'evidence', 'documentation']
    ))

    rulebook.add_rule(Rule(
        rule_id="SF008",
        name="Financial Year End Risk Pattern",
        description="Flag temporal patterns associated with higher fraud risk",
        rule_type=RuleType.SOFT_FEATURE,
        priority=RulePriority.MEDIUM,
        required_features=['end_of_financial_year', 'claim_eofy_period'],
        condition=lambda claim: (
                claim.get('end_of_financial_year', False) or
                claim.get('claim_eofy_period', False)
        ),
        action=lambda claim: assess_temporal_risk_patterns(claim),
        rationale="EOFY claims show elevated fraud rates due to tax considerations",
        created_by="Risk Analytics",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['temporal', 'seasonal', 'risk_pattern', 'eofy']
    ))

    rulebook.add_rule(Rule(
        rule_id="SF009",
        name="Communication Pattern Analysis",
        description="Analyze communication patterns for fraud indicators",
        rule_type=RuleType.SOFT_FEATURE,
        priority=RulePriority.MEDIUM,
        required_features=['total_communications', 'communication_span_days'],
        condition=lambda claim: 'total_communications' in claim,
        action=lambda claim: assess_communication_patterns(claim),
        rationale="Abnormal communication patterns correlate with fraudulent claims",
        created_by="Risk Analytics",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['communication', 'pattern_analysis', 'fraud_indicator']
    ))

    rulebook.add_rule(Rule(
        rule_id="SF010",
        name="Medical Evidence Strength Assessment",
        description="Assess quality and completeness of medical evidence",
        rule_type=RuleType.SOFT_FEATURE,
        priority=RulePriority.MEDIUM,
        required_features=['medicalrtw_provided', 'medical_terminology_density'],
        condition=lambda claim: 'medicalrtw_provided' in claim,
        action=lambda claim: assess_medical_evidence_strength(claim),
        rationale="Strong medical evidence correlates with legitimate claims",
        created_by="Medical Review Team",
        created_date="2024-01-15",
        last_modified="2024-01-15",
        tags=['medical', 'evidence', 'documentation']
    ))

    logger.info(
        f"Australian insurance rulebook created with {sum(len(rules) for rules in rulebook.rules.values())} rules")
    return rulebook


# ========== HELPER FUNCTIONS ==========

def _is_outside_coverage_period(claim: Dict[str, Any]) -> bool:
    """Check if incident is outside policy coverage period"""
    try:
        from datetime import datetime

        incident_date = claim.get('incident_date')
        policy_start = claim.get('policy_start_date')
        policy_end = claim.get('policy_end_date')

        if not all([incident_date, policy_start, policy_end]):
            return False

        # Convert strings to dates if needed
        if isinstance(incident_date, str):
            incident_date = datetime.fromisoformat(incident_date)
        if isinstance(policy_start, str):
            policy_start = datetime.fromisoformat(policy_start)
        if isinstance(policy_end, str):
            policy_end = datetime.fromisoformat(policy_end)

        return not (policy_start <= incident_date <= policy_end)
    except Exception:
        return False


def _has_high_risk_pattern(claim: Dict[str, Any]) -> bool:
    """Detect high-risk patterns in claim"""
    risk_indicators = 0

    # High claim-to-premium ratio
    if claim.get('claim_amount', 0) > claim.get('annual_premium', 1) * 5:
        risk_indicators += 1

    # New policy claim (within 30 days)
    if claim.get('days_since_policy_start', float('inf')) < 30:
        risk_indicators += 1

    # Frequent claimant
    if claim.get('previous_claims_count', 0) > 3:
        risk_indicators += 1

    # Round number claim amount (potential fabrication)
    claim_amount = claim.get('claim_amount', 0)
    if claim_amount > 0 and claim_amount % 1000 == 0:
        risk_indicators += 1

    return risk_indicators >= 2


def _identify_risk_factors(claim: Dict[str, Any]) -> list:
    """Identify specific risk factors present in claim"""
    factors = []

    if claim.get('claim_amount', 0) > claim.get('annual_premium', 1) * 5:
        factors.append('high_claim_to_premium_ratio')

    if claim.get('days_since_policy_start', float('inf')) < 30:
        factors.append('new_policy_claim')

    if claim.get('previous_claims_count', 0) > 3:
        factors.append('frequent_claimant')

    if claim.get('claim_amount', 0) % 1000 == 0:
        factors.append('round_number_amount')

    return factors


def _calculate_loyalty_score(claim: Dict[str, Any]) -> float:
    """Calculate customer loyalty score (0-1)"""
    tenure_years = claim.get('policy_tenure_years', 0)
    claims_count = claim.get('previous_claims_count', 0)
    customer_score = claim.get('customer_score', 500)

    # Base score from tenure (max 0.4)
    tenure_score = min(tenure_years / 10, 0.4)

    # Claims frequency penalty (max -0.2)
    claims_penalty = min(claims_count * 0.05, 0.2)

    # Customer score component (max 0.6)
    score_component = (customer_score - 500) / 500 * 0.6
    score_component = max(0, min(score_component, 0.6))

    loyalty_score = tenure_score - claims_penalty + score_component
    return max(0, min(loyalty_score, 1.0))


def _get_tenure_band(tenure_years: float) -> str:
    """Categorize customer tenure"""
    if tenure_years < 1:
        return 'new'
    elif tenure_years < 3:
        return 'establishing'
    elif tenure_years < 5:
        return 'established'
    elif tenure_years < 10:
        return 'loyal'
    else:
        return 'very_loyal'


def _assess_claim_frequency(claim: Dict[str, Any]) -> float:
    """Assess claim frequency risk (0-1, higher = more risk)"""
    claims_count = claim.get('previous_claims_count', 0)
    tenure_years = max(claim.get('policy_tenure_years', 1), 1)

    # Claims per year
    claims_per_year = claims_count / tenure_years

    if claims_per_year == 0:
        return 0.0
    elif claims_per_year < 0.5:
        return 0.2
    elif claims_per_year < 1:
        return 0.4
    elif claims_per_year < 2:
        return 0.6
    elif claims_per_year < 3:
        return 0.8
    else:
        return 1.0


def _assess_text_quality(claim: Dict[str, Any]) -> Dict[str, Any]:
    """Assess quality of claim description text"""
    text = claim.get('notetext_clean') or claim.get('claim_description', '')

    if not text or len(text.strip()) == 0:
        return {
            'text_quality_score': 0.0,
            'text_completeness': 'empty',
            'text_length_category': 'none'
        }

    text_length = len(text)
    word_count = len(text.split())

    # Quality score based on length and word count
    if word_count < 10:
        quality_score = 0.2
        completeness = 'very_brief'
    elif word_count < 30:
        quality_score = 0.4
        completeness = 'brief'
    elif word_count < 100:
        quality_score = 0.7
        completeness = 'adequate'
    elif word_count < 300:
        quality_score = 0.9
        completeness = 'detailed'
    else:
        quality_score = 0.95
        completeness = 'very_detailed'

    # Length category
    if text_length < 50:
        length_category = 'very_short'
    elif text_length < 150:
        length_category = 'short'
    elif text_length < 500:
        length_category = 'medium'
    else:
        length_category = 'long'

    return {
        'text_quality_score': quality_score,
        'text_completeness': completeness,
        'text_length_category': length_category,
        'word_count': word_count,
        'character_count': text_length
    }