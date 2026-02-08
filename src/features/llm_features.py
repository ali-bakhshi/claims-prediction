# enhanced_llm_features.py
import hashlib
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import pandas as pd
from langchain.schema import HumanMessage, SystemMessage

from .base import BaseFeatureExtractor

logger = logging.getLogger(__name__)


class LLMFeatureExtractor(BaseFeatureExtractor):
    """Enhanced LLM feature extractor specifically designed for Australian life insurance claims"""

    @property
    def llm_cache_only(self) -> bool:
        return getattr(self.config.features, 'llm_cache_only', False)

    def __init__(self, config, azure_authenticator=None):
        super().__init__(config)
        self.azure_authenticator = azure_authenticator
        self.client = None

        # Configuration
        self.text_column = getattr(config.features, 'text_column', 'notetext')
        self.enable_caching = getattr(config.features, 'llm_enable_caching', True)
        self.cache_dir = Path(getattr(config.features, 'llm_cache_dir', 'cache/llm_features'))
        self.max_retries = getattr(config.features, 'llm_max_retries', 2)
        self.retry_delay = getattr(config.features, 'llm_retry_delay', 1.0)
        self.batch_size = getattr(config.features, 'llm_batch_size', 10)

        # Rate limiting
        self.min_request_interval = 0.1
        self.last_request_time = 0

        # Enhanced feature definitions for Australian context
        self.feature_definitions = self._create_enhanced_feature_definitions()

        # Configure features to extract
        self.features_to_extract = self._configure_features()
        self.feature_names = [f'llm_{feature}' for feature in self.features_to_extract]

        # Initialize cache
        self._setup_cache()
        self.current_cache_context = None
        self.context_caches = {}

        # Australian insurance context data
        self._load_australian_context()

        logger.info(f"Enhanced LLM Feature Extractor initialized with {len(self.features_to_extract)} features")

    def _create_enhanced_feature_definitions(self) -> Dict[str, Dict]:
        """Create comprehensive feature definitions for Australian insurance claims"""
        return {
            # Core assessment features
            'claim_legitimacy_score': {
                'description': 'Overall legitimacy of the claim based on evidence and consistency (0=suspicious, 1=highly legitimate)',
                'type': 'float', 'range': [0, 1], 'default': 0.5
            },
            'evidence_quality_score': {
                'description': 'Quality of medical/objective evidence (0=poor/subjective only, 1=excellent objective evidence)',
                'type': 'float', 'range': [0, 1], 'default': 0.4
            },
            'functional_impact_score': {
                'description': 'Impact on ability to perform work functions (0=minimal impact, 1=complete inability)',
                'type': 'float', 'range': [0, 1], 'default': 0.3
            },

            # Policy and underwriting features - UPDATED
            'exclusion_risk_score': {
                'description': 'Risk that claim falls under policy exclusions mentioned in policy terms and UW notes (0=no exclusions apply, 1=clear exclusion applies)',
                'type': 'float', 'range': [0, 1], 'default': 0.1
            },
            'is_pre_existing_condition': {
                'description': 'Binary indicator if condition is identified as pre-existing in policy or UW records (0=not pre-existing, 1=pre-existing)',
                'type': 'float', 'range': [0, 1], 'default': 0.0
            },
            'pre_existing_condition_likelihood': {
                'description': 'Likelihood condition was pre-existing based on timeline and symptoms (0=clearly new condition, 1=likely pre-existing)',
                'type': 'float', 'range': [0, 1], 'default': 0.2
            },
            'is_injury_related_to_occupation': {
                'description': 'Binary indicator if injury is directly related to occupation based on risk scores (0=unrelated, 1=work-related)',
                'type': 'float', 'range': [0, 1], 'default': 0.0
            },
            'occupation_injury_causation_score': {
                'description': 'Strength of causal link between occupation and injury/condition considering occupation category and nature of work (0=unrelated, 1=clearly work-caused)',
                'type': 'float', 'range': [0, 1], 'default': 0.3
            },
            'occupation_risk_alignment': {
                'description': 'How well the injury aligns with known occupational risks for this job category (0=no alignment, 1=perfect alignment)',
                'type': 'float', 'range': [0, 1], 'default': 0.3
            },

            # Australian regulatory compliance
            'regulatory_compliance_score': {
                'description': 'Adherence to Australian insurance regulations and disclosure requirements (0=poor compliance, 1=full compliance)',
                'type': 'float', 'range': [0, 1], 'default': 0.7
            },
            'pre_existing_condition_risk': {
                'description': 'Risk that condition is pre-existing and not disclosed (0=no risk, 1=high risk)',
                'type': 'float', 'range': [0, 1], 'default': 0.2
            },
            'duty_of_disclosure_compliance': {
                'description': 'Compliance with duty of disclosure requirements (0=non-compliant, 1=fully compliant)',
                'type': 'float', 'range': [0, 1], 'default': 0.8
            },

            # Occupational analysis - ENHANCED
            'occupation_injury_match': {
                'description': 'How well the injury/condition matches occupational risks (0=no match, 1=perfect match)',
                'type': 'float', 'range': [0, 1], 'default': 0.5
            },
            'occupational_hazard_exposure': {
                'description': 'Level of exposure to hazards that could cause this injury in this occupation (0=no exposure, 1=high exposure)',
                'type': 'float', 'range': [0, 1], 'default': 0.3
            },
            'workplace_safety_factors': {
                'description': 'Assessment of workplace safety factors and training adequacy (0=poor safety, 1=excellent safety)',
                'type': 'float', 'range': [0, 1], 'default': 0.6
            },
            'rtw_feasibility_score': {
                'description': 'Feasibility of return to work considering occupation demands (0=unlikely, 1=highly feasible)',
                'type': 'float', 'range': [0, 1], 'default': 0.5
            },
            'alternative_work_suitability': {
                'description': 'Suitability for alternative work arrangements within occupation category (0=unsuitable, 1=highly suitable)',
                'type': 'float', 'range': [0, 1], 'default': 0.6
            },

            # Policy exclusions analysis - NEW
            'policy_exclusion_match': {
                'description': 'How closely the claim matches documented policy exclusions (0=no match, 1=exact match)',
                'type': 'float', 'range': [0, 1], 'default': 0.1
            },
            'exclusion_interpretation_risk': {
                'description': 'Risk of exclusion clause interpretation disputes (0=clear terms, 1=ambiguous terms)',
                'type': 'float', 'range': [0, 1], 'default': 0.3
            },
            'waiting_period_compliance': {
                'description': 'Compliance with policy waiting periods (0=non-compliant, 1=compliant)',
                'type': 'float', 'range': [0, 1], 'default': 0.8
            },

            # Fraud risk indicators
            'fraud_risk_score': {
                'description': 'Overall fraud risk assessment (0=low risk, 1=high fraud risk)',
                'type': 'float', 'range': [0, 1], 'default': 0.1
            },
            'inconsistency_score': {
                'description': 'Level of inconsistencies in the narrative (0=consistent, 1=highly inconsistent)',
                'type': 'float', 'range': [0, 1], 'default': 0.2
            },
            'coaching_indicators': {
                'description': 'Signs of professional coaching or rehearsed responses (0=natural, 1=heavily coached)',
                'type': 'float', 'range': [0, 1], 'default': 0.1
            },

            # Temporal and progression analysis
            'symptom_progression_consistency': {
                'description': 'Consistency of symptom progression over time (0=inconsistent, 1=highly consistent)',
                'type': 'float', 'range': [0, 1], 'default': 0.7
            },
            'treatment_compliance_score': {
                'description': 'Level of treatment compliance and engagement (0=non-compliant, 1=fully compliant)',
                'type': 'float', 'range': [0, 1], 'default': 0.6
            },
            'urgency_escalation_pattern': {
                'description': 'Pattern of urgency escalation (0=natural progression, 1=artificial escalation)',
                'type': 'float', 'range': [0, 1], 'default': 0.3
            },

            # Communication and stakeholder analysis
            'communication_quality_score': {
                'description': 'Quality and clarity of communication (0=poor, 1=excellent)',
                'type': 'float', 'range': [0, 1], 'default': 0.6
            },
            'stakeholder_involvement_complexity': {
                'description': 'Complexity of stakeholder involvement (lawyers, family, etc.) (0=simple, 1=highly complex)',
                'type': 'float', 'range': [0, 1], 'default': 0.3
            },
            'dispute_likelihood_score': {
                'description': 'Likelihood of claim leading to dispute (0=unlikely, 1=highly likely)',
                'type': 'float', 'range': [0, 1], 'default': 0.2
            },

            # Outcome prediction features
            'approval_likelihood_score': {
                'description': 'Likelihood of claim approval considering exclusions and pre-existing conditions (0=unlikely to approve, 1=highly likely to approve)',
                'type': 'float', 'range': [0, 1], 'default': 0.5
            },
            'settlement_probability': {
                'description': 'Probability of claim settling vs going to dispute (0=likely dispute, 1=likely settlement)',
                'type': 'float', 'range': [0, 1], 'default': 0.7
            },
            'cost_complexity_indicator': {
                'description': 'Expected cost complexity (0=standard cost, 1=high cost complexity)',
                'type': 'float', 'range': [0, 1], 'default': 0.3
            },

            # Australian healthcare system integration
            'healthcare_system_utilization': {
                'description': 'Appropriate utilization of Australian healthcare system (0=inappropriate, 1=optimal utilization)',
                'type': 'float', 'range': [0, 1], 'default': 0.6
            },
            'medicare_integration_score': {
                'description': 'Integration with Medicare and public health system (0=poor integration, 1=well integrated)',
                'type': 'float', 'range': [0, 1], 'default': 0.5
            }
        }

    def _load_australian_context(self):
        """Load Australian insurance and healthcare context"""
        self.australian_context = {
            'regulatory_terms': [
                'APRA', 'ASIC', 'AFCA', 'duty of utmost good faith', 'unfair contract terms',
                'Life Insurance Code of Practice', 'General Insurance Code of Practice',
                'privacy act', 'corporations act'
            ],
            'healthcare_terms': [
                'Medicare', 'PBS', 'pharmaceutical benefits scheme', 'bulk billing',
                'health care card', 'pensioner concession card', 'safety net',
                'GP', 'general practitioner', 'specialist', 'allied health'
            ],
            'compensation_schemes': [
                'WorkCover', 'WorkSafe', 'workers compensation', 'TAC',
                'transport accident commission', 'CTP', 'compulsory third party',
                'Comcare', 'DVA', 'veterans affairs'
            ],
            'medical_coding': [
                'ICD-10-AM', 'SNOMED', 'ICPC-2', 'DSM-5', 'MBS item', 'procedure code'
            ],
            'occupation_categories': {
                'sedentary': ['office', 'clerical', 'administration', 'analyst', 'consultant'],
                'light': ['retail', 'teaching', 'healthcare', 'customer service'],
                'medium': ['nursing', 'police', 'firefighter', 'trades supervision'],
                'heavy': ['construction', 'manufacturing', 'agriculture', 'mining'],
                'very_heavy': ['heavy construction', 'mining operations', 'steel work']
            },
            'claim_types': {
                'mental': ['depression', 'anxiety', 'PTSD', 'stress', 'burnout'],
                'musculoskeletal': ['back injury', 'neck injury', 'joint problems', 'repetitive strain'],
                'cancer': ['malignant', 'benign', 'metastasis', 'chemotherapy', 'radiation'],
                'cardiovascular': ['heart attack', 'stroke', 'cardiac', 'hypertension'],
                'neurological': ['multiple sclerosis', 'epilepsy', 'brain injury', 'spinal cord']
            },
            'common_exclusions': [
                'suicide', 'self-inflicted', 'war', 'terrorism', 'nuclear', 'criminal activity',
                'dangerous sports', 'racing', 'aviation', 'professional sport', 'substance abuse',
                'pre-existing condition', 'waiting period', 'non-disclosure'
            ],
            'occupation_risk_factors': {
                'sedentary': ['repetitive strain', 'eye strain', 'postural problems', 'stress', 'carpal tunnel'],
                'light': ['standing fatigue', 'customer stress', 'minor lifting injuries', 'retail back strain'],
                'medium': ['back injury', 'joint problems', 'shift work disorders', 'supervision stress'],
                'heavy': ['major back injury', 'crushing injuries', 'heat exhaustion', 'machinery accidents'],
                'very_heavy': ['severe trauma', 'spinal injuries', 'respiratory issues', 'catastrophic accidents']
            }
        }

    def _create_claim_specific_system_prompt(self, claim_type: str = None, occupation_category: str = None) -> str:
        """Create system prompt tailored to claim type and occupation - UPDATED"""
        base_prompt = """You are an expert Australian life insurance claims assessor with deep knowledge of:
- Australian regulatory framework (APRA, ASIC, AFCA guidelines)
- Life Insurance Code of Practice requirements
- Australian healthcare system (Medicare, PBS, specialist referral pathways)
- Occupational health and safety standards
- Workers compensation integration
- Duty of disclosure requirements under Australian insurance law

CRITICAL ASSESSMENT AREAS:

1. POLICY EXCLUSIONS ANALYSIS:
   - Identify any policy exclusions explicitly mentioned in policy terms and conditions
   - Look for underwriting (UW) notes that specify exclusions, loadings, or special conditions
   - Assess if current claim falls under any documented exclusions (suicide, self-inflicted, war, dangerous sports, etc.)
   - Consider standard life insurance exclusions and waiting periods
   - Evaluate exclusion_risk_score based on how closely claim matches documented exclusions
   - Assess policy_exclusion_match for direct alignment with specific exclusion clauses

2. PRE-EXISTING CONDITION EVALUATION:
   - Set is_pre_existing_condition to 1.0 if condition is explicitly mentioned in policy or UW records as pre-existing
   - Analyze timeline of condition onset vs policy commencement date
   - Look for mentions of symptoms, treatment, or diagnosis before policy start
   - Assess medical history references and prior consultations in UW notes
   - Evaluate disclosure compliance during underwriting process
   - Consider reasonable person test - would symptoms have been obvious to disclose?
   - Score pre_existing_condition_likelihood based on timeline analysis even if not documented

3. OCCUPATIONAL CAUSATION ASSESSMENT:
   - Set is_injury_related_to_occupation to 1.0 if there's clear causal relationship with occupation
   - Match injury/condition to occupation-specific risk factors and hazards
   - Evaluate workplace factors, hazards, and exposures mentioned
   - Assess if condition is consistent with job demands and physical/mental requirements
   - Consider occupation category (sedentary/light/medium/heavy/very_heavy) and typical risks
   - Determine occupation_injury_causation_score based on strength of causal relationship
   - Assess occupational_hazard_exposure and workplace_safety_factors
   - Score occupation_risk_alignment based on how well injury matches known occupational risks

4. REGULATORY COMPLIANCE: Assess adherence to Australian insurance regulations
5. EVIDENCE QUALITY: Evaluate medical evidence hierarchy (specialist > GP > self-reported)
6. FUNCTIONAL IMPACT: Assess work capacity impact using Australian occupational standards
7. FRAUD INDICATORS: Detect inconsistencies, coaching, or suspicious patterns
8. OUTCOME PREDICTION: Predict likely claim trajectory considering exclusions and pre-existing conditions

"""

        # Add claim-type specific guidance
        if claim_type:
            type_specific = self._get_claim_type_guidance(claim_type)
            claim_type_str = str(claim_type).upper() if claim_type else "UNKNOWN"
            base_prompt += f"\nCLAIM TYPE SPECIFIC GUIDANCE ({claim_type_str}):\n{type_specific}\n"

        # Add occupation-specific guidance
        if occupation_category:
            occ_specific = self._get_occupation_guidance(occupation_category)
            occupation_str = str(occupation_category).upper() if occupation_category else "UNKNOWN"
            base_prompt += f"\nOCCUPATION SPECIFIC GUIDANCE ({occupation_str}):\n{occ_specific}\n"

        # Add feature descriptions
        feature_descriptions = []
        for feature in self.features_to_extract:
            info = self.feature_definitions[feature]
            range_info = f"Range: {info['range'][0]}-{info['range'][1]}"
            feature_descriptions.append(f"- {feature}: {info['description']} ({range_info})")

        base_prompt += f"""
FEATURES TO EXTRACT:
{chr(10).join(feature_descriptions)}

RESPONSE FORMAT:
Return ONLY a valid JSON object with exact feature names and numerical values.
All values must be within specified ranges and reflect Australian insurance practices.

SCORING GUIDELINES:
- exclusion_risk_score: High (0.8-1.0) if claim clearly matches documented exclusions, Medium (0.4-0.7) if potential exclusions, Low (0.0-0.3) if no exclusions apply
- is_pre_existing_condition: 1.0 if explicitly documented in policy/UW as pre-existing, 0.0 otherwise
- pre_existing_condition_likelihood: High (0.8-1.0) if timeline suggests pre-existing, Medium (0.4-0.7) if uncertain, Low (0.0-0.3) if clearly new
- is_injury_related_to_occupation: 1.0 if clear occupational causation, 0.0 if unrelated
- occupation_injury_causation_score: High (0.8-1.0) if work clearly caused condition, Medium (0.4-0.7) if work contributed, Low (0.0-0.3) if unrelated
- occupation_risk_alignment: How well injury matches typical risks for this occupation category
- approval_likelihood_score: Consider impact of exclusions and pre-existing conditions on approval likelihood

EXAMPLE OUTPUT:
{{"claim_legitimacy_score": 0.7, "exclusion_risk_score": 0.2, "is_pre_existing_condition": 0.0, "pre_existing_condition_likelihood": 0.3, 
 "is_injury_related_to_occupation": 1.0, "occupation_injury_causation_score": 0.8, "occupation_risk_alignment": 0.7,
 "evidence_quality_score": 0.6, "fraud_risk_score": 0.2, "approval_likelihood_score": 0.8}}"""

        return base_prompt

    def _get_claim_type_guidance(self, claim_type: str) -> str:
        """Get claim-type specific assessment guidance - UPDATED"""
        # Ensure claim_type is a string and handle None/NaN values
        if not claim_type or pd.isna(claim_type):
            return "Apply general medical assessment principles with focus on exclusions and occupational factors"

        claim_type_str = str(claim_type).strip().lower()

        guidance = {
            'mental': """
- EXCLUSIONS: Check for mental health exclusions, suicide clauses, substance abuse exclusions, waiting periods for mental health
- PRE-EXISTING: Look for prior mental health treatment, medication history, previous episodes, family history in UW notes
- OCCUPATIONAL LINK: Assess workplace stress, bullying, unrealistic demands, role conflicts, toxic work environment
- Key indicators: Work-related triggers, progressive deterioration, treatment timeline, occupational stressors
- Risk factors: High-stress occupations (emergency services, healthcare), shift work, management roles
- Consider: Fitness for duty, cognitive capacity, interpersonal function impact, NDIS integration for severe conditions
- Australian context: Beyond Blue referrals, EAP usage, mental health plans""",

            'cancer': """
- EXCLUSIONS: Check for cancer-specific exclusions, screening non-compliance exclusions, genetic condition exclusions
- PRE-EXISTING: Analyze symptoms timeline, family history in UW, previous screenings, early warning signs, genetic testing
- OCCUPATIONAL LINK: Assess carcinogenic exposures (asbestos, chemicals, radiation), shift work impacts, environmental hazards
- Key indicators: Staging consistency, treatment response, prognosis alignment with occupation-specific cancer risks
- Risk factors: Mining (mesothelioma), healthcare (radiation), agriculture (pesticides), manufacturing (chemicals)
- Consider: Specialist pathway compliance, oncologist reports, treatment delays, second opinions""",

            'musculoskeletal': """
- EXCLUSIONS: Check for sports/recreation exclusions, pre-existing back condition exclusions, repetitive strain exclusions
- PRE-EXISTING: Look for prior injuries to same area in UW notes, degenerative changes, previous treatment episodes
- OCCUPATIONAL LINK: Assess manual handling, ergonomics, workplace hazards, physical demands specific to occupation category
- Key indicators: Mechanism of injury alignment with job tasks, objective findings vs symptoms
- Risk factors: Heavy lifting (construction, nursing), repetitive motions (manufacturing), prolonged sitting (office work)
- Consider: WorkCover involvement, return-to-work plans, workplace modifications""",

            'cardiovascular': """
- EXCLUSIONS: Check for lifestyle-related exclusions, non-disclosure of risk factors, family history exclusions
- PRE-EXISTING: Analyze risk factor history in UW notes, family history, previous cardiac events, medication history
- OCCUPATIONAL LINK: Assess work stress levels, shift patterns, physical demands, emergency response requirements
- Key indicators: Risk factor management, medication compliance, lifestyle modifications, occupational stress factors
- Risk factors: High-stress roles (emergency services, management), shift work, physical demanding jobs
- Consider: Cardiac rehabilitation, fitness for duty, emergency protocols""",

            'injury': """
- EXCLUSIONS: Check for activity-based exclusions, sports exclusions, intoxication clauses, dangerous activity exclusions
- PRE-EXISTING: Look for vulnerability factors in UW, previous injuries to same area, degenerative conditions
- OCCUPATIONAL LINK: Assess workplace safety standards, hazard exposure, training adequacy, equipment issues
- Key indicators: Mechanism consistency with job tasks, witness accounts, immediate treatment sought
- Risk factors: Vary by occupation - machinery (manufacturing), falls (construction), violence (security)
- Consider: WorkCover overlap, safety investigations, return-to-work feasibility"""
        }

        # Try exact match first, then partial matches
        if claim_type_str in guidance:
            return guidance[claim_type_str]

        # Check for partial matches
        for key in guidance.keys():
            if key in claim_type_str or claim_type_str in key:
                return guidance[key]

        return "Apply general medical assessment principles with focus on exclusions and occupational factors"

    def _get_occupation_guidance(self, occupation_category: str) -> str:
        """Get occupation-specific assessment guidance - UPDATED"""
        # Ensure occupation_category is a string and handle None/NaN values
        if not occupation_category or pd.isna(occupation_category):
            return "Apply standard occupational assessment with focus on risk alignment"

        occupation_str = str(occupation_category).strip().lower()

        guidance = {
            'sedentary': """
- TYPICAL EXCLUSIONS: Minimal physical exclusions, focus on mental health waiting periods, repetitive strain conditions
- INJURY PATTERNS: Carpal tunnel, neck strain, eye problems, stress-related conditions, postural issues, mental health
- CAUSATION FACTORS: Computer work duration, workstation ergonomics, deadline pressures, cognitive overload
- PRE-EXISTING INDICATORS: Prior desk job injuries, existing postural problems, vision issues, stress history
- OCCUPATIONAL RISKS: Low physical injury risk, higher mental health and repetitive strain risks
- Assessment focus: Cognitive capacity, concentration ability, stress tolerance, ergonomic factors
- is_injury_related_to_occupation: High for RSI, mental health from work stress; Low for major physical injuries""",

            'light': """
- TYPICAL EXCLUSIONS: Limited physical exclusions, customer interaction stress, minor lifting restrictions
- INJURY PATTERNS: Standing injuries, customer service stress, minor lifting strains, retail fatigue
- CAUSATION FACTORS: Customer interactions, standing duration, light physical tasks, service pressure
- PRE-EXISTING INDICATORS: Previous service industry injuries, stress conditions, minor physical issues
- OCCUPATIONAL RISKS: Moderate for standing-related issues, customer stress, minor physical injuries
- Assessment focus: Interpersonal capacity, service delivery ability, light physical tolerance
- is_injury_related_to_occupation: Moderate for standing/stress injuries; Low for major trauma""",

            'medium': """
- TYPICAL EXCLUSIONS: Some physical activity exclusions, moderate lifting limitations, shift work considerations
- INJURY PATTERNS: Back injuries, joint problems, stress fractures, occupational overuse, shift work disorders
- CAUSATION FACTORS: Moderate lifting, equipment use, shift work patterns, supervision responsibilities
- PRE-EXISTING INDICATORS: Previous physical injuries, joint problems, fitness levels, shift work intolerance
- OCCUPATIONAL RISKS: High for back/joint injuries, moderate for work-related stress, equipment injuries
- Assessment focus: Physical capacity, supervision ability, equipment operation safety
- is_injury_related_to_occupation: High for back/joint injuries; Moderate for stress-related conditions""",

            'heavy': """
- TYPICAL EXCLUSIONS: Significant physical exclusions, manual handling restrictions, hazardous environment clauses
- INJURY PATTERNS: Major back injuries, joint damage, crush injuries, repetitive strain, heat stress, respiratory issues
- CAUSATION FACTORS: Heavy lifting, machinery operation, environmental hazards, extreme physical demands
- PRE-EXISTING INDICATORS: Previous manual handling injuries, joint degeneration, fitness concerns, respiratory issues
- OCCUPATIONAL RISKS: Very high for major physical injuries, machinery accidents, environmental exposure
- Assessment focus: Physical strength, safety awareness, hazard tolerance, emergency response capacity
- is_injury_related_to_occupation: Very high for physical injuries; High for work-related conditions""",

            'very_heavy': """
- TYPICAL EXCLUSIONS: Extensive physical exclusions, high-risk activity limitations, hazardous work environment clauses
- INJURY PATTERNS: Severe trauma, spinal injuries, crush injuries, heat exhaustion, respiratory issues, catastrophic accidents
- CAUSATION FACTORS: Extreme physical demands, dangerous equipment, harsh environments, emergency situations
- PRE-EXISTING INDICATORS: Previous major injuries, physical limitations, medical restrictions, fitness concerns
- OCCUPATIONAL RISKS: Extremely high for severe trauma, catastrophic injuries, long-term health impacts
- Assessment focus: Extreme physical capacity, safety in high-risk environments, emergency response capability
- is_injury_related_to_occupation: Extremely high for most injuries; High probability of work causation"""
        }

        # Try exact match first, then partial matches
        if occupation_str in guidance:
            return guidance[occupation_str]

        # Check for partial matches or common variations
        for key in guidance.keys():
            if key in occupation_str or occupation_str in key:
                return guidance[key]

        return "Apply standard occupational assessment with focus on risk alignment"

    def _get_context_aware_default(self, feature_name: str, claim_context: Dict = None) -> float:
        """Get context-aware default values - UPDATED"""
        base_default = self.feature_definitions[feature_name]['default']

        if not claim_context:
            return base_default

        # Safely extract and convert context values to strings
        claim_type = str(claim_context.get('claim_type', '')).strip().lower() if claim_context.get(
            'claim_type') and not pd.isna(claim_context.get('claim_type')) else ''
        occupation_category = str(claim_context.get('occupation_category', '')).strip().lower() if claim_context.get(
            'occupation_category') and not pd.isna(claim_context.get('occupation_category')) else ''
        age = claim_context.get('age', 0)
        policy_duration = claim_context.get('policy_duration', 0)

        adjustments = {
            'exclusion_risk_score': {
                'mental': 0.25,  # Higher baseline for mental health exclusions
                'injury': 0.20,  # Sports/activity exclusions common
                'cancer': 0.10,  # Some genetic/screening exclusions
                'cardiovascular': 0.15  # Lifestyle exclusions possible
            },
            'is_pre_existing_condition': {
                # Binary - should be 0 unless explicitly documented
                'default': 0.0
            },
            'pre_existing_condition_likelihood': {
                'mental': 0.35,  # Often has prodromal symptoms
                'musculoskeletal': 0.40,  # Degenerative conditions common
                'cancer': 0.15,  # Usually clear onset
                'cardiovascular': 0.45  # Risk factors often pre-existing
            },
            'is_injury_related_to_occupation': {
                'default': 0.0  # Binary - should be 0 unless clear causation
            },
            'occupation_injury_causation_score': {
                'heavy': 0.6,  # Higher baseline for physical jobs
                'very_heavy': 0.7,  # Very high for dangerous jobs
                'medium': 0.4,
                'light': 0.2,
                'sedentary': 0.1  # Lower for desk jobs
            },
            'occupation_risk_alignment': {
                'heavy': 0.5,  # Physical injuries common
                'very_heavy': 0.6,  # High risk alignment
                'medium': 0.4,
                'light': 0.3,
                'sedentary': 0.2  # Lower risk alignment
            },
            'policy_exclusion_match': {
                'mental': 0.15,  # Mental health exclusions common
                'injury': 0.20,  # Activity exclusions
                'cancer': 0.05,  # Fewer exclusions
                'cardiovascular': 0.10
            },
            'fraud_risk_score': {
                'mental': 0.15,  # Slightly higher baseline for mental health claims
                'musculoskeletal': 0.12,
                'cancer': 0.05,  # Lower baseline for cancer claims
                'injury': 0.10
            },
            'evidence_quality_score': {
                'cancer': 0.6,  # Generally better documented
                'mental': 0.3,  # Often subjective
                'cardiovascular': 0.5,
                'musculoskeletal': 0.4
            },
            'rtw_feasibility_score': {
                'sedentary': 0.7,  # Higher feasibility for desk jobs
                'light': 0.6,
                'medium': 0.5,
                'heavy': 0.3,  # Lower for physical jobs
                'very_heavy': 0.2
            }
        }

        # Apply occupation-specific adjustments
        if feature_name in adjustments:
            feature_adjustments = adjustments[feature_name]

            # Check for occupation-specific adjustments first
            if occupation_category and occupation_category in feature_adjustments:
                return feature_adjustments[occupation_category]

            # Then check for claim-type adjustments
            if claim_type and claim_type in feature_adjustments:
                return feature_adjustments[claim_type]

            # Check for default in adjustments
            if 'default' in feature_adjustments:
                return feature_adjustments['default']

        return base_default

    def _apply_context_adjustments(self, feature_name: str, value: float, claim_context: Dict = None) -> float:
        """Apply context-specific adjustments to feature values - UPDATED"""
        if not claim_context:
            return value

        # Safely extract and convert context values
        age = claim_context.get('age', 0) if claim_context.get('age') and not pd.isna(claim_context.get('age')) else 0
        policy_duration = claim_context.get('policy_duration', 0) if claim_context.get(
            'policy_duration') and not pd.isna(claim_context.get('policy_duration')) else 0

        # Convert to strings safely
        claim_type = str(claim_context.get('claim_type', '')).strip().lower() if claim_context.get(
            'claim_type') and not pd.isna(claim_context.get('claim_type')) else ''
        occupation_category = str(claim_context.get('occupation_category', '')).strip().lower() if claim_context.get(
            'occupation_category') and not pd.isna(claim_context.get('occupation_category')) else ''

        # Convert age and policy_duration to floats safely
        try:
            age = float(age) if age else 0
        except (ValueError, TypeError):
            age = 0

        try:
            policy_duration = float(policy_duration) if policy_duration else 0
        except (ValueError, TypeError):
            policy_duration = 0

        # Adjust exclusion risk based on policy duration
        if feature_name == 'exclusion_risk_score' and policy_duration < 1:
            # Increase exclusion risk for claims within first year (waiting periods)
            value = min(1.0, value * 1.4)

        # Adjust pre-existing condition likelihood based on policy duration
        if feature_name == 'pre_existing_condition_likelihood' and policy_duration < 2:
            # Higher risk of pre-existing conditions in early claims
            value = min(1.0, value * 1.3)

        # Adjust occupational causation based on occupation category
        if feature_name == 'occupation_injury_causation_score' and occupation_category:
            occupation_multipliers = {
                'very_heavy': 1.3,
                'heavy': 1.2,
                'medium': 1.0,
                'light': 0.9,
                'sedentary': 0.8
            }
            multiplier = occupation_multipliers.get(occupation_category, 1.0)
            value = min(1.0, value * multiplier)

        # Adjust approval likelihood based on exclusions and pre-existing conditions
        if feature_name == 'approval_likelihood_score':
            # Get exclusion and pre-existing scores if available in context
            exclusion_risk = claim_context.get('exclusion_risk_score', 0.1)
            pre_existing_risk = claim_context.get('pre_existing_condition_likelihood', 0.2)

            try:
                exclusion_risk = float(exclusion_risk) if exclusion_risk and not pd.isna(exclusion_risk) else 0.1
                pre_existing_risk = float(pre_existing_risk) if pre_existing_risk and not pd.isna(
                    pre_existing_risk) else 0.2
            except (ValueError, TypeError):
                exclusion_risk = 0.1
                pre_existing_risk = 0.2

            # Reduce approval likelihood if high exclusion or pre-existing risk
            reduction_factor = 1.0 - (exclusion_risk * 0.3 + pre_existing_risk * 0.2)
            value = max(0.0, value * reduction_factor)

        # Adjust fraud risk based on age and policy duration combination
        if feature_name == 'fraud_risk_score':
            if age > 60 and policy_duration < 1:
                # Higher fraud risk for older claimants with new policies
                value = min(1.0, value * 1.2)
            elif age < 30 and 'mental' in claim_type:
                # Slightly lower fraud risk for young mental health claims
                value = max(0.0, value * 0.9)

        return value

    def _extract_claim_context(self, df: pd.DataFrame, index: int) -> Dict:
        """Extract claim context from structured data - ENHANCED"""
        context = {}

        try:
            # Claim type extraction
            if 'primarynatureofclaim' in df.columns:
                context['claim_type'] = df.iloc[index]['primarynatureofclaim']
            elif 'claimcause' in df.columns:
                context['claim_type'] = df.iloc[index]['claimcause']
            elif 'claim_type' in df.columns:
                context['claim_type'] = df.iloc[index]['claim_type']

            # Occupation information
            if 'occupationdescription' in df.columns:
                context['occupation'] = df.iloc[index]['occupationdescription']
            elif 'occupation' in df.columns:
                context['occupation'] = df.iloc[index]['occupation']

            if 'occupationcategory' in df.columns:
                context['occupation_category'] = df.iloc[index]['occupationcategory']
            elif 'occupation_category' in df.columns:
                context['occupation_category'] = df.iloc[index]['occupation_category']

            # Age calculation
            if 'insuredbirthdate' in df.columns and 'ClaimCreatedDate' in df.columns:
                try:
                    birth_date = pd.to_datetime(df.iloc[index]['insuredbirthdate'])
                    claim_date = pd.to_datetime(df.iloc[index]['ClaimCreatedDate'])
                    context['age'] = (claim_date - birth_date).days // 365
                except:
                    pass
            elif 'age' in df.columns:
                context['age'] = df.iloc[index]['age']

            # Policy duration calculation
            if 'policystartdate' in df.columns and 'ClaimCreatedDate' in df.columns:
                try:
                    policy_start = pd.to_datetime(df.iloc[index]['policystartdate'])
                    claim_date = pd.to_datetime(df.iloc[index]['ClaimCreatedDate'])
                    context['policy_duration'] = (claim_date - policy_start).days / 365.25
                except:
                    pass
            elif 'policy_duration' in df.columns:
                context['policy_duration'] = df.iloc[index]['policy_duration']

            # Policy exclusions information
            exclusion_columns = ['policy_exclusions', 'exclusions', 'uw_exclusions', 'underwriting_exclusions']
            for col in exclusion_columns:
                if col in df.columns and pd.notna(df.iloc[index][col]):
                    context['policy_exclusions'] = str(df.iloc[index][col])
                    break

            # Pre-existing condition flags
            preexisting_columns = ['pre_existing', 'preexisting_condition', 'uw_preexisting', 'medical_history']
            for col in preexisting_columns:
                if col in df.columns and pd.notna(df.iloc[index][col]):
                    context['pre_existing_notes'] = str(df.iloc[index][col])
                    break

            # Underwriting notes
            uw_columns = ['uw_notes', 'underwriting_notes', 'medical_underwriting', 'underwriter_comments']
            for col in uw_columns:
                if col in df.columns and pd.notna(df.iloc[index][col]):
                    context['uw_notes'] = str(df.iloc[index][col])
                    break

        except Exception as e:
            logger.debug(f"Error extracting claim context: {e}")

        return context

    def _create_enhanced_user_prompt(self, text: str, claim_context: Dict = None) -> str:
        """Create enhanced user prompt with claim context - UPDATED"""
        if not text or pd.isna(text):
            text = "No content provided"

        clean_text = re.sub(r'\s+', ' ', str(text).strip())
        if len(clean_text) > 2000:
            clean_text = clean_text[:2000] + "..."

        prompt = f"""Analyze this Australian life insurance claim communication and extract the requested features:
    
    CLAIM COMMUNICATION:
    "{clean_text}"
    """

        # Add context if available
        if claim_context:
            context_info = []
            if claim_context.get('claim_type'):
                context_info.append(f"Claim Type: {claim_context['claim_type']}")
            if claim_context.get('occupation'):
                context_info.append(f"Occupation: {claim_context['occupation']}")
            if claim_context.get('occupation_category'):
                context_info.append(f"Occupation Category: {claim_context['occupation_category']}")
            if claim_context.get('age'):
                context_info.append(f"Age: {claim_context['age']}")
            if claim_context.get('policy_duration'):
                context_info.append(f"Policy Duration: {claim_context['policy_duration']:.1f} years")

            if context_info:
                prompt += f"""
    ADDITIONAL CONTEXT:
    {' | '.join(context_info)}
    """

            # Add policy-specific information
            policy_info = []
            if claim_context.get('policy_exclusions'):
                policy_info.append(f"Policy Exclusions: {claim_context['policy_exclusions']}")
            if claim_context.get('pre_existing_notes'):
                policy_info.append(f"Pre-existing Conditions: {claim_context['pre_existing_notes']}")
            if claim_context.get('uw_notes'):
                policy_info.append(f"Underwriting Notes: {claim_context['uw_notes']}")

            if policy_info:
                prompt += f"""
    POLICY & UNDERWRITING INFORMATION:
    {chr(10).join(policy_info)}
    """

        prompt += """
    ASSESSMENT REQUIREMENTS:
    - Apply Australian insurance law and regulatory standards
    - Consider Australian healthcare system pathways
    - Evaluate evidence quality using Australian medical standards
    - Assess fraud risk using local industry patterns
    - Predict outcomes based on Australian case precedents
    - Carefully assess exclusions, pre-existing conditions, and occupational causation
    - Set binary indicators (is_pre_existing_condition, is_injury_related_to_occupation) based on clear evidence
    
    Return only the JSON object with numerical assessments."""

        return prompt

    def _configure_features(self) -> List[str]:
        """Configure which enhanced features to extract based on config - UPDATED"""
        try:
            llm_features_config = getattr(self.config.features, 'enhanced_llm_features', None)

            if llm_features_config is None:
                # Default to most important features including new ones
                return [
                    'claim_legitimacy_score', 'evidence_quality_score', 'functional_impact_score',
                    'exclusion_risk_score', 'is_pre_existing_condition', 'pre_existing_condition_likelihood',
                    'is_injury_related_to_occupation', 'occupation_injury_causation_score', 'occupation_risk_alignment',
                    'policy_exclusion_match', 'fraud_risk_score', 'approval_likelihood_score',
                    'regulatory_compliance_score', 'rtw_feasibility_score', 'treatment_compliance_score',
                    'occupational_hazard_exposure', 'workplace_safety_factors'
                ]
            elif isinstance(llm_features_config, list):
                valid_features = [f for f in llm_features_config if f in self.feature_definitions]
                if not valid_features:
                    logger.warning("No valid enhanced features, using default set")
                    return list(self.feature_definitions.keys())[:15]  # First 15 as default
                return valid_features
            else:
                return list(self.feature_definitions.keys())
        except Exception as e:
            logger.warning(f"Error configuring enhanced features: {e}, using default set")
            return list(self.feature_definitions.keys())[:12]

    def get_feature_importance_info(self) -> Dict[str, Any]:
        """Get information about feature importance and categories - UPDATED"""
        categories = {
            'policy_compliance': [
                'exclusion_risk_score', 'is_pre_existing_condition', 'policy_exclusion_match',
                'waiting_period_compliance', 'exclusion_interpretation_risk'
            ],
            'regulatory_compliance': [
                'regulatory_compliance_score', 'duty_of_disclosure_compliance',
                'pre_existing_condition_risk'
            ],
            'occupational_analysis': [
                'is_injury_related_to_occupation', 'occupation_injury_causation_score',
                'occupation_risk_alignment', 'occupational_hazard_exposure', 'workplace_safety_factors'
            ],
            'evidence_assessment': [
                'evidence_quality_score', 'claim_legitimacy_score',
                'healthcare_system_utilization', 'medicare_integration_score'
            ],
            'fraud_detection': [
                'fraud_risk_score', 'inconsistency_score', 'coaching_indicators'
            ],
            'functional_capacity': [
                'functional_impact_score', 'rtw_feasibility_score',
                'alternative_work_suitability', 'occupation_injury_match'
            ],
            'outcome_prediction': [
                'approval_likelihood_score', 'settlement_probability',
                'cost_complexity_indicator', 'dispute_likelihood_score'
            ],
            'temporal_analysis': [
                'symptom_progression_consistency', 'treatment_compliance_score',
                'urgency_escalation_pattern', 'pre_existing_condition_likelihood'
            ],
            'communication_analysis': [
                'communication_quality_score', 'stakeholder_involvement_complexity'
            ]
        }

        return {
            'total_features': len(self.features_to_extract),
            'categories': categories,
            'australian_specific': True,
            'context_aware': True,
            'regulatory_compliant': True,
            'exclusion_aware': True,
            'occupation_focused': True,
            'binary_indicators': ['is_pre_existing_condition', 'is_injury_related_to_occupation'],
            'key_risk_factors': [
                'exclusion_risk_score', 'pre_existing_condition_likelihood',
                'occupation_injury_causation_score', 'fraud_risk_score'
            ]
        }

    # Continue with remaining methods unchanged from original implementation
    def transform(self, df: pd.DataFrame, split_type: str = None, cache_context: str = None) -> pd.DataFrame:
        """Enhanced transform with context-aware processing"""
        if not self.is_fitted:
            raise ValueError("EnhancedLLMFeatureExtractor must be fitted first")

        if df.empty:
            return self._create_empty_features_df(0)

        if self.text_column not in df.columns:
            logger.warning(f"Text column '{self.text_column}' not found, returning default features")
            return self._create_empty_features_df(len(df))

        self.current_cache_context = cache_context

        if split_type == 'train' and getattr(self.config.features, 'skip_llm_on_train', False):
            logger.info("Skipping enhanced LLM processing for training split")
            return self._create_empty_features_df(len(df))

        texts = df[self.text_column].fillna('').astype(str).tolist()

        logger.info(f"Processing {len(texts)} texts with enhanced LLM features")
        if cache_context:
            logger.info(f"Using cache context: {cache_context}")

        # Check cache hit rate
        if self.enable_caching:
            active_cache = self._get_active_cache(cache_context)
            cache_hits = 0
            for i, text in enumerate(texts):
                claim_context = self._extract_claim_context(df, i)
                context_str = json.dumps(claim_context, sort_keys=True)
                cache_key = self._get_enhanced_cache_key(text, context_str, cache_context)
                if cache_key in active_cache:
                    cache_hits += 1
            logger.info(f"Enhanced cache hits: {cache_hits}/{len(texts)} ({cache_hits / len(texts) * 100:.1f}%)")

        start_time = time.time()

        try:
            all_results = []
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i:i + self.batch_size]
                batch_results = []

                for j, text in enumerate(batch_texts):
                    claim_context = self._extract_claim_context(df, i + j)
                    result = self._process_single_text_enhanced(text, claim_context, cache_context)
                    batch_results.append(result)

                all_results.extend(batch_results)

                # Save caches periodically
                if self.enable_caching and (i + len(batch_texts)) % 20 == 0:
                    self._save_all_caches()

                # Progress logging
                if (i + len(batch_texts)) % 50 == 0 or (i + len(batch_texts)) == len(texts):
                    elapsed = time.time() - start_time
                    rate = (i + len(batch_texts)) / elapsed if elapsed > 0 else 0
                    logger.info(f"Enhanced processing: {i + len(batch_texts)}/{len(texts)} texts ({rate:.1f}/sec)")

            # Final cache save
            if self.enable_caching:
                self._save_all_caches(force=True)

            elapsed_time = time.time() - start_time
            logger.info(f"Enhanced LLM processing completed in {elapsed_time:.1f}s")

            return self._results_to_dataframe(all_results, len(df))

        except Exception as e:
            logger.error(f"Enhanced LLM feature extraction failed: {e}")
            if self.enable_caching:
                try:
                    self._save_all_caches(force=True)
                except:
                    pass
            return self._create_empty_features_df(len(df))

    def _process_single_text_enhanced(self, text: str, claim_context: Dict = None, cache_context: str = None) -> Dict[
        str, Any]:
        """Enhanced processing with claim-specific analysis"""
        if not text or pd.isna(text) or str(text).strip() == "":
            return self._get_default_features()

        # Enhanced cache key including context
        context_str = json.dumps(claim_context or {}, sort_keys=True)
        cache_key = self._get_enhanced_cache_key(text, context_str, cache_context)
        active_cache = self._get_active_cache(cache_context)

        if self.enable_caching and cache_key in active_cache:
            return active_cache[cache_key]

        if self.llm_cache_only:
            logger.info("LLM cache-only mode: returning default features for cache miss")
            result = self._get_default_features()
            if self.enable_caching:
                active_cache[cache_key] = result
            return result

        if not self.azure_authenticator:
            logger.debug("No Azure authenticator, using defaults")
            result = self._get_default_features()
            if self.enable_caching:
                active_cache[cache_key] = result
            return result

        # Enhanced processing with retries
        for attempt in range(self.max_retries + 1):
            try:
                if self.client is None:
                    self.client = self.azure_authenticator.get_openai_client()

                self._rate_limit()

                # Create context-aware prompts
                claim_type = claim_context.get('claim_type') if claim_context else None
                occupation_category = claim_context.get('occupation_category') if claim_context else None

                system_message = SystemMessage(content=self._create_claim_specific_system_prompt(
                    claim_type, occupation_category))
                user_message = HumanMessage(content=self._create_enhanced_user_prompt(text, claim_context))

                response = self.client.invoke([system_message, user_message])

                if not response or not hasattr(response, 'content'):
                    raise ValueError("Invalid response from LLM")

                features = self._parse_llm_response_enhanced(response.content, claim_context)

                # Cache with enhanced key
                if self.enable_caching:
                    active_cache[cache_key] = features

                return features

            except Exception as e:
                logger.warning(f"Enhanced LLM request attempt {attempt + 1} failed: {e}")

                if attempt == self.max_retries:
                    logger.error("All enhanced LLM retry attempts failed")
                    result = self._get_default_features()
                    if self.enable_caching:
                        active_cache[cache_key] = result
                    return result

                time.sleep(self.retry_delay * (attempt + 1))

                try:
                    if self.azure_authenticator:
                        self.client = self.azure_authenticator.get_openai_client()
                except Exception:
                    self.client = None

    def _parse_llm_response_enhanced(self, response: str, claim_context: Dict = None) -> Dict[str, Any]:
        """Enhanced response parsing with context validation"""
        if not response:
            logger.warning("Empty enhanced LLM response")
            return self._get_default_features()

        try:
            # Clean response
            response = response.strip()

            # Try to find JSON in response
            json_match = re.search(r'\{[^{}]*\}', response)
            if json_match:
                json_str = json_match.group(0)
                try:
                    result = json.loads(json_str)
                    if isinstance(result, dict):
                        return self._validate_features_enhanced(result, claim_context)
                except json.JSONDecodeError:
                    pass

            # Try parsing entire response
            try:
                result = json.loads(response)
                if isinstance(result, dict):
                    return self._validate_features_enhanced(result, claim_context)
            except json.JSONDecodeError:
                pass

            logger.warning(f"Could not parse enhanced LLM response: {response[:100]}...")
            return self._get_default_features()

        except Exception as e:
            logger.warning(f"Error parsing enhanced LLM response: {e}")
            return self._get_default_features()

    def _validate_features_enhanced(self, features: Dict[str, Any], claim_context: Dict = None) -> Dict[str, Any]:
        """Enhanced feature validation with context-aware adjustments"""
        validated = {}

        for feature_name in self.features_to_extract:
            feature_info = self.feature_definitions[feature_name]
            raw_value = features.get(feature_name)

            try:
                if raw_value is None:
                    # Context-aware defaults
                    default_value = self._get_context_aware_default(feature_name, claim_context)
                    validated[feature_name] = default_value
                    continue

                # Convert to appropriate type
                if feature_info['type'] == 'float':
                    value = float(raw_value)
                elif feature_info['type'] == 'int':
                    value = int(float(raw_value))
                else:
                    validated[feature_name] = self._get_context_aware_default(feature_name, claim_context)
                    continue

                # Apply range constraints
                min_val, max_val = feature_info['range']
                constrained_value = max(min_val, min(max_val, value))

                # Apply context-aware adjustments
                adjusted_value = self._apply_context_adjustments(
                    feature_name, constrained_value, claim_context)

                validated[feature_name] = adjusted_value

            except (ValueError, TypeError) as e:
                logger.debug(f"Invalid value for {feature_name}: {raw_value}, using context-aware default")
                validated[feature_name] = self._get_context_aware_default(feature_name, claim_context)

        return validated

    # Include all remaining methods from the original implementation
    def _get_enhanced_cache_key(self, text: str, context_str: str, cache_context: str = None) -> str:
        """Generate enhanced cache key with context"""
        if not text or pd.isna(text):
            text = ""

        clean_text = re.sub(r'\s+', ' ', str(text).strip().lower())
        features_str = ','.join(sorted(self.features_to_extract))

        cache_input_parts = [clean_text, features_str, context_str]
        if cache_context:
            cache_input_parts.append(cache_context)

        cache_input = '|'.join(cache_input_parts)
        return hashlib.md5(cache_input.encode('utf-8')).hexdigest()

    def _get_default_features(self) -> Dict[str, Any]:
        """Get default feature values"""
        return {feature: info['default']
                for feature, info in self.feature_definitions.items()
                if feature in self.features_to_extract}

    def _setup_cache(self):
        """Setup cache directory with context support"""
        if not self.enable_caching:
            self.cache = {}
            self.context_caches = {}
            return

        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.cache = {}
            self.context_caches = {}
            self.cache_file = self.cache_dir / "enhanced_llm_features_cache.json"
            self.cache_metadata_file = self.cache_dir / "enhanced_cache_metadata.json"
            self.config_hash = self._generate_config_hash()
            self._load_all_caches()

        except Exception as e:
            logger.warning(f"Enhanced cache setup failed: {e}, disabling cache")
            self.enable_caching = False
            self.cache = {}
            self.context_caches = {}

    def _load_all_caches(self):
        """Load main cache and all context-specific caches"""
        if not self.enable_caching:
            return

        # Load main cache
        self._load_cache()

        # Load context-specific caches
        try:
            context_cache_dir = self.cache_dir / "contexts"
            if context_cache_dir.exists():
                for cache_file in context_cache_dir.glob("*.json"):
                    context_name = cache_file.stem
                    try:
                        with open(cache_file, 'r', encoding='utf-8') as f:
                            context_cache = json.load(f)
                            if isinstance(context_cache, dict):
                                self.context_caches[context_name] = context_cache
                                logger.debug(
                                    f"Loaded enhanced context cache '{context_name}': {len(context_cache)} entries")
                    except Exception as e:
                        logger.warning(f"Failed to load enhanced context cache '{context_name}': {e}")
        except Exception as e:
            logger.warning(f"Failed to load enhanced context caches: {e}")

    def _get_active_cache(self, cache_context: str = None) -> dict:
        """Get the appropriate cache based on context"""
        if not self.enable_caching:
            return {}

        if cache_context:
            if cache_context not in self.context_caches:
                self.context_caches[cache_context] = {}
            return self.context_caches[cache_context]
        else:
            return self.cache

    def _save_all_caches(self, force=False):
        """Save main cache and all context caches"""
        if not self.enable_caching:
            return

        # Save main cache
        self._save_cache(force)

        # Save context-specific caches
        if self.context_caches:
            try:
                context_cache_dir = self.cache_dir / "contexts"
                context_cache_dir.mkdir(exist_ok=True)

                for context_name, context_cache in self.context_caches.items():
                    if context_cache:
                        context_file = context_cache_dir / f"{context_name}.json"
                        with open(context_file, 'w', encoding='utf-8') as f:
                            json.dump(context_cache, f, indent=2, ensure_ascii=False)
                        logger.debug(f"Saved enhanced context cache '{context_name}': {len(context_cache)} entries")
            except Exception as e:
                logger.warning(f"Failed to save enhanced context caches: {e}")

    def _generate_config_hash(self) -> str:
        """Generate hash of enhanced feature extraction configuration"""
        config_items = {
            'features_to_extract': sorted(self.features_to_extract),
            'text_column': self.text_column,
            'max_retries': self.max_retries,
            'batch_size': self.batch_size,
            'version': 'enhanced_v2.0'
        }
        config_str = json.dumps(config_items, sort_keys=True)
        return hashlib.md5(config_str.encode('utf-8')).hexdigest()

    def _load_cache(self):
        """Load existing cache from disk"""
        if not self.enable_caching:
            return

        try:
            if self.cache_file.exists():
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    cached_data = json.load(f)

                if isinstance(cached_data, dict):
                    self.cache = cached_data
                    logger.info(f"Loaded {len(self.cache)} cached enhanced LLM results")
                else:
                    logger.warning("Invalid enhanced cache format, starting fresh")
                    self.cache = {}
            else:
                logger.info("No existing enhanced cache found, starting fresh")
                self.cache = {}

        except Exception as e:
            logger.warning(f"Failed to load enhanced cache: {e}, starting fresh")
            self.cache = {}

    def _save_cache(self, force=False):
        """Save cache to disk with error handling"""
        if not self.enable_caching or not self.cache:
            return

        if not force and len(self.cache) % 10 != 0:
            return

        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.cache, f, indent=2, ensure_ascii=False)

            metadata = {
                'last_updated': datetime.now().isoformat(),
                'cache_size': len(self.cache),
                'features': self.features_to_extract,
                'version': 'enhanced_v2.0'
            }

            with open(self.cache_metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2)

            logger.debug(f"Enhanced cache saved: {len(self.cache)} entries")

        except Exception as e:
            logger.warning(f"Failed to save enhanced cache: {e}")

    def _rate_limit(self):
        """Simple rate limiting to avoid overwhelming the API"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time

        if time_since_last < self.min_request_interval:
            sleep_time = self.min_request_interval - time_since_last
            time.sleep(sleep_time)

        self.last_request_time = time.time()

    def _results_to_dataframe(self, results: List[Dict[str, Any]], expected_length: int) -> pd.DataFrame:
        """Convert results to DataFrame with validation"""
        if len(results) != expected_length:
            logger.warning(f"Enhanced results length mismatch: got {len(results)}, expected {expected_length}")
            while len(results) < expected_length:
                results.append(self._get_default_features())
            results = results[:expected_length]

        feature_data = {}
        for feature_name in self.features_to_extract:
            column_name = f'llm_{feature_name}'
            values = []

            for result in results:
                value = result.get(feature_name, self.feature_definitions[feature_name]['default'])
                values.append(value)

            feature_data[column_name] = values

        df = pd.DataFrame(feature_data)

        # Ensure correct data types
        for feature_name in self.features_to_extract:
            column_name = f'llm_{feature_name}'
            expected_type = self.feature_definitions[feature_name]['type']

            if expected_type == 'float':
                df[column_name] = pd.to_numeric(df[column_name], errors='coerce').fillna(
                    self.feature_definitions[feature_name]['default']).astype(float)
            elif expected_type == 'int':
                df[column_name] = pd.to_numeric(df[column_name], errors='coerce').fillna(
                    self.feature_definitions[feature_name]['default']).astype(int)

        return df

    def _create_empty_features_df(self, size: int) -> pd.DataFrame:
        """Create empty features DataFrame with default values"""
        if size == 0:
            return pd.DataFrame(columns=self.feature_names)

        data = {}
        for feature_name in self.features_to_extract:
            column_name = f'llm_{feature_name}'
            default_value = self.feature_definitions[feature_name]['default']
            expected_type = self.feature_definitions[feature_name]['type']

            if expected_type == 'float':
                data[column_name] = np.full(size, default_value, dtype=float)
            elif expected_type == 'int':
                data[column_name] = np.full(size, default_value, dtype=int)

        return pd.DataFrame(data)

    def fit(self, df: pd.DataFrame) -> 'LLMFeatureExtractor':
        """Fit the enhanced extractor"""
        if self.text_column not in df.columns:
            text_columns = [col for col in df.columns if 'text' in col.lower() or 'note' in col.lower()]
            if text_columns:
                self.text_column = text_columns[0]
                logger.warning(f"Using alternative text column: {self.text_column}")
            else:
                raise ValueError(f"Text column '{self.text_column}' not found in DataFrame")

        if self.azure_authenticator is None:
            logger.warning("No Azure authenticator provided - Enhanced LLM features will use defaults")

        logger.info(f"Enhanced LLM Feature Extractor fitted on {len(df)} samples")
        logger.info(f"Text column: {self.text_column}")
        logger.info(f"Enhanced features to extract: {len(self.features_to_extract)}")

        self.is_fitted = True
        return self

    def get_feature_names(self) -> List[str]:
        """Get enhanced feature names"""
        return self.feature_names.copy()

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get comprehensive cache statistics including contexts"""
        stats = {
            'cache_enabled': self.enable_caching,
            'main_cache_size': len(self.cache) if self.cache else 0,
            'context_caches': {},
            'total_cached_entries': len(self.cache) if self.cache else 0,
            'cache_type': 'enhanced_llm_features'
        }

        if self.context_caches:
            for context_name, context_cache in self.context_caches.items():
                context_size = len(context_cache)
                stats['context_caches'][context_name] = context_size
                stats['total_cached_entries'] += context_size

        return stats

    def get_exclusion_analysis_summary(self) -> Dict[str, Any]:
        """Get summary of exclusion-related feature analysis capabilities"""
        return {
            'exclusion_features': [
                'exclusion_risk_score',
                'policy_exclusion_match',
                'exclusion_interpretation_risk',
                'waiting_period_compliance'
            ],
            'pre_existing_features': [
                'is_pre_existing_condition',
                'pre_existing_condition_likelihood',
                'pre_existing_condition_risk'
            ],
            'occupational_features': [
                'is_injury_related_to_occupation',
                'occupation_injury_causation_score',
                'occupation_risk_alignment',
                'occupational_hazard_exposure',
                'workplace_safety_factors'
            ],
            'supported_exclusion_types': [
                'suicide_clauses',
                'self_inflicted_injury',
                'war_terrorism',
                'dangerous_sports',
                'pre_existing_conditions',
                'waiting_periods',
                'substance_abuse',
                'criminal_activity',
                'non_disclosure'
            ],
            'occupation_risk_categories': [
                'sedentary', 'light', 'medium', 'heavy', 'very_heavy'
            ],
            'context_awareness': True,
            'australian_regulations': True
        }

    def validate_configuration(self) -> Dict[str, Any]:
        """Validate the current configuration and return status"""
        validation_results = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'feature_count': len(self.features_to_extract),
            'has_azure_auth': self.azure_authenticator is not None,
            'cache_enabled': self.enable_caching,
            'exclusion_features_enabled': False,
            'preexisting_features_enabled': False,
            'occupational_features_enabled': False
        }

        # Check for key feature categories
        exclusion_features = {'exclusion_risk_score', 'policy_exclusion_match', 'is_pre_existing_condition'}
        preexisting_features = {'is_pre_existing_condition', 'pre_existing_condition_likelihood'}
        occupational_features = {'is_injury_related_to_occupation', 'occupation_injury_causation_score',
                                 'occupation_risk_alignment'}

        if any(f in self.features_to_extract for f in exclusion_features):
            validation_results['exclusion_features_enabled'] = True

        if any(f in self.features_to_extract for f in preexisting_features):
            validation_results['preexisting_features_enabled'] = True

        if any(f in self.features_to_extract for f in occupational_features):
            validation_results['occupational_features_enabled'] = True

        # Validate feature definitions
        for feature in self.features_to_extract:
            if feature not in self.feature_definitions:
                validation_results['errors'].append(f"Feature '{feature}' not defined")
                validation_results['valid'] = False

        # Check for required columns for context extraction
        if not self.azure_authenticator:
            validation_results['warnings'].append("No Azure authenticator - will use default feature values")

        if not validation_results['exclusion_features_enabled']:
            validation_results['warnings'].append("No exclusion analysis features enabled")

        if not validation_results['preexisting_features_enabled']:
            validation_results['warnings'].append("No pre-existing condition features enabled")

        if not validation_results['occupational_features_enabled']:
            validation_results['warnings'].append("No occupational causation features enabled")

        return validation_results
