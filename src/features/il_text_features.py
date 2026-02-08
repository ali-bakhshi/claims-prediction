import logging
import re
from typing import Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


class ILTextExtractor:
    """
    Customized text feature extractor for Australian life insurance claims
    Focuses on domain-specific patterns relevant to claim assessment
    """

    def __init__(self, config):
        self.config = config
        self.fitted = False
        self.feature_names = []

        # Australian-specific medical terms and conditions
        self.medical_conditions = {
            'mental_health': ['depression', 'anxiety', 'bipolar', 'ptsd', 'stress', 'mental health', 'psychological',
                              'psychiatric'],
            'musculoskeletal': ['back', 'spine', 'disc', 'arthritis', 'joint', 'muscle', 'ligament', 'fracture',
                                'injury'],
            'cardiovascular': ['heart', 'cardiac', 'blood pressure', 'stroke', 'circulation', 'angina', 'coronary'],
            'cancer': ['cancer', 'tumor', 'tumour', 'malignant', 'chemotherapy', 'radiation', 'oncology', 'carcinoma'],
            'neurological': ['brain', 'neurological', 'seizure', 'epilepsy', 'multiple sclerosis', 'ms', 'parkinson']
        }

        # Australian medical system references
        self.australian_medical_system = [
            'gp', 'general practitioner', 'specialist', 'hospital', 'emergency department',
            'medicare', 'centrelink', 'ndis', 'rehabilitation', 'physiotherapy', 'psychologist'
        ]

        # Work-related terms (crucial for income protection)
        self.work_capacity_terms = {
            'unable_to_work': ['unable to work', 'cannot work', 'unfit for work', 'work restrictions',
                               'work limitation'],
            'partial_capacity': ['reduced hours', 'light duties', 'modified work', 'part time', 'restricted duties'],
            'return_to_work': ['return to work', 'rtw', 'back to work', 'fit for work', 'cleared to work'],
            'occupation_specific': ['own occupation', 'any occupation', 'suitable occupation', 'job duties',
                                    'work tasks']
        }

        # Evidence quality indicators
        self.evidence_quality = {
            'strong_evidence': ['medical report', 'specialist report', 'mri', 'ct scan', 'x-ray', 'blood test',
                                'diagnosis'],
            'weak_evidence': ['self report', 'patient states', 'claims to', 'alleges', 'no objective findings'],
            'missing_evidence': ['no report', 'not provided', 'awaiting', 'pending', 'incomplete']
        }

        # Claim outcome indicators
        self.outcome_indicators = {
            'positive_signals': ['approved', 'accepted', 'paid', 'benefit', 'settlement', 'ongoing claim'],
            'negative_signals': ['declined', 'rejected', 'denied', 'excluded', 'not covered', 'pre-existing'],
            'investigation_signals': ['investigation', 'further information', 'medical exam', 'surveillance', 'review']
        }

        # Australian insurance regulatory terms
        self.regulatory_compliance = [
            'code of practice', 'unfair contract terms', 'duty of utmost good faith',
            'pre-existing condition', 'waiting period', 'benefit period'
        ]

    def fit(self, df: pd.DataFrame):
        """Fit the extractor (minimal fitting required for rule-based approach)"""
        self.primary_text_column = self._find_primary_text_column(df)
        self._build_feature_names()
        self.fitted = True
        logger.info(f"Australian life insurance text extractor fitted with {len(self.feature_names)} features")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract Australian life insurance specific text features"""
        if not self.fitted:
            raise ValueError("Must fit before transform")

        if self.primary_text_column not in df.columns:
            return self._create_empty_features(df.index)

        text_series = df[self.primary_text_column].fillna('').astype(str).str.lower()
        features = pd.DataFrame(index=df.index)

        # 1. Medical Condition Features
        features.update(self._extract_medical_condition_features(text_series))

        # 2. Work Capacity Features (crucial for income protection)
        features.update(self._extract_work_capacity_features(text_series))

        # 3. Evidence Quality Features
        features.update(self._extract_evidence_quality_features(text_series))

        # 4. Claim Process Features
        features.update(self._extract_claim_process_features(text_series))

        # 5. Australian Healthcare System Features
        features.update(self._extract_healthcare_system_features(text_series))

        # 6. Timeline and Communication Features
        features.update(self._extract_timeline_features(text_series, df))

        # 7. Risk Assessment Features
        features.update(self._extract_risk_assessment_features(text_series))

        return features.fillna(0)

    def _extract_medical_condition_features(self, text_series: pd.Series) -> pd.DataFrame:
        """Extract medical condition related features"""
        features = pd.DataFrame(index=text_series.index)

        # Count mentions of different medical condition categories
        for condition_type, terms in self.medical_conditions.items():
            pattern = '|'.join(terms)
            features[f'medical_{condition_type}_mentions'] = text_series.str.count(pattern, flags=re.IGNORECASE)
            features[f'has_medical_{condition_type}'] = (features[f'medical_{condition_type}_mentions'] > 0).astype(int)

        # Overall medical complexity
        features['total_medical_mentions'] = sum(features[col] for col in features.columns if col.endswith('_mentions'))
        features['medical_complexity_score'] = features[
                                                   'total_medical_mentions'] / text_series.str.split().str.len().replace(
            0, 1)

        return features

    def _extract_work_capacity_features(self, text_series: pd.Series) -> pd.DataFrame:
        """Extract work capacity assessment features (critical for income protection)"""
        features = pd.DataFrame(index=text_series.index)

        for capacity_type, terms in self.work_capacity_terms.items():
            pattern = '|'.join(terms)
            features[f'work_{capacity_type}_mentions'] = text_series.str.count(pattern, flags=re.IGNORECASE)
            features[f'has_work_{capacity_type}'] = (features[f'work_{capacity_type}_mentions'] > 0).astype(int)

        # Work capacity assessment score
        unable_mentions = features['work_unable_to_work_mentions']
        partial_mentions = features['work_partial_capacity_mentions']
        rtw_mentions = features['work_return_to_work_mentions']

        # Higher score = more likely to be unable to work
        features['work_incapacity_score'] = (unable_mentions * 2 + partial_mentions * 1 - rtw_mentions * 2)
        features['work_capacity_clarity'] = (unable_mentions + partial_mentions + rtw_mentions > 0).astype(int)

        return features

    def _extract_evidence_quality_features(self, text_series: pd.Series) -> pd.DataFrame:
        """Extract evidence quality indicators"""
        features = pd.DataFrame(index=text_series.index)

        for evidence_type, terms in self.evidence_quality.items():
            pattern = '|'.join(terms)
            features[f'evidence_{evidence_type}_mentions'] = text_series.str.count(pattern, flags=re.IGNORECASE)
            features[f'has_evidence_{evidence_type}'] = (features[f'evidence_{evidence_type}_mentions'] > 0).astype(int)

        # Evidence quality score
        strong = features['evidence_strong_evidence_mentions']
        weak = features['evidence_weak_evidence_mentions']
        missing = features['evidence_missing_evidence_mentions']

        features['evidence_quality_score'] = (strong * 2 - weak * 1 - missing * 2)
        features['evidence_completeness'] = (strong > weak + missing).astype(int)

        return features

    def _extract_claim_process_features(self, text_series: pd.Series) -> pd.DataFrame:
        """Extract claim process and outcome indicators"""
        features = pd.DataFrame(index=text_series.index)

        for outcome_type, terms in self.outcome_indicators.items():
            pattern = '|'.join(terms)
            features[f'outcome_{outcome_type}_mentions'] = text_series.str.count(pattern, flags=re.IGNORECASE)
            features[f'has_outcome_{outcome_type}'] = (features[f'outcome_{outcome_type}_mentions'] > 0).astype(int)

        # Claim outcome prediction score
        positive = features['outcome_positive_signals_mentions']
        negative = features['outcome_negative_signals_mentions']
        investigation = features['outcome_investigation_signals_mentions']

        features['claim_outcome_signal'] = positive - negative
        features['requires_investigation'] = (investigation > 0).astype(int)

        return features

    def _extract_healthcare_system_features(self, text_series: pd.Series) -> pd.DataFrame:
        """Extract Australian healthcare system engagement features"""
        features = pd.DataFrame(index=text_series.index)

        pattern = '|'.join(self.australian_medical_system)
        features['healthcare_system_mentions'] = text_series.str.count(pattern, flags=re.IGNORECASE)
        features['healthcare_engagement_score'] = features[
                                                      'healthcare_system_mentions'] / text_series.str.split().str.len().replace(
            0, 1)

        # Specific system components
        features['mentions_gp'] = text_series.str.count('gp|general practitioner', flags=re.IGNORECASE)
        features['mentions_specialist'] = text_series.str.count('specialist', flags=re.IGNORECASE)
        features['mentions_hospital'] = text_series.str.count('hospital|emergency', flags=re.IGNORECASE)
        features['mentions_rehab'] = text_series.str.count('rehabilitation|physio|psychology', flags=re.IGNORECASE)

        return features

    def _extract_timeline_features(self, text_series: pd.Series, df: pd.DataFrame) -> pd.DataFrame:
        """Extract timeline and communication pattern features"""
        features = pd.DataFrame(index=text_series.index)

        # Communication patterns
        features['comm_break_count'] = text_series.str.count(r'\[comm_break\]', flags=re.IGNORECASE)
        features['total_communications'] = features['comm_break_count'] + 1

        # Text length patterns
        features['avg_communication_length'] = text_series.str.len() / features['total_communications']
        features['text_complexity'] = text_series.str.split().str.len() / text_series.str.len().replace(0, 1)

        # Time-related terms
        time_urgency_terms = ['urgent', 'immediate', 'asap', 'emergency', 'critical']
        time_delay_terms = ['delay', 'postpone', 'waiting', 'pending', 'slow']

        features['urgency_mentions'] = text_series.str.count('|'.join(time_urgency_terms), flags=re.IGNORECASE)
        features['delay_mentions'] = text_series.str.count('|'.join(time_delay_terms), flags=re.IGNORECASE)

        return features

    def _extract_risk_assessment_features(self, text_series: pd.Series) -> pd.DataFrame:
        """Extract risk assessment and fraud indicators"""
        features = pd.DataFrame(index=text_series.index)

        # Consistency indicators
        inconsistency_terms = ['inconsistent', 'contradiction', 'different story', 'changed account']
        features['inconsistency_flags'] = text_series.str.count('|'.join(inconsistency_terms), flags=re.IGNORECASE)

        # Verification terms
        verification_terms = ['verified', 'confirmed', 'corroborated', 'consistent with']
        features['verification_mentions'] = text_series.str.count('|'.join(verification_terms), flags=re.IGNORECASE)

        # Compliance with Australian regulations
        pattern = '|'.join(self.regulatory_compliance)
        features['regulatory_compliance_mentions'] = text_series.str.count(pattern, flags=re.IGNORECASE)

        # Overall risk score
        features['risk_assessment_score'] = (
                features['verification_mentions'] * 2 -
                features['inconsistency_flags'] * 3
        )

        return features

    def _find_primary_text_column(self, df: pd.DataFrame) -> str:
        """Find the primary text column"""
        candidates = ['notetext_clean', 'notetext', 'notetext_recent', 'notetext_longest']
        for col in candidates:
            if col in df.columns:
                return col
        raise ValueError("No suitable text column found")

    def _build_feature_names(self):
        """Build the list of feature names"""
        self.feature_names = []

        # Medical condition features
        for condition_type in self.medical_conditions.keys():
            self.feature_names.extend([
                f'medical_{condition_type}_mentions',
                f'has_medical_{condition_type}'
            ])
        self.feature_names.extend(['total_medical_mentions', 'medical_complexity_score'])

        # Work capacity features
        for capacity_type in self.work_capacity_terms.keys():
            self.feature_names.extend([
                f'work_{capacity_type}_mentions',
                f'has_work_{capacity_type}'
            ])
        self.feature_names.extend(['work_incapacity_score', 'work_capacity_clarity'])

        # Evidence quality features
        for evidence_type in self.evidence_quality.keys():
            self.feature_names.extend([
                f'evidence_{evidence_type}_mentions',
                f'has_evidence_{evidence_type}'
            ])
        self.feature_names.extend(['evidence_quality_score', 'evidence_completeness'])

        # Claim process features
        for outcome_type in self.outcome_indicators.keys():
            self.feature_names.extend([
                f'outcome_{outcome_type}_mentions',
                f'has_outcome_{outcome_type}'
            ])
        self.feature_names.extend(['claim_outcome_signal', 'requires_investigation'])

        # Healthcare system features
        self.feature_names.extend([
            'healthcare_system_mentions', 'healthcare_engagement_score',
            'mentions_gp', 'mentions_specialist', 'mentions_hospital', 'mentions_rehab'
        ])

        # Timeline features
        self.feature_names.extend([
            'comm_break_count', 'total_communications', 'avg_communication_length',
            'text_complexity', 'urgency_mentions', 'delay_mentions'
        ])

        # Risk assessment features
        self.feature_names.extend([
            'inconsistency_flags', 'verification_mentions', 'regulatory_compliance_mentions',
            'risk_assessment_score'
        ])

    def _create_empty_features(self, index) -> pd.DataFrame:
        """Create empty features DataFrame"""
        return pd.DataFrame(0, index=index, columns=self.feature_names, dtype=float)

    def get_feature_names(self) -> List[str]:
        """Get feature names"""
        return self.feature_names.copy()

    def get_feature_importance_by_category(self) -> Dict[str, List[str]]:
        """Get features grouped by category for interpretability"""
        return {
            'Medical Conditions': [f for f in self.feature_names if f.startswith('medical_')],
            'Work Capacity': [f for f in self.feature_names if f.startswith('work_')],
            'Evidence Quality': [f for f in self.feature_names if f.startswith('evidence_')],
            'Claim Outcomes': [f for f in self.feature_names if f.startswith('outcome_')],
            'Healthcare System': [f for f in self.feature_names if 'healthcare' in f or 'mentions_' in f],
            'Communication': [f for f in self.feature_names if
                              any(x in f for x in ['comm_', 'total_communications', 'urgency', 'delay'])],
            'Risk Assessment': [f for f in self.feature_names if
                                f.startswith('risk_') or 'inconsistency' in f or 'verification' in f]
        }
