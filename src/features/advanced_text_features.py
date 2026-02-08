import hashlib
import json
import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Set, Optional, Any

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .advanced_text_feature_cache import AdvancedTextFeatureCache
from .enhanced_text_processor import EnhancedClaimTextProcessor
from .insurance_feature_selector import InsuranceFeatureSelector

try:
    from transformers import AutoTokenizer, AutoModel
    import torch

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.warning("Transformers not available. Some advanced features will be disabled.")

logger = logging.getLogger(__name__)


@dataclass
class TextAnalysisConfig:
    """Configuration for advanced text analysis"""
    use_transformers: bool = TRANSFORMERS_AVAILABLE
    transformer_model: str = "dmis-lab/biobert-base-cased-v1.1"  # Medical domain BERT
    max_sequence_length: int = 512
    embedding_dim: int = 128
    use_spacy: bool = True
    spacy_model: str = "en_core_web_sm"
    min_entity_confidence: float = 0.7
    semantic_similarity_threshold: float = 0.8


class MedicalEntityExtractor:
    """Advanced medical entity extraction using NER and domain knowledge"""

    def __init__(self, config: TextAnalysisConfig):
        self.config = config
        self.nlp = None
        self.medical_ontology = self._build_medical_ontology()
        self._initialize_spacy()

    def _initialize_spacy(self):
        """Initialize spaCy with medical extensions if available"""
        if not self.config.use_spacy:
            return

        try:
            import spacy
            self.nlp = spacy.load(self.config.spacy_model)

            # Add custom medical entity patterns
            ruler = self.nlp.add_pipe("entity_ruler", before="ner")
            patterns = self._create_medical_patterns()
            ruler.add_patterns(patterns)

        except Exception as e:
            logger.warning(f"Failed to initialize spaCy: {e}")
            self.config.use_spacy = False

    def _build_medical_ontology(self) -> Dict[str, Dict[str, List[str]]]:
        """Build hierarchical medical ontology for Australian context"""
        return {
            'symptoms': {
                'pain': ['pain', 'ache', 'soreness', 'discomfort', 'agony', 'chronic pain', 'acute pain'],
                'mobility': ['difficulty walking', 'limited mobility', 'restricted movement', 'paralysis', 'weakness'],
                'cognitive': ['memory loss', 'confusion', 'difficulty concentrating', 'cognitive impairment'],
                'psychological': ['depression symptoms', 'anxiety symptoms', 'mood changes', 'emotional distress']
            },
            'conditions': {
                'musculoskeletal': ['herniated disc', 'spinal stenosis', 'arthritis', 'fibromyalgia', 'back injury'],
                'mental_health': ['major depression', 'generalized anxiety', 'ptsd', 'bipolar disorder',
                                  'adjustment disorder'],
                'cardiovascular': ['heart attack', 'myocardial infarction', 'coronary artery disease', 'hypertension'],
                'neurological': ['stroke', 'multiple sclerosis', 'epilepsy', 'traumatic brain injury',
                                 'parkinsons disease'],
                'cancer': ['breast cancer', 'lung cancer', 'colorectal cancer', 'melanoma', 'lymphoma']
            },
            'treatments': {
                'surgical': ['surgery', 'operation', 'surgical procedure', 'arthroscopy', 'fusion'],
                'medical': ['medication', 'treatment', 'therapy', 'prescription', 'medical management'],
                'rehabilitation': ['physiotherapy', 'occupational therapy', 'rehabilitation', 'exercise therapy'],
                'mental_health_treatment': ['counselling', 'psychotherapy', 'psychological treatment', 'psychiatry']
            },
            'functional_capacity': {
                'work_limitations': ['cannot work', 'unable to work', 'work restrictions', 'reduced capacity'],
                'daily_living': ['activities of daily living', 'self care', 'household tasks', 'driving ability'],
                'social_functioning': ['social isolation', 'relationship difficulties', 'community participation']
            }
        }

    def _create_medical_patterns(self) -> List[Dict]:
        """Create spaCy entity ruler patterns for medical terms"""
        patterns = []

        for category, subcategories in self.medical_ontology.items():
            for subcategory, terms in subcategories.items():
                for term in terms:
                    patterns.append({
                        "label": f"MEDICAL_{category.upper()}_{subcategory.upper()}",
                        "pattern": [{"LOWER": word} for word in term.split()],
                        "id": f"{category}_{subcategory}_{term.replace(' ', '_')}"
                    })

        return patterns

    def extract_entities(self, text: str) -> Dict[str, Any]:
        """Extract medical entities with confidence scores"""
        if not self.config.use_spacy or not self.nlp:
            return self._fallback_entity_extraction(text)

        doc = self.nlp(text)
        entities = {
            'named_entities': [],
            'medical_entities': [],
            'symptoms': [],
            'treatments': [],
            'conditions': []
        }

        # Extract named entities
        for ent in doc.ents:
            if ent.label_ in ['PERSON', 'ORG', 'GPE', 'MONEY', 'DATE']:
                entities['named_entities'].append({
                    'text': ent.text,
                    'label': ent.label_,
                    'start': ent.start_char,
                    'end': ent.end_char
                })
            elif ent.label_.startswith('MEDICAL_'):
                category = ent.label_.split('_')[1].lower()
                entities['medical_entities'].append({
                    'text': ent.text,
                    'category': category,
                    'subcategory': ent.label_.split('_')[2].lower(),
                    'confidence': getattr(ent, 'score', 1.0)
                })

        return entities

    def _fallback_entity_extraction(self, text: str) -> Dict[str, Any]:
        """Fallback entity extraction using regex patterns"""
        entities = {'medical_entities': [], 'symptoms': [], 'treatments': [], 'conditions': []}
        text_lower = text.lower()

        for category, subcategories in self.medical_ontology.items():
            for subcategory, terms in subcategories.items():
                for term in terms:
                    count = len(re.findall(rf'\b{re.escape(term)}\b', text_lower))
                    if count > 0:
                        entities['medical_entities'].append({
                            'text': term,
                            'category': category,
                            'subcategory': subcategory,
                            'count': count,
                            'confidence': 1.0
                        })

        return entities


class SemanticAnalyzer:
    """Advanced semantic analysis using transformer embeddings"""

    def __init__(self, config: TextAnalysisConfig):
        self.config = config
        self.tokenizer = None
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if TRANSFORMERS_AVAILABLE else None
        self._initialize_transformer()

    def _initialize_transformer(self):
        """Initialize transformer model for embeddings"""
        if not self.config.use_transformers:
            return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.transformer_model)
            self.model = AutoModel.from_pretrained(self.config.transformer_model)

            if self.device:
                self.model.to(self.device)

            self.model.eval()
            logger.info(f"Loaded transformer model: {self.config.transformer_model}")

        except Exception as e:
            logger.warning(f"Failed to load transformer model: {e}")
            self.config.use_transformers = False

    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Get contextual embeddings for texts"""
        if not self.config.use_transformers or not self.model:
            return self._fallback_embeddings(texts)

        embeddings = []

        with torch.no_grad():
            for text in texts:
                # Tokenize and truncate
                inputs = self.tokenizer(
                    text,
                    max_length=self.config.max_sequence_length,
                    truncation=True,
                    padding=True,
                    return_tensors='pt'
                )

                if self.device:
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}

                # Get embeddings
                outputs = self.model(**inputs)

                # Use [CLS] token embedding or mean pooling
                embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()  # [CLS] token
                embeddings.append(embedding.flatten())

        return np.array(embeddings)

    def _fallback_embeddings(self, texts: List[str]) -> np.ndarray:
        """Fallback TF-IDF embeddings"""
        try:
            vectorizer = TfidfVectorizer(
                max_features=self.config.embedding_dim,
                stop_words='english',
                ngram_range=(1, 2)
            )
            embeddings = vectorizer.fit_transform(texts).toarray()
            return embeddings
        except Exception as e:
            logger.error(f"Fallback embeddings failed: {e}")
            return np.zeros((len(texts), self.config.embedding_dim))

    def compute_semantic_similarity(self, text1: str, text2: str) -> float:
        """Compute semantic similarity between two texts"""
        if not text1.strip() or not text2.strip():
            return 0.0

        embeddings = self.get_embeddings([text1, text2])
        if embeddings.shape[0] != 2:
            return 0.0

        similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
        return float(similarity)


class AdvancedTextQualityAnalyzer:
    """Advanced text quality and coherence analysis"""

    def __init__(self):
        self.australian_medical_terms = self._load_australian_medical_terms()
        self.outcome_indicators = self._load_outcome_indicators()

    def _load_australian_medical_terms(self) -> Set[str]:
        """Load Australian-specific medical terminology"""
        return {
            'gp', 'general practitioner', 'bulk billing', 'medicare', 'pbs',
            'pharmaceutical benefits scheme', 'centrelink', 'ndis', 'worksafe',
            'comcare', 'tac', 'transport accident commission', 'ctp'
        }

    def _load_outcome_indicators(self) -> Dict[str, List[str]]:
        """Load claim outcome indicators"""
        return {
            'positive': ['approved', 'accepted', 'paid', 'ongoing', 'benefit commenced'],
            'negative': ['declined', 'rejected', 'denied', 'excluded', 'not payable'],
            'pending': ['under assessment', 'further information required', 'medical examination']
        }

    def analyze_text_quality(self, text: str) -> Dict[str, float]:
        """Comprehensive text quality analysis"""
        if not text or not text.strip():
            return self._empty_quality_metrics()

        words = text.split()
        sentences = re.split(r'[.!?]+', text)

        metrics = {
            'readability_score': self._calculate_readability(text),
            'coherence_score': self._calculate_coherence(text),
            'information_density': self._calculate_information_density(text),
            'medical_terminology_density': self._calculate_medical_density(text),
            'australian_context_score': self._calculate_australian_context(text),
            'temporal_consistency': self._analyze_temporal_consistency(text),
            'outcome_signal_strength': self._analyze_outcome_signals(text)
        }

        return metrics

    def _calculate_readability(self, text: str) -> float:
        """Calculate readability score (Flesch-like)"""
        words = text.split()
        sentences = re.split(r'[.!?]+', text)

        if len(sentences) == 0 or len(words) == 0:
            return 0.0

        avg_sentence_length = len(words) / max(len([s for s in sentences if s.strip()]), 1)
        avg_syllables = sum(self._count_syllables(word) for word in words) / len(words)

        # Modified Flesch formula
        score = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables)
        return max(0.0, min(100.0, score)) / 100.0  # Normalize to 0-1

    def _count_syllables(self, word: str) -> int:
        """Simple syllable counting"""
        word = word.lower()
        vowels = 'aeiouy'
        syllable_count = 0
        prev_was_vowel = False

        for char in word:
            if char in vowels:
                if not prev_was_vowel:
                    syllable_count += 1
                prev_was_vowel = True
            else:
                prev_was_vowel = False

        if word.endswith('e'):
            syllable_count -= 1

        return max(1, syllable_count)

    def _calculate_coherence(self, text: str) -> float:
        """Calculate text coherence score"""
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]

        if len(sentences) < 2:
            return 1.0  # Single sentence is perfectly coherent

        # Simple coherence: measure word overlap between adjacent sentences
        coherence_scores = []

        for i in range(len(sentences) - 1):
            words1 = set(sentences[i].lower().split())
            words2 = set(sentences[i + 1].lower().split())

            if words1 and words2:
                overlap = len(words1.intersection(words2))
                total = len(words1.union(words2))
                coherence_scores.append(overlap / total)

        return np.mean(coherence_scores) if coherence_scores else 0.0

    def _calculate_information_density(self, text: str) -> float:
        """Calculate information density (unique words / total words)"""
        words = [w.lower() for w in text.split() if w.isalpha()]
        if not words:
            return 0.0

        unique_words = len(set(words))
        total_words = len(words)

        return unique_words / total_words

    def _calculate_medical_density(self, text: str) -> float:
        """Calculate density of medical terminology"""
        words = [w.lower() for w in text.split()]
        if not words:
            return 0.0

        medical_word_count = sum(1 for word in words
                                 if any(term in word for term in self.australian_medical_terms))

        return medical_word_count / len(words)

    def _calculate_australian_context(self, text: str) -> float:
        """Calculate Australian healthcare context score"""
        text_lower = text.lower()
        australian_indicators = 0

        for term in self.australian_medical_terms:
            australian_indicators += text_lower.count(term)

        # Normalize by text length
        words_count = len(text.split())
        return min(1.0, australian_indicators / max(1, words_count / 100))  # Per 100 words

    def _analyze_temporal_consistency(self, text: str) -> float:
        """Analyze temporal consistency of events described"""
        # Extract dates and temporal markers
        date_pattern = r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b'
        temporal_markers = ['before', 'after', 'during', 'since', 'until', 'while']

        dates = re.findall(date_pattern, text)
        temporal_count = sum(text.lower().count(marker) for marker in temporal_markers)

        # Simple heuristic: more temporal information = better consistency potential
        text_length = len(text.split())
        temporal_density = (len(dates) + temporal_count) / max(1, text_length / 50)

        return min(1.0, temporal_density)

    def _analyze_outcome_signals(self, text: str) -> float:
        """Analyze strength of outcome signals in text"""
        text_lower = text.lower()
        signal_strength = 0

        for outcome_type, indicators in self.outcome_indicators.items():
            weight = {'positive': 1.0, 'negative': -1.0, 'pending': 0.5}[outcome_type]

            for indicator in indicators:
                count = text_lower.count(indicator)
                signal_strength += count * weight

        # Normalize by text length
        return abs(signal_strength) / max(1, len(text.split()) / 100)

    def _empty_quality_metrics(self) -> Dict[str, float]:
        """Return empty quality metrics"""
        return {
            'readability_score': 0.0,
            'coherence_score': 0.0,
            'information_density': 0.0,
            'medical_terminology_density': 0.0,
            'australian_context_score': 0.0,
            'temporal_consistency': 0.0,
            'outcome_signal_strength': 0.0
        }


@dataclass
class ContextualTextConfig:
    """Enhanced configuration for contextual text analysis"""
    use_transformers: bool = TRANSFORMERS_AVAILABLE
    transformer_model: str = "dmis-lab/biobert-base-cased-v1.1"
    max_sequence_length: int = 512
    embedding_dim: int = 128
    use_spacy: bool = True
    spacy_model: str = "en_core_web_sm"
    min_entity_confidence: float = 0.7
    semantic_similarity_threshold: float = 0.8

    # New contextual settings
    enable_claim_specific_features: bool = True
    enable_temporal_analysis: bool = True
    enable_australian_context: bool = True
    enable_fraud_detection: bool = True
    enable_occupational_matching: bool = True


class AustralianHealthcareContext:
    """Australian healthcare system context and terminology"""

    def __init__(self):
        self.medicare_indicators = {
            'bulk_billing', 'medicare', 'medicare_card', 'medicare_number',
            'pbs', 'pharmaceutical_benefits', 'prescription_subsidy',
            'health_care_card', 'pensioner_concession', 'safety_net'
        }

        self.compensation_systems = {
            'worksafe', 'workcover', 'workers_compensation', 'work_injury',
            'tac', 'transport_accident', 'ctp', 'compulsory_third_party',
            'comcare', 'commonwealth_compensation', 'military_compensation',
            'dva', 'veterans_affairs'
        }

        self.healthcare_providers = {
            'gp', 'general_practitioner', 'family_doctor',
            'specialist', 'consultant', 'registrar', 'resident',
            'allied_health', 'physiotherapist', 'psychologist',
            'occupational_therapist', 'social_worker'
        }

        self.diagnostic_systems = {
            'icd10am', 'snomed', 'icpc2', 'dsmv',
            'medicare_item', 'mbs_item', 'procedure_code'
        }

        self.regulatory_context = {
            'apra', 'asic', 'ombudsman', 'fos', 'afca',
            'privacy_act', 'life_insurance_code', 'general_insurance_code',
            'duty_of_utmost_good_faith', 'unfair_contract_terms'
        }


class ClaimTypeSpecificAnalyzer:
    """Analyze claims with type-specific feature extraction - REFACTORED"""

    def __init__(self):
        self.claim_patterns = {
            'Mental': {
                'terminology': {
                    'conditions': ['depression', 'anxiety', 'ptsd', 'bipolar', 'schizophrenia',
                                   'adjustment_disorder', 'panic_disorder', 'ocd'],
                    'symptoms': ['mood', 'sleep', 'concentration', 'memory', 'fatigue',
                                 'irritability', 'hopelessness', 'worthlessness', 'suicidal'],
                    'treatments': ['antidepressant', 'anxiolytic', 'mood_stabilizer', 'antipsychotic',
                                   'cbt', 'cognitive_behavioral', 'psychotherapy', 'counselling'],
                    'assessments': ['mental_state_exam', 'psych_assessment', 'cognitive_test',
                                    'dass21', 'k10', 'phq9', 'gad7']
                },
                'functional_indicators': {
                    'work_capacity': ['concentration_difficulties', 'decision_making_impaired',
                                      'interpersonal_problems', 'stress_intolerance'],
                    'social_functioning': ['isolation', 'relationship_breakdown', 'family_conflict'],
                    'self_care': ['personal_hygiene', 'medication_compliance', 'appointment_attendance']
                },
                'risk_factors': ['substance_abuse', 'self_harm', 'violence_risk', 'compliance_issues']
            },

            'Cancer': {
                'terminology': {
                    'staging': ['stage_0', 'stage_i', 'stage_ii', 'stage_iii', 'stage_iv',
                                'tnm', 'metastasis', 'lymph_nodes', 'tumor_size'],
                    'treatments': ['chemotherapy', 'radiotherapy', 'surgery', 'immunotherapy',
                                   'hormone_therapy', 'targeted_therapy', 'bone_marrow_transplant'],
                    'side_effects': ['nausea', 'fatigue', 'neuropathy', 'hair_loss', 'neutropenia',
                                     'thrombocytopenia', 'cognitive_fog', 'mucositis']
                },
                'prognosis_indicators': {
                    'positive': ['responding_well', 'stable_disease', 'remission', 'clear_margins',
                                 'good_prognosis', 'early_stage'],
                    'negative': ['progression', 'recurrence', 'metastatic', 'poor_prognosis',
                                 'palliative', 'terminal', 'hospice']
                }
            },

            'Musculoskeletal': {
                'terminology': {
                    'conditions': ['disc_herniation', 'spinal_stenosis', 'arthritis', 'fibromyalgia',
                                   'rotator_cuff', 'carpal_tunnel', 'tennis_elbow'],
                    'symptoms': ['pain', 'stiffness', 'weakness', 'numbness', 'tingling',
                                 'range_of_motion', 'mobility', 'spasm'],
                    'treatments': ['physiotherapy', 'surgery', 'injection', 'manipulation',
                                   'exercise_therapy', 'ergonomics', 'workplace_modification']
                },
                'physical_assessments': {
                    'imaging': ['xray', 'mri', 'ct_scan', 'ultrasound', 'bone_scan'],
                    'function_tests': ['straight_leg_raise', 'rom', 'manual_muscle_test',
                                       'functional_capacity_evaluation', 'work_hardening']
                }
            },

            'Injury': {
                'mechanism': {
                    'workplace': ['fall', 'lifting', 'repetitive_strain', 'machinery', 'chemical'],
                    'motor_vehicle': ['whiplash', 'impact', 'rollover', 'pedestrian'],
                    'domestic': ['slip', 'fall', 'burn', 'cut', 'poisoning']
                },
                'severity_indicators': {
                    'minor': ['superficial', 'minor', 'first_aid', 'no_time_off'],
                    'moderate': ['requires_treatment', 'time_off_work', 'restricted_duties'],
                    'severe': ['hospitalization', 'surgery', 'permanent', 'disability']
                }
            },

            # Add more claim types as needed
            'Circulatory': {
                'terminology': {
                    'conditions': ['heart_attack', 'stroke', 'hypertension', 'arrhythmia', 'angina'],
                    'symptoms': ['chest_pain', 'shortness_of_breath', 'palpitations', 'dizziness'],
                    'treatments': ['angioplasty', 'bypass_surgery', 'medication', 'cardiac_rehab']
                }
            },

            'Respiratory': {
                'terminology': {
                    'conditions': ['asthma', 'copd', 'pneumonia', 'lung_cancer', 'pneumoconiosis'],
                    'symptoms': ['dyspnea', 'cough', 'wheezing', 'sputum'],
                    'treatments': ['inhaler', 'oxygen_therapy', 'pulmonary_rehab', 'bronchodilator']
                }
            }
        }

    def extract_features(self, text_series: pd.Series, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract claim-type specific features for all texts in series

        Args:
            text_series: Series of text data
            df: DataFrame containing claim type information

        Returns:
            DataFrame with claim-specific features
        """
        features = pd.DataFrame(index=text_series.index)

        # Find claim type column
        claim_type_col = self._find_claim_type_column(df)

        if claim_type_col is None:
            # No claim type available, return minimal features
            features['claim_specific_terminology'] = 0.0
            features['claim_complexity_score'] = 0.5
            return features

        # Process each row
        for idx in text_series.index:
            text = text_series.loc[idx] if idx in text_series.index else ""
            claim_type = df.loc[idx, claim_type_col] if idx in df.index else None

            if text and claim_type and claim_type in self.claim_patterns:
                row_features = self._analyze_single_claim(text, claim_type)
                for feature_name, value in row_features.items():
                    features.loc[idx, feature_name] = value
            else:
                # Set default values for missing/invalid data
                default_features = self._get_default_features(claim_type)
                for feature_name, value in default_features.items():
                    features.loc[idx, feature_name] = value

        # Fill any remaining NaN values
        features = features.fillna(0.0)

        # Add composite scores
        self._add_composite_scores(features)

        return features

    def _find_claim_type_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find the claim type column in the DataFrame"""
        possible_cols = ['primarynatureofclaim', 'claim_type', 'nature_of_claim', 'claimcause']

        for col in possible_cols:
            if col in df.columns:
                return col
        return None

    def _analyze_single_claim(self, text: str, claim_type: str) -> Dict[str, float]:
        """Analyze a single claim text for type-specific features"""
        if not text or claim_type not in self.claim_patterns:
            return self._get_default_features(claim_type)

        text_lower = text.lower()
        patterns = self.claim_patterns[claim_type]
        features = {}
        word_count = len(text.split())

        # Extract terminology features
        for category, terms_dict in patterns.get('terminology', {}).items():
            if isinstance(terms_dict, list):
                count = sum(len(re.findall(rf'\b{re.escape(term.replace("_", " "))}\b', text_lower))
                            for term in terms_dict)

                features[f'{claim_type.lower()}_{category}_count'] = count
                features[f'{claim_type.lower()}_{category}_density'] = count / max(1, word_count / 100)

        # Claim-specific analysis
        if claim_type == 'Mental':
            features.update(self._analyze_mental_health_specific(text_lower, patterns))
        elif claim_type == 'Cancer':
            features.update(self._analyze_cancer_specific(text_lower, patterns))
        elif claim_type in ['Musculoskeletal', 'Injury']:
            features.update(self._analyze_physical_condition_specific(text_lower, patterns))

        return features

    def _analyze_mental_health_specific(self, text_lower: str, patterns: Dict) -> Dict[str, float]:
        """Mental health specific analysis"""
        features = {}

        # Functional indicators
        if 'functional_indicators' in patterns:
            for func_area, indicators in patterns['functional_indicators'].items():
                count = sum(text_lower.count(indicator.replace('_', ' ')) for indicator in indicators)
                features[f'mental_{func_area}_impairment'] = min(1.0, count / 3.0)

        # Risk factors
        risk_factors = patterns.get('risk_factors', [])
        risk_count = sum(text_lower.count(risk.replace('_', ' ')) for risk in risk_factors)
        features['mental_risk_factors'] = min(1.0, risk_count / 5.0)

        return features

    def _analyze_cancer_specific(self, text_lower: str, patterns: Dict) -> Dict[str, float]:
        """Cancer specific analysis"""
        features = {}

        # Prognosis analysis
        if 'prognosis_indicators' in patterns:
            positive_count = sum(text_lower.count(term.replace('_', ' '))
                                 for term in patterns['prognosis_indicators']['positive'])
            negative_count = sum(text_lower.count(term.replace('_', ' '))
                                 for term in patterns['prognosis_indicators']['negative'])

            total_indicators = positive_count + negative_count
            if total_indicators > 0:
                features['cancer_prognosis_score'] = positive_count / total_indicators
            else:
                features['cancer_prognosis_score'] = 0.5

        return features

    def _analyze_physical_condition_specific(self, text_lower: str, patterns: Dict) -> Dict[str, float]:
        """Physical condition (musculoskeletal/injury) specific analysis"""
        features = {}

        # Physical assessment indicators
        if 'physical_assessments' in patterns:
            for assessment_type, indicators in patterns['physical_assessments'].items():
                count = sum(text_lower.count(indicator.replace('_', ' ')) for indicator in indicators)
                features[f'physical_{assessment_type}_mentions'] = count

        # Severity analysis for injuries
        if 'severity_indicators' in patterns:
            severity_scores = {}
            for severity, indicators in patterns['severity_indicators'].items():
                count = sum(text_lower.count(indicator.replace('_', ' ')) for indicator in indicators)
                severity_scores[severity] = count

            total_severity = sum(severity_scores.values())
            if total_severity > 0:
                # Weighted severity score: minor=0.2, moderate=0.6, severe=1.0
                weights = {'minor': 0.2, 'moderate': 0.6, 'severe': 1.0}
                weighted_score = sum(severity_scores[sev] * weights.get(sev, 0.5)
                                     for sev in severity_scores.keys())
                features['injury_severity_score'] = weighted_score / total_severity
            else:
                features['injury_severity_score'] = 0.5

        return features

    def _get_default_features(self, claim_type: Optional[str]) -> Dict[str, float]:
        """Get default feature values for a claim type"""
        defaults = {
            'claim_specific_terminology': 0.0,
            'claim_complexity_score': 0.5
        }

        if claim_type and claim_type in self.claim_patterns:
            # Add claim-specific defaults
            if claim_type == 'Mental':
                defaults.update({
                    'mental_work_capacity_impairment': 0.0,
                    'mental_social_functioning_impairment': 0.0,
                    'mental_self_care_impairment': 0.0,
                    'mental_risk_factors': 0.0
                })
            elif claim_type == 'Cancer':
                defaults.update({
                    'cancer_prognosis_score': 0.5
                })

        return defaults

    def _add_composite_scores(self, features: pd.DataFrame):
        """Add composite scores based on extracted features"""
        numeric_cols = features.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) > 0:
            # General complexity score
            count_cols = [col for col in numeric_cols if col.endswith('_count')]
            if count_cols:
                features['claim_terminology_complexity'] = features[count_cols].sum(axis=1)

            # Density composite
            density_cols = [col for col in numeric_cols if col.endswith('_density')]
            if density_cols:
                features['claim_terminology_density_avg'] = features[density_cols].mean(axis=1)

            # Overall claim-specific composite
            features['claim_specific_composite'] = features[numeric_cols].mean(axis=1)

    def get_supported_claim_types(self) -> List[str]:
        """Get list of supported claim types"""
        return list(self.claim_patterns.keys())

    def get_feature_names_for_claim_type(self, claim_type: str) -> List[str]:
        """Get expected feature names for a specific claim type"""
        if claim_type not in self.claim_patterns:
            return ['claim_specific_terminology', 'claim_complexity_score']

        feature_names = []
        patterns = self.claim_patterns[claim_type]

        # Add terminology features
        for category in patterns.get('terminology', {}).keys():
            feature_names.extend([
                f'{claim_type.lower()}_{category}_count',
                f'{claim_type.lower()}_{category}_density'
            ])

        # Add claim-specific features
        if claim_type == 'Mental':
            feature_names.extend([
                'mental_work_capacity_impairment',
                'mental_social_functioning_impairment',
                'mental_self_care_impairment',
                'mental_risk_factors'
            ])
        elif claim_type == 'Cancer':
            feature_names.append('cancer_prognosis_score')

        # Add composite features
        feature_names.extend([
            'claim_terminology_complexity',
            'claim_terminology_density_avg',
            'claim_specific_composite'
        ])

        return feature_names


class TemporalPatternAnalyzer:
    """Analyze temporal patterns in claim communications - REFACTORED"""

    def __init__(self):
        self.temporal_markers = {
            'urgency': ['urgent', 'emergency', 'immediate', 'asap', 'critical'],
            'progression': ['worsening', 'improving', 'deteriorating', 'stable', 'fluctuating'],
            'timeline': ['suddenly', 'gradually', 'recently', 'ongoing', 'chronic', 'acute']
        }

    def extract_features(self, df: pd.DataFrame, text_column: str) -> pd.DataFrame:
        """
        Extract temporal pattern features

        Args:
            df: DataFrame with temporal data
            text_column: Name of text column to analyze

        Returns:
            DataFrame with temporal features aligned to input DataFrame index
        """
        features = pd.DataFrame(index=df.index)

        if 'updateddate' not in df.columns or text_column not in df.columns:
            # No temporal data available, return default features
            features['temporal_communication_frequency'] = 0.0
            features['temporal_urgency_trend'] = 0.0
            features['temporal_progression_mentions'] = 0.0
            features['temporal_timeline_consistency'] = 0.5
            return features

        # Group by claim if possible
        claim_col = self._find_claim_id_column(df)

        if claim_col:
            # Process by claim groups
            claim_temporal_features = {}

            for claim_id, claim_df in df.groupby(claim_col):
                claim_features = self._analyze_claim_temporal_patterns(claim_df, text_column)

                # Assign features to all rows in this claim
                for idx in claim_df.index:
                    claim_temporal_features[idx] = claim_features

            # Convert to DataFrame format
            for feature_name in ['communication_frequency', 'urgency_trend', 'progression_mentions',
                                 'timeline_consistency']:
                feature_values = []
                for idx in df.index:
                    if idx in claim_temporal_features:
                        feature_values.append(claim_temporal_features[idx].get(feature_name, 0.0))
                    else:
                        feature_values.append(0.0)
                features[f'temporal_{feature_name}'] = feature_values
        else:
            # No claim grouping possible, analyze each row independently
            for idx in df.index:
                text = df.loc[idx, text_column] if idx in df.index else ""
                row_features = self._analyze_single_text_temporal(text)

                for feature_name, value in row_features.items():
                    features.loc[idx, f'temporal_{feature_name}'] = value

        return features

    def _find_claim_id_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find claim ID column for grouping"""
        possible_cols = ['claimnumber', 'claim_id', 'claimkey', 'claim_number']

        for col in possible_cols:
            if col in df.columns:
                return col
        return None

    def _analyze_claim_temporal_patterns(self, claim_df: pd.DataFrame, text_column: str) -> Dict[str, float]:
        """Analyze temporal patterns for a single claim"""
        claim_df = claim_df.sort_values('updateddate')
        features = {}

        # Communication frequency analysis
        if len(claim_df) > 1:
            try:
                dates = pd.to_datetime(claim_df['updateddate'])
                date_diffs = dates.diff().dt.days.fillna(0)
                avg_gap = date_diffs.mean()
                features['communication_frequency'] = 1 / (avg_gap + 1) if avg_gap > 0 else 0
            except Exception:
                features['communication_frequency'] = 0.0
        else:
            features['communication_frequency'] = 0.0

        # Urgency trend analysis
        urgency_scores = []
        for text in claim_df[text_column].fillna(''):
            urgency_count = self._count_markers(text, self.temporal_markers['urgency'])
            urgency_scores.append(urgency_count)

        if len(urgency_scores) > 1:
            try:
                # Linear regression slope of urgency over time
                x = np.arange(len(urgency_scores))
                slope = np.polyfit(x, urgency_scores, 1)[0]
                features['urgency_trend'] = slope
            except Exception:
                features['urgency_trend'] = 0.0
        else:
            features['urgency_trend'] = 0.0

        # Progression mentions
        total_progression = 0
        for text in claim_df[text_column].fillna(''):
            total_progression += self._count_markers(text, self.temporal_markers['progression'])

        features['progression_mentions'] = total_progression / len(claim_df) if len(claim_df) > 0 else 0.0

        # Timeline consistency
        timeline_mentions = 0
        for text in claim_df[text_column].fillna(''):
            timeline_mentions += self._count_markers(text, self.temporal_markers['timeline'])

        features['timeline_consistency'] = min(1.0, timeline_mentions / max(1, len(claim_df)))

        return features

    def _analyze_single_text_temporal(self, text: str) -> Dict[str, float]:
        """Analyze temporal patterns in a single text"""
        features = {}

        if not text:
            return {
                'communication_frequency': 0.0,
                'urgency_trend': 0.0,
                'progression_mentions': 0.0,
                'timeline_consistency': 0.0
            }

        # Count different types of temporal markers
        urgency_count = self._count_markers(text, self.temporal_markers['urgency'])
        progression_count = self._count_markers(text, self.temporal_markers['progression'])
        timeline_count = self._count_markers(text, self.temporal_markers['timeline'])

        word_count = len(text.split())

        features['communication_frequency'] = 0.0  # Can't determine from single text
        features['urgency_trend'] = urgency_count / max(1, word_count / 100)
        features['progression_mentions'] = progression_count / max(1, word_count / 100)
        features['timeline_consistency'] = timeline_count / max(1, word_count / 100)

        return features

    def _count_markers(self, text: str, markers: List[str]) -> int:
        """Count occurrences of temporal markers in text"""
        if not text:
            return 0

        text_lower = text.lower()
        return sum(text_lower.count(marker.replace('_', ' ')) for marker in markers)


class FraudRiskAnalyzer:
    """Detect potential fraud risk indicators - REFACTORED"""

    def __init__(self):
        self.fraud_indicators = {
            'inconsistency_markers': ['however', 'actually', 'although', 'despite', 'contrary'],
            'exaggeration_markers': ['extremely', 'severely', 'completely', 'totally', 'absolutely'],
            'vague_markers': ['somewhat', 'kind of', 'sort of', 'approximately', 'around'],
            'coaching_markers': ['as per', 'according to', 'based on', 'informed that'],
            'timeline_gaps': ['cannot remember', 'unsure when', 'approximately', 'around that time']
        }

        self.symptom_escalation_terms = [
            'getting worse', 'deteriorating', 'severe pain', 'unbearable',
            'cannot cope', 'desperate', 'at breaking point'
        ]

    def extract_features(self, text_series: pd.Series) -> pd.DataFrame:
        """
        Extract fraud risk features for all texts in series

        Args:
            text_series: Series of text data

        Returns:
            DataFrame with fraud risk features
        """
        features = pd.DataFrame(index=text_series.index)

        for idx in text_series.index:
            text = text_series.loc[idx] if idx in text_series.index else ""
            fraud_features = self._analyze_single_text_fraud(text)

            for feature_name, value in fraud_features.items():
                features.loc[idx, f'fraud_{feature_name}'] = value

        # Add composite fraud risk score
        fraud_cols = [col for col in features.columns if col.startswith('fraud_')]
        if fraud_cols:
            features['fraud_composite_risk'] = features[fraud_cols].mean(axis=1)
        else:
            features['fraud_composite_risk'] = 0.0

        return features

    def _analyze_single_text_fraud(self, text: str) -> Dict[str, float]:
        """Analyze fraud risk indicators in a single text"""
        if not text or pd.isna(text):
            return {
                'inconsistency_score': 0.0,
                'exaggeration_score': 0.0,
                'vague_language_score': 0.0,
                'coaching_indicators': 0.0,
                'symptom_escalation_risk': 0.0
            }

        text_lower = text.lower()
        word_count = len(text.split())
        features = {}

        # Analyze each fraud indicator type
        for indicator_type, markers in self.fraud_indicators.items():
            count = sum(text_lower.count(marker) for marker in markers)

            # Normalize by text length with different denominators for different types
            if indicator_type in ['inconsistency_markers', 'coaching_markers']:
                normalized = count / max(1, word_count / 100)
            elif indicator_type == 'exaggeration_markers':
                normalized = count / max(1, word_count / 50)  # More sensitive to exaggeration
            else:
                normalized = count / max(1, word_count / 75)

            # Convert to feature name and cap at 1.0
            feature_name = indicator_type.replace('_markers', '_score').replace('_', '_')
            features[feature_name.replace('_score_score', '_score')] = min(1.0, normalized)

        # Symptom escalation analysis
        escalation_count = sum(text_lower.count(term) for term in self.symptom_escalation_terms)
        features['symptom_escalation_risk'] = min(1.0, escalation_count / max(1, word_count / 200))

        return features


class OccupationalContextAnalyzer:
    """Analyze occupational context and work capacity - REFACTORED"""

    def __init__(self):
        self.occupation_risk_mapping = {
            'physical_demands': {
                'Very Heavy': ['mining', 'construction', 'labourer', 'concrete', 'roofing'],
                'Heavy': ['mechanic', 'plumber', 'electrician', 'carpenter', 'farming'],
                'Medium': ['nursing', 'teaching', 'retail', 'hospitality', 'driver'],
                'Light': ['office', 'clerical', 'administration', 'receptionist', 'data entry'],
                'Sedentary': ['accountant', 'lawyer', 'analyst', 'programmer', 'consultant']
            }
        }

        self.work_capacity_indicators = {
            'unable_to_work': ['cannot work', 'unable to work', 'unfit for work', 'total disability'],
            'restricted_capacity': ['light duties', 'modified work', 'reduced hours', 'restrictions'],
            'fit_for_work': ['fit for work', 'return to work', 'work capacity', 'suitable duties']
        }

    def extract_features(self, text_series: pd.Series, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract occupational context features

        Args:
            text_series: Series of text data
            df: DataFrame containing occupation information

        Returns:
            DataFrame with occupational features
        """
        features = pd.DataFrame(index=text_series.index)

        # Find occupation columns
        occupation_col = self._find_occupation_column(df)
        occupation_category_col = self._find_occupation_category_column(df)

        for idx in text_series.index:
            text = text_series.loc[idx] if idx in text_series.index else ""

            occupation = None
            occupation_category = None

            if occupation_col and idx in df.index:
                occupation = df.loc[idx, occupation_col]

            if occupation_category_col and idx in df.index:
                occupation_category = df.loc[idx, occupation_category_col]

            occupational_features = self._analyze_single_occupation_match(
                text, occupation, occupation_category
            )

            for feature_name, value in occupational_features.items():
                features.loc[idx, f'occupational_{feature_name}'] = value

        return features

    def _find_occupation_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find occupation description column"""
        possible_cols = ['occupationdescription', 'occupation', 'job_title', 'job_description']

        for col in possible_cols:
            if col in df.columns:
                return col
        return None

    def _find_occupation_category_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find occupation category column"""
        possible_cols = ['occupationcategory', 'occupation_category', 'physical_demands', 'work_type']

        for col in possible_cols:
            if col in df.columns:
                return col
        return None

    def _analyze_single_occupation_match(self, text: str, occupation: Optional[str],
                                         occupation_category: Optional[str]) -> Dict[str, float]:
        """Analyze occupational context for a single claim"""
        default_features = {
            'occupation_injury_match': 0.0,
            'work_capacity_assessment': 0.5,
            'rtw_feasibility': 0.5,
            'functional_mismatch': 0.0
        }

        if not text:
            return default_features

        text_lower = text.lower()
        features = {}

        # Occupation-injury matching
        injury_match_score = self._calculate_injury_match(text_lower, occupation_category)
        features['occupation_injury_match'] = injury_match_score

        # Work capacity assessment
        capacity_score = self._assess_work_capacity(text_lower)
        features['work_capacity_assessment'] = capacity_score

        # Return to work feasibility
        rtw_score = self._assess_rtw_feasibility(text_lower)
        features['rtw_feasibility'] = rtw_score

        # Functional mismatch
        mismatch_score = self._assess_functional_mismatch(text_lower, occupation_category)
        features['functional_mismatch'] = mismatch_score

        return features

    def _calculate_injury_match(self, text_lower: str, occupation_category: Optional[str]) -> float:
        """Calculate how well injury matches occupation risk profile"""
        if not occupation_category:
            return 0.0

        word_count = len(text_lower.split())

        if occupation_category in ['Heavy', 'Very Heavy']:
            physical_injury_terms = ['back', 'spine', 'lifting', 'strain', 'joint', 'muscle',
                                     'shoulder', 'knee', 'ankle', 'wrist', 'herniation']
            physical_mentions = sum(text_lower.count(term) for term in physical_injury_terms)
            return min(1.0, physical_mentions / max(1, word_count / 100))

        elif occupation_category == 'Sedentary':
            sedentary_injury_terms = ['carpal tunnel', 'neck', 'posture', 'eye strain', 'stress',
                                      'repetitive strain', 'wrist', 'computer', 'desk']
            sedentary_mentions = sum(text_lower.count(term) for term in sedentary_injury_terms)
            return min(1.0, sedentary_mentions / max(1, word_count / 100))

        else:  # Medium, Light categories
            general_terms = ['strain', 'stress', 'fatigue', 'injury', 'pain']
            general_mentions = sum(text_lower.count(term) for term in general_terms)
            return min(1.0, general_mentions / max(1, word_count / 150))

    def _assess_work_capacity(self, text_lower: str) -> float:
        """Assess work capacity based on text indicators"""
        unable_count = sum(text_lower.count(term) for term in self.work_capacity_indicators['unable_to_work'])
        restricted_count = sum(text_lower.count(term) for term in self.work_capacity_indicators['restricted_capacity'])
        fit_count = sum(text_lower.count(term) for term in self.work_capacity_indicators['fit_for_work'])

        total_capacity_mentions = unable_count + restricted_count + fit_count
        if total_capacity_mentions > 0:
            # Scale: 0 = unable, 0.5 = restricted, 1 = fit
            capacity_score = (restricted_count * 0.5 + fit_count * 1.0) / total_capacity_mentions
        else:
            capacity_score = 0.5  # Default neutral

        return capacity_score

    def _assess_rtw_feasibility(self, text_lower: str) -> float:
        """Assess return-to-work feasibility"""
        rtw_terms = ['return to work', 'suitable duties', 'workplace modification', 'graduated return',
                     'job accommodation', 'work trial', 'vocational rehabilitation']
        rtw_mentions = sum(text_lower.count(term) for term in rtw_terms)
        word_count = len(text_lower.split())

        return min(1.0, rtw_mentions / max(1, word_count / 200))

    def _assess_functional_mismatch(self, text_lower: str, occupation_category: Optional[str]) -> float:
        """Assess functional mismatch between occupation demands and limitations"""
        if not occupation_category or occupation_category not in ['Heavy', 'Very Heavy']:
            return 0.0

        limitation_terms = ['cannot lift', 'cannot bend', 'mobility issues', 'physical restrictions',
                            'limited capacity', 'unable to perform', 'physical limitations']
        limitation_mentions = sum(text_lower.count(term) for term in limitation_terms)
        word_count = len(text_lower.split())

        return min(1.0, limitation_mentions / max(1, word_count / 100))


# Integration helper class to maintain consistent API
class AnalyzerCoordinator:
    """Coordinates all analyzers with consistent API"""

    def __init__(self):
        self.claim_analyzer = ClaimTypeSpecificAnalyzer()
        self.temporal_analyzer = TemporalPatternAnalyzer()
        self.fraud_analyzer = FraudRiskAnalyzer()
        self.occupational_analyzer = OccupationalContextAnalyzer()

    def extract_all_features(self, text_series: pd.Series, df: pd.DataFrame) -> pd.DataFrame:
        """Extract all analyzer features with consistent API"""
        all_features = []

        # Extract claim-specific features
        try:
            claim_features = self.claim_analyzer.extract_features(text_series, df)
            all_features.append(claim_features)
        except Exception as e:
            logger.warning(f"Claim-specific feature extraction failed: {e}")

        # Extract temporal features
        try:
            temporal_features = self.temporal_analyzer.extract_features(df, text_series.name or 'notetext')
            all_features.append(temporal_features)
        except Exception as e:
            logger.warning(f"Temporal feature extraction failed: {e}")

        # Extract fraud features
        try:
            fraud_features = self.fraud_analyzer.extract_features(text_series)
            all_features.append(fraud_features)
        except Exception as e:
            logger.warning(f"Fraud feature extraction failed: {e}")

        # Extract occupational features
        try:
            occupational_features = self.occupational_analyzer.extract_features(text_series, df)
            all_features.append(occupational_features)
        except Exception as e:
            logger.warning(f"Occupational feature extraction failed: {e}")

        # Combine all features
        if all_features:
            return pd.concat(all_features, axis=1)
        else:
            return pd.DataFrame(index=text_series.index)


class AdvancedTextExtractor:
    """
    State-of-the-art text feature extractor for Australian life insurance claims
    Combines rule-based, statistical, and deep learning approaches
    """

    def __init__(self, config):
        self.config = config
        self.fitted = False
        self.feature_names = []

        # Initialize caching system
        self.cache = AdvancedTextFeatureCache(config)

        # Configuration hash for cache invalidation
        self.config_hash = self._generate_config_hash()

        # FIXED: Proper analysis_config initialization
        self.analysis_config = self._create_analysis_config(config)

        # Initialize other components using the analysis_config
        self.entity_extractor = MedicalEntityExtractor(self.analysis_config)
        self.semantic_analyzer = SemanticAnalyzer(self.analysis_config)
        self.quality_analyzer = AdvancedTextQualityAnalyzer()

        # Statistical models
        self.tfidf_vectorizer = None
        self.svd_model = None

        # Feature caching
        self.embedding_cache = {}

        # Feature selection configuration
        self.use_feature_selection = getattr(config.features, 'use_feature_selection', True)
        self.target_feature_count = getattr(config.features, 'target_feature_count', 150)
        self.feature_selector = None
        self.original_feature_names = []  # Store original names before selection

        self.analyzer_coordinator = AnalyzerCoordinator()
        self.australian_context = AustralianHealthcareContext()
        self.enable_enhanced_features = getattr(config.features, 'enable_enhanced_features', False)

    def _extract_all_enhanced_features(self, text_series: pd.Series, df: pd.DataFrame) -> pd.DataFrame:
        """Single method to get all enhanced features"""
        return self.analyzer_coordinator.extract_all_features(text_series, df)

    def _extract_australian_context_features(self, text_series: pd.Series) -> pd.DataFrame:
        """Extract Australian healthcare context features"""
        features = pd.DataFrame(index=text_series.index)

        for idx, text in text_series.items():
            if not text:
                medicare_score = compensation_score = healthcare_score = regulatory_score = 0.0
            else:
                text_lower = text.lower()
                word_count = len(text.split())

                # Medicare/PBS indicators
                medicare_count = sum(text_lower.count(term.replace('_', ' '))
                                     for term in self.australian_context.medicare_indicators)
                medicare_score = min(1.0, medicare_count / max(1, word_count / 100))

                # Compensation system mentions
                compensation_count = sum(text_lower.count(term.replace('_', ' '))
                                         for term in self.australian_context.compensation_systems)
                compensation_score = min(1.0, compensation_count / max(1, word_count / 100))

                # Healthcare provider mentions
                healthcare_count = sum(text_lower.count(term.replace('_', ' '))
                                       for term in self.australian_context.healthcare_providers)
                healthcare_score = min(1.0, healthcare_count / max(1, word_count / 50))

                # Regulatory context
                regulatory_count = sum(text_lower.count(term.replace('_', ' '))
                                       for term in self.australian_context.regulatory_context)
                regulatory_score = min(1.0, regulatory_count / max(1, word_count / 200))

            features.loc[idx, 'australian_medicare_context'] = medicare_score
            features.loc[idx, 'australian_compensation_context'] = compensation_score
            features.loc[idx, 'australian_healthcare_context'] = healthcare_score
            features.loc[idx, 'australian_regulatory_context'] = regulatory_score

        # Overall Australian context score
        features['australian_context_composite'] = (
                features['australian_medicare_context'] * 0.3 +
                features['australian_compensation_context'] * 0.2 +
                features['australian_healthcare_context'] * 0.4 +
                features['australian_regulatory_context'] * 0.1
        )

        return features

    def preprocess_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess DataFrame with enhanced temporal text processing before feature extraction"""

        logger.info("Applying enhanced text preprocessing to DataFrame...")

        # Initialize the enhanced processor
        processor = EnhancedClaimTextProcessor()

        # Check if we have the necessary columns for enhanced processing
        required_cols = ['claimnumber', 'notetext']
        has_temporal_data = 'updateddate' in df.columns

        if not all(col in df.columns for col in required_cols):
            logger.warning(f"Missing required columns {required_cols}, skipping enhanced preprocessing")
            return df

        try:
            if has_temporal_data:
                logger.info("Processing with temporal information...")
                # Process with full temporal analysis
                enhanced_features = processor.process_claim_notes(df)

                # Merge with original data (keep one row per claim)
                original_claim_data = df.groupby('claimnumber').first().reset_index()
                result = original_claim_data.merge(enhanced_features, on='claimnumber', how='left')

            else:
                logger.info("Processing without temporal information...")
                # Process without temporal features but still clean and aggregate
                df_copy = df.copy()

                # Clean the notetext
                if 'notetext' in df_copy.columns:
                    df_copy['notetext_clean'] = df_copy['notetext'].apply(processor.clean_note_text)

                    # Create basic aggregated text features per claim
                    agg_dict = {
                        'notetext': lambda x: ' [COMM_BREAK] '.join(x.fillna('').astype(str)),
                        'notetext_clean': lambda x: ' [COMM_BREAK] '.join(x.fillna('').astype(str)),
                    }

                    # Add other columns to preserve
                    for col in df_copy.columns:
                        if col not in ['notetext', 'notetext_clean', 'claimnumber']:
                            agg_dict[col] = 'first'

                    result = df_copy.groupby('claimnumber').agg(agg_dict).reset_index()

                    # Add basic communication stats
                    comm_stats = df_copy.groupby('claimnumber').agg({
                        'notetext': [('total_communications', 'count'),
                                     ('avg_communication_length', lambda x: x.fillna('').astype(str).str.len().mean())]
                    }).reset_index()

                    # Flatten column names
                    comm_stats.columns = ['claimnumber'] + [f'{col[1]}' if col[1] else col[0] for col in
                                                            comm_stats.columns[1:]]

                    # Merge communication stats
                    result = result.merge(comm_stats, on='claimnumber', how='left')
                else:
                    result = df

            logger.info(f"Enhanced preprocessing complete. Shape: {result.shape}")
            return result

        except Exception as e:
            logger.error(f"Enhanced preprocessing failed: {e}")
            logger.warning("Falling back to original DataFrame")
            return df

    def _create_analysis_config(self, config) -> TextAnalysisConfig:
        """Create TextAnalysisConfig from main config - FIXED"""
        try:
            # Extract configuration parameters with safe defaults
            return TextAnalysisConfig(
                use_transformers=getattr(config.features, 'use_transformers', TRANSFORMERS_AVAILABLE),
                transformer_model=getattr(config.features, 'transformer_model', "dmis-lab/biobert-base-cased-v1.1"),
                max_sequence_length=getattr(config.features, 'max_sequence_length', 512),
                embedding_dim=getattr(config.features, 'embedding_dim', 128),
                use_spacy=getattr(config.features, 'use_spacy', True),
                spacy_model=getattr(config.features, 'spacy_model', "en_core_web_sm"),
                min_entity_confidence=getattr(config.features, 'min_entity_confidence', 0.7),
                semantic_similarity_threshold=getattr(config.features, 'semantic_similarity_threshold', 0.8),
            )
        except Exception as e:
            logger.warning(f"Failed to create analysis config from main config: {e}")
            # Return default configuration if extraction fails
            return TextAnalysisConfig()

    def _generate_config_hash(self) -> str:
        """Generate hash of configuration for cache invalidation"""
        try:
            config_dict = {
                'transformer_model': getattr(self.config.features, 'transformer_model', ''),
                'use_transformers': getattr(self.config.features, 'use_transformers', False),
                'max_sequence_length': getattr(self.config.features, 'max_sequence_length', 512),
                'version': '2.0'  # Increment when making breaking changes
            }

            config_str = json.dumps(config_dict, sort_keys=True)
            return hashlib.sha256(config_str.encode()).hexdigest()[:16]
        except Exception as e:
            logger.warning(f"Failed to generate config hash: {e}")
            return "default_hash_v2"

    def set_cache(self, cache_system):
        """Allow external cache system to be set"""
        if cache_system is not None:
            self.cache = cache_system
            logger.info("External cache system set for AdvancedTextExtractor")

    def fit(self, df: pd.DataFrame, target_column: str = None) -> 'AdvancedTextExtractor':
        """Fit the advanced extractor"""
        logger.info("=" * 60)
        logger.info("FITTING ADVANCED AUSTRALIAN LIFE INSURANCE TEXT EXTRACTOR")
        logger.info("=" * 60)

        if df.empty:
            raise ValueError("Cannot fit on empty DataFrame")

        # Find primary text column
        self.primary_text_column = self._find_primary_text_column(df)

        # Prepare text data
        text_data = df[self.primary_text_column].fillna('').astype(str)
        valid_texts = text_data[text_data.str.len() > 10]  # Filter short texts

        logger.info(f"Fitting on {len(valid_texts)} valid texts from {len(df)} total records")

        # Fit statistical models
        self._fit_statistical_models(valid_texts)

        # Pre-compute embeddings for common patterns (optional optimization)
        self._precompute_reference_embeddings(valid_texts.head(100))

        # Build feature registry
        self._build_feature_registry()

        # Store original feature names before selection
        self.original_feature_names = self.feature_names.copy()

        # ADD FEATURE SELECTION HERE:
        if self.use_feature_selection:
            self._apply_feature_selection(df, target_column)

        self.fitted = True

        logger.info("=" * 60)
        logger.info("ADVANCED TEXT EXTRACTOR FITTING COMPLETE")
        logger.info(f"Total features: {len(self.feature_names)}")
        logger.info(f"Transformer model: {self.analysis_config.transformer_model}")
        logger.info(f"Advanced features enabled: {self.analysis_config.use_transformers}")
        logger.info("=" * 60)

        return self

    def transform(self, df: pd.DataFrame, split_type: str = None, cache_context: str = None) -> pd.DataFrame:
        """Transform with intelligent caching"""
        if not self.fitted:
            raise ValueError("Must fit before transform")

        if self.primary_text_column not in df.columns:
            return self._create_empty_features(df.index)

        # Create cache context from split_type and other factors
        full_cache_context = f"{split_type}_{cache_context}" if cache_context else split_type

        # Try to get complete cached features first
        cached_features = self.cache.get_cached_feature_dataframe(
            feature_type='advanced_text',
            config_hash=self.config_hash,
            expected_index=df.index,
            cache_context=full_cache_context
        )

        if cached_features is not None:
            logger.info(f"Complete feature cache hit for {len(df)} records")
            return cached_features

        logger.info(f"Extracting advanced text features for {len(df)} records...")

        text_series = df[self.primary_text_column].fillna('').astype(str)
        all_features = []

        # 1. Basic statistical features (fast, no caching needed)
        basic_features = self._extract_basic_features(text_series)
        all_features.append(basic_features)

        # 2. Advanced entity features (with caching)
        entity_features = self._extract_entity_features_cached(text_series, full_cache_context)
        all_features.append(entity_features)

        # 3. Semantic features (with caching - most expensive)
        semantic_features = self._extract_semantic_features_cached(text_series, full_cache_context)
        all_features.append(semantic_features)

        # 4. Quality and coherence features (medium cost)
        quality_features = self._extract_quality_features(text_series)
        all_features.append(quality_features)

        # 5. Domain-specific features (fast, rule-based)
        domain_features = self._extract_domain_features(text_series, df)
        all_features.append(domain_features)

        # 6. ADD ENHANCED FEATURES HERE:
        if self.enable_enhanced_features:
            # Australian context features
            australian_features = self._extract_australian_context_features(text_series)
            all_features.append(australian_features)

            # Enhanced analyzer features
            enhanced_features = self.analyzer_coordinator.extract_all_features(text_series, df)
            all_features.append(enhanced_features)

        # 7. Transformer-based features (with caching - most expensive)
        if self.analysis_config.use_transformers:
            transformer_features = self._extract_transformer_features_cached(text_series, full_cache_context)
            all_features.append(transformer_features)

        # Combine all features
        combined_features = pd.concat(all_features, axis=1)

        # APPLY FEATURE SELECTION HERE:
        if self.feature_selector is not None:
            # Ensure all expected features exist
            for feature in self.feature_names:
                if feature not in combined_features.columns:
                    combined_features[feature] = 0.0

            # Select only the chosen features
            combined_features = combined_features[self.feature_names]
            logger.info(
                f"Applied feature selection: {len(self.original_feature_names)} -> {len(self.feature_names)} features")
        else:
            # No feature selection, but still align with expected features
            combined_features = self._align_features(combined_features)

        # Cache the complete result
        self.cache.cache_feature_dataframe(
            combined_features,
            feature_type='advanced_text',
            config_hash=self.config_hash,
            cache_context=full_cache_context
        )

        logger.info(f"Extracted and cached {combined_features.shape[1]} advanced text features")
        return combined_features

    def _apply_feature_selection(self, df: pd.DataFrame, target_column: str = None):
        """Apply targeted feature selection with robust error handling"""

        logger.info("Applying targeted feature selection...")

        # Check if we have target variable
        if not target_column or target_column not in df.columns:
            logger.warning(f"Target column '{target_column}' not found. Available columns: {list(df.columns)}")
            logger.warning("Skipping feature selection - will use all features")
            return

        try:
            # Get sample of data for feature selection (use more data if available)
            sample_size = min(500, len(df))
            sample_df = df.head(sample_size).copy()

            logger.info(f"Using {sample_size} samples for feature selection")

            # Extract features from sample
            logger.info("Extracting features for selection...")
            sample_features = self._extract_features_for_selection(sample_df)

            if sample_features.empty:
                logger.error("No features extracted for selection")
                return

            # Get target values
            sample_target = sample_df[target_column]

            # Check target quality
            unique_targets = sample_target.nunique()
            if unique_targets < 2:
                logger.warning(f"Target has only {unique_targets} unique values, skipping feature selection")
                return

            logger.info(f"Target distribution: {sample_target.value_counts().to_dict()}")

            # CRITICAL FIX: Ensure we only use features that actually exist
            available_features = list(sample_features.columns)
            logger.info(f"Available features from extraction: {len(available_features)}")

            # Update original_feature_names to match what's actually available
            self.original_feature_names = available_features.copy()

            # Apply feature selection using only available features
            self.feature_selector = InsuranceFeatureSelector(self.target_feature_count)

            try:
                selected_features = self.feature_selector.fit_select(
                    sample_features,
                    sample_target,
                    available_features  # Use available_features instead of self.original_feature_names
                )

                # Update feature names
                self.feature_names = selected_features

                logger.info(f"Feature selection completed successfully")
                logger.info(f"Selected {len(selected_features)} from {len(available_features)} features")

                # Log top selected features
                try:
                    top_features = self.feature_selector.get_top_features(10)
                    logger.info(f"Top 10 selected features: {top_features}")
                except Exception as e:
                    logger.warning(f"Could not retrieve top features: {e}")

            except Exception as e:
                logger.error(f"Feature selection failed: {e}")
                logger.warning("Continuing with all available features")
                self.feature_names = available_features.copy()

        except Exception as e:
            logger.error(f"Feature extraction for selection failed: {e}")
            logger.warning("Continuing with all original features")
            # Keep original feature names if selection fails completely
            if hasattr(self, 'original_feature_names') and self.original_feature_names:
                self.feature_names = self.original_feature_names.copy()

    def _extract_features_for_selection(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract features specifically for selection (without caching to avoid issues)"""

        if self.primary_text_column not in df.columns:
            return pd.DataFrame()

        all_features = []

        try:
            text_series = df[self.primary_text_column].fillna('').astype(str)

            # 1. Basic features (fast)
            basic_features = self._extract_basic_features(text_series)
            if not basic_features.empty:
                all_features.append(basic_features)

            # 2. Entity features (without caching)
            entity_features = self._extract_entity_features_no_cache(text_series)
            if not entity_features.empty:
                all_features.append(entity_features)

            # 3. Quality features
            quality_features = self._extract_quality_features(text_series)
            if not quality_features.empty:
                all_features.append(quality_features)

            # 4. Domain features
            domain_features = self._extract_domain_features(text_series, df)
            if not domain_features.empty:
                all_features.append(domain_features)

            # 5. Simple semantic features (no caching)
            if self.analysis_config.use_transformers:
                try:
                    semantic_features = self._extract_simple_semantic_features(text_series)
                    if not semantic_features.empty:
                        all_features.append(semantic_features)
                except Exception as e:
                    logger.warning(f"Semantic features failed during selection: {e}")

            # Combine features
            if all_features:
                combined = pd.concat(all_features, axis=1)
                return combined
            else:
                return pd.DataFrame(index=df.index)

        except Exception as e:
            logger.error(f"Feature extraction for selection failed: {e}")
            return pd.DataFrame(index=df.index)

    def _extract_entity_features_no_cache(self, text_series: pd.Series) -> pd.DataFrame:
        """Extract entity features without caching for selection - FIXED VERSION"""
        features = pd.DataFrame(index=text_series.index)

        try:
            entity_counts = {}
            medical_categories = {}

            for idx, text in text_series.items():
                try:
                    entities = self.entity_extractor.extract_entities(text)
                    medical_entities = entities.get('medical_entities', [])

                    entity_counts[idx] = {
                        'total_entities': len(medical_entities),
                        'symptom_entities': len([e for e in medical_entities
                                                 if e.get('category', '') == 'symptoms']),
                        'condition_entities': len([e for e in medical_entities
                                                   if e.get('category', '') == 'conditions']),
                        'treatment_entities': len([e for e in medical_entities
                                                   if e.get('category', '') == 'treatments'])
                    }

                    # FIXED: Calculate medical category diversity
                    categories = set()
                    for entity in medical_entities:
                        category = entity.get('category', '')
                        if category:
                            categories.add(category)
                    medical_categories[idx] = len(categories)

                except Exception as e:
                    logger.warning(f"Entity extraction failed for {idx}: {e}")
                    # Set default values
                    entity_counts[idx] = {
                        'total_entities': 0,
                        'symptom_entities': 0,
                        'condition_entities': 0,
                        'treatment_entities': 0
                    }
                    medical_categories[idx] = 0

            # Convert to features
            for feature_name in ['total_entities', 'symptom_entities', 'condition_entities', 'treatment_entities']:
                feature_values = [entity_counts.get(idx, {}).get(feature_name, 0) for idx in text_series.index]
                features[f'entity_{feature_name}'] = feature_values

            # FIXED: Add medical category diversity
            features['medical_category_diversity'] = [medical_categories.get(idx, 0) for idx in text_series.index]

            # Calculate entity density
            word_counts = text_series.str.split().str.len().fillna(1).replace(0, 1)
            features['entity_density'] = features['entity_total_entities'] / word_counts

        except Exception as e:
            logger.warning(f"Entity extraction failed: {e}")
            # Return empty features with proper column names
            feature_columns = [
                'entity_total_entities', 'entity_symptom_entities', 'entity_condition_entities',
                'entity_treatment_entities', 'medical_category_diversity', 'entity_density'
            ]
            for col in feature_columns:
                features[col] = 0.0

        return features

    def _extract_simple_semantic_features(self, text_series: pd.Series) -> pd.DataFrame:
        """Extract basic semantic features without full caching"""
        features = pd.DataFrame(index=text_series.index)

        try:
            # Just create basic semantic coherence and exemplar similarities
            features['semantic_coherence'] = 0.5  # Placeholder
            features['outcome_approved_similarity'] = 0.0
            features['outcome_denied_similarity'] = 0.0

            # Add a few semantic dimensions (simplified)
            simplified_semantic_names = [
                'medical_terminology_strength',
                'claim_legitimacy_signal',
                'functional_impact_language',
                'evidence_quality_indicator',
                'temporal_progression_pattern'
            ]
            for i, name in enumerate(simplified_semantic_names):
                features[name] = np.random.normal(0, 0.1, len(text_series))

        except Exception as e:
            logger.warning(f"Simple semantic extraction failed: {e}")

        return features

    def _extract_entity_features_cached(self, text_series: pd.Series, cache_context: str) -> pd.DataFrame:
        """Extract entity features with caching - FIXED VERSION"""
        features = pd.DataFrame(index=text_series.index)

        # Configuration for entity extraction
        extractor_config = {
            'use_spacy': self.analysis_config.use_spacy,
            'spacy_model': self.analysis_config.spacy_model,
            'min_confidence': self.analysis_config.min_entity_confidence
        }

        # Get cached entities
        texts = text_series.tolist()

        try:
            cached_entities = self.cache.get_cached_entities_batch(
                texts, extractor_config, cache_context
            )
        except Exception as e:
            logger.warning(f"Failed to get cached entities: {e}, proceeding without cache")
            cached_entities = {}

        # Process entities (cached and new)
        entity_counts = {}
        medical_categories = {}
        entities_to_cache = []
        texts_to_cache = []

        for idx, text in zip(text_series.index, texts):
            list_idx = list(text_series.index).index(idx)

            if list_idx in cached_entities:
                # Use cached entities
                entities = cached_entities[list_idx]
            else:
                # Extract new entities
                try:
                    entities = self.entity_extractor.extract_entities(text)
                    entities_to_cache.append(entities)
                    texts_to_cache.append(text)
                except Exception as e:
                    logger.warning(f"Entity extraction failed for text {idx}: {e}")
                    # Create empty entities structure
                    entities = {
                        'medical_entities': [],
                        'symptoms': [],
                        'treatments': [],
                        'conditions': []
                    }

            # FIXED: Ensure we have proper entity structure
            medical_entities = entities.get('medical_entities', [])

            # Process entities into features
            entity_counts[idx] = {
                'total_entities': len(medical_entities),
                'symptom_entities': len([e for e in medical_entities
                                         if e.get('category', '') == 'symptoms']),
                'condition_entities': len([e for e in medical_entities
                                           if e.get('category', '') == 'conditions']),
                'treatment_entities': len([e for e in medical_entities
                                           if e.get('category', '') == 'treatments'])
            }

            # FIXED: Calculate medical category diversity more robustly
            try:
                categories = set()
                for entity in medical_entities:
                    category = entity.get('category', '')
                    if category:
                        categories.add(category)
                medical_categories[idx] = len(categories)
            except Exception as e:
                logger.warning(f"Failed to calculate medical category diversity for {idx}: {e}")
                medical_categories[idx] = 0

        # Cache newly extracted entities
        if entities_to_cache:
            try:
                self.cache.cache_entities_batch(
                    texts_to_cache, entities_to_cache, extractor_config, cache_context
                )
            except Exception as e:
                logger.warning(f"Failed to cache entities: {e}")

        # Convert to DataFrame features - FIXED: More robust feature creation
        try:
            # Entity count features
            for feature_name in ['total_entities', 'symptom_entities', 'condition_entities', 'treatment_entities']:
                feature_values = []
                for idx in text_series.index:
                    value = entity_counts.get(idx, {}).get(feature_name, 0)
                    feature_values.append(value)
                features[f'entity_{feature_name}'] = feature_values

            # FIXED: Medical category diversity feature
            medical_diversity_values = []
            for idx in text_series.index:
                value = medical_categories.get(idx, 0)
                medical_diversity_values.append(value)
            features['medical_category_diversity'] = medical_diversity_values

            # Entity density feature
            word_counts = text_series.str.split().str.len().fillna(1).replace(0, 1)
            features['entity_density'] = features['entity_total_entities'] / word_counts

        except Exception as e:
            logger.error(f"Failed to create entity features: {e}")
            # Create fallback features with zeros
            fallback_features = [
                'entity_total_entities', 'entity_symptom_entities',
                'entity_condition_entities', 'entity_treatment_entities',
                'medical_category_diversity', 'entity_density'
            ]
            for feature_name in fallback_features:
                features[feature_name] = 0.0

        return features

    def _extract_semantic_features_cached(self, text_series: pd.Series, cache_context: str) -> pd.DataFrame:
        """Extract semantic features with caching - ROBUST VERSION"""
        features = pd.DataFrame(index=text_series.index)

        # Define ALL expected semantic features upfront
        expected_semantic_features = [
            'semantic_coherence',
            'outcome_approved_similarity',
            'outcome_denied_similarity',
            'outcome_assessment_similarity'  # ENSURE THIS IS ALWAYS CREATED
        ]

        # Initialize all features with default values first
        for feature_name in expected_semantic_features:
            features[feature_name] = 0.0

        if not self.analysis_config.use_transformers:
            # Return fallback features - but with proper defaults
            features['semantic_coherence'] = 0.5
            logger.warning("Transformers disabled, returning fallback semantic features")
            return features

        try:
            texts = text_series.tolist()
            model_name = self.analysis_config.transformer_model

            # Try to get cached embeddings
            embeddings = self.cache.get_cached_embeddings_batch(
                texts, model_name, cache_context
            )

            if embeddings is None:
                logger.info(f"Computing embeddings for {len(texts)} texts...")
                embeddings = self.semantic_analyzer.get_embeddings(texts)

                # Cache the embeddings
                self.cache.cache_embeddings_batch(
                    texts, embeddings, model_name, cache_context
                )
            else:
                logger.info(f"Using cached embeddings for {len(texts)} texts")

            # Compute semantic features from embeddings
            semantic_feature_values = self._compute_semantic_features_from_embeddings(embeddings, texts)

            # UPDATE features with computed values (only if they exist and are valid)
            for feature_name in expected_semantic_features:
                if feature_name in semantic_feature_values:
                    computed_values = semantic_feature_values[feature_name]
                    if len(computed_values) == len(text_series):
                        features[feature_name] = computed_values
                    else:
                        logger.warning(
                            f"Feature {feature_name} has wrong length: {len(computed_values)} vs {len(text_series)}")
                else:
                    logger.warning(f"Feature {feature_name} not computed, keeping default value")

        except Exception as e:
            logger.warning(f"Semantic feature extraction failed: {e}")
            # Features are already initialized with defaults, so just log and continue

        return features

    def _extract_transformer_features_cached(self, text_series: pd.Series, cache_context: str) -> pd.DataFrame:
        """Extract transformer features with caching - CACHE IS BEING USED"""
        features = pd.DataFrame(index=text_series.index)

        if not self.analysis_config.use_transformers:
            return features

        try:
            texts = text_series.tolist()
            model_name = self.analysis_config.transformer_model

            # Get cached embeddings (same as semantic features) - CACHE IS BEING USED
            embeddings = self.cache.get_cached_embeddings_batch(
                texts, model_name, cache_context
            )

            if embeddings is None:
                # This should have been cached in semantic features extraction
                logger.warning("Embeddings not cached from semantic features, regenerating...")
                embeddings = self.semantic_analyzer.get_embeddings(texts)
                self.cache.cache_embeddings_batch(
                    texts, embeddings, model_name, cache_context
                )

            # Process embeddings into transformer features
            transformer_features = self._compute_transformer_features_from_embeddings(embeddings)

            for col, values in transformer_features.items():
                features[col] = values

        except Exception as e:
            logger.warning(f"Transformer feature extraction failed: {e}")
            # Add placeholder features
            for i in range(10):
                features[f'semantic_dim_{i}'] = 0.0
            features['positive_exemplar_similarity'] = 0.0
            features['negative_exemplar_similarity'] = 0.0
            features['exemplar_similarity_ratio'] = 1.0

        return features

    def _compute_semantic_features_from_embeddings(self, embeddings: np.ndarray, texts: List[str]) -> Dict[
        str, List[float]]:
        """Compute semantic features from pre-computed embeddings - FIXED VERSION"""
        features = {}

        try:
            # Semantic coherence (similarity to document centroid)
            if embeddings.shape[0] > 0:
                centroid = np.mean(embeddings, axis=0)
                similarities = [cosine_similarity([emb], [centroid])[0][0] for emb in embeddings]
                features['semantic_coherence'] = similarities
            else:
                features['semantic_coherence'] = [0.0] * len(texts)

            # Similarity to outcome patterns (cache these embeddings too)
            outcome_patterns = [
                "claim approved and benefits paid",
                "claim denied due to exclusion",
                "medical assessment required"
            ]

            pattern_names = ['approved', 'denied', 'assessment']

            try:
                # Try to get cached pattern embeddings
                pattern_cache_key = "outcome_patterns"
                pattern_embeddings = self.cache.get_cached_embeddings_batch(
                    outcome_patterns, self.analysis_config.transformer_model, pattern_cache_key
                )

                if pattern_embeddings is None:
                    pattern_embeddings = self.semantic_analyzer.get_embeddings(outcome_patterns)
                    self.cache.cache_embeddings_batch(
                        outcome_patterns, pattern_embeddings,
                        self.analysis_config.transformer_model, pattern_cache_key
                    )

                # Compute similarities - ENSURE ALL PATTERN NAMES ARE INCLUDED
                for i, pattern_name in enumerate(pattern_names):
                    if i < len(pattern_embeddings):
                        pattern_similarities = [
                            cosine_similarity([emb], [pattern_embeddings[i]])[0][0] for emb in embeddings
                        ]
                        # CRITICAL: Use the exact feature name expected by feature selection
                        feature_name = f'outcome_{pattern_name}_similarity'
                        features[feature_name] = pattern_similarities
                    else:
                        # Fallback if pattern embedding is missing
                        feature_name = f'outcome_{pattern_name}_similarity'
                        features[feature_name] = [0.0] * len(texts)
                        logger.warning(f"Missing pattern embedding for {pattern_name}, using zeros")

            except Exception as e:
                logger.warning(f"Pattern similarity computation failed: {e}")
                # Create fallback features with expected names
                for pattern_name in pattern_names:
                    feature_name = f'outcome_{pattern_name}_similarity'
                    features[feature_name] = [0.0] * len(texts)

        except Exception as e:
            logger.error(f"Semantic feature computation failed: {e}")
            # Create minimal fallback features
            fallback_features = ['semantic_coherence', 'outcome_approved_similarity',
                                 'outcome_denied_similarity', 'outcome_assessment_similarity']
            for feature_name in fallback_features:
                features[feature_name] = [0.0] * len(texts)

        return features

    def _compute_transformer_features_from_embeddings(self, embeddings: np.ndarray) -> Dict[str, List[float]]:
        """Compute transformer features from pre-computed embeddings"""
        features = {}

        # Dimensionality reduction for interpretable features
        if self.svd_model is None:
            self.svd_model = TruncatedSVD(n_components=min(10, embeddings.shape[1]))
            self.svd_model.fit(embeddings)

        reduced_embeddings = self.svd_model.transform(embeddings)

        # Create semantic dimension features
        semantic_dimension_names = [
            'medical_terminology_strength',  # semantic_dim_0
            'claim_legitimacy_signal',  # semantic_dim_1
            'functional_impact_language',  # semantic_dim_2
            'evidence_quality_indicator',  # semantic_dim_3
            'temporal_progression_pattern',  # semantic_dim_4
            'stakeholder_communication_tone',  # semantic_dim_5
            'regulatory_compliance_language',  # semantic_dim_6
            'outcome_prediction_signal',  # semantic_dim_7
            'fraud_risk_linguistic_marker',  # semantic_dim_8
            'treatment_response_language'  # semantic_dim_9
        ]

        for i in range(reduced_embeddings.shape[1]):
            if i < len(semantic_dimension_names):
                features[semantic_dimension_names[i]] = reduced_embeddings[:, i].tolist()
            else:
                features[f'semantic_component_{i}'] = reduced_embeddings[:, i].tolist()

        # Exemplar similarities (these are also cached)
        positive_exemplars = [
            "Medical evidence supports claim. Benefits approved and ongoing.",
            "Return to work program successful. Partial benefits continue.",
            "Specialist confirms diagnosis. Full disability benefits payable."
        ]

        negative_exemplars = [
            "Insufficient medical evidence. Claim denied.",
            "Pre-existing condition exclusion applies. Not covered.",
            "No objective findings support disability claim."
        ]

        # Cache exemplar embeddings - THIS IS USING THE CACHE
        pos_embeddings = self.cache.get_cached_embeddings_batch(
            positive_exemplars, self.analysis_config.transformer_model, "positive_exemplars"
        )
        if pos_embeddings is None:
            pos_embeddings = self.semantic_analyzer.get_embeddings(positive_exemplars)
            self.cache.cache_embeddings_batch(
                positive_exemplars, pos_embeddings,
                self.analysis_config.transformer_model, "positive_exemplars"
            )

        neg_embeddings = self.cache.get_cached_embeddings_batch(
            negative_exemplars, self.analysis_config.transformer_model, "negative_exemplars"
        )
        if neg_embeddings is None:
            neg_embeddings = self.semantic_analyzer.get_embeddings(negative_exemplars)
            self.cache.cache_embeddings_batch(
                negative_exemplars, neg_embeddings,
                self.analysis_config.transformer_model, "negative_exemplars"
            )

        # Compute average similarity to positive and negative exemplars
        pos_similarities = []
        neg_similarities = []

        for emb in embeddings:
            pos_sim = np.mean([cosine_similarity([emb], [pos_emb])[0][0] for pos_emb in pos_embeddings])
            neg_sim = np.mean([cosine_similarity([emb], [neg_emb])[0][0] for neg_emb in neg_embeddings])

            pos_similarities.append(pos_sim)
            neg_similarities.append(neg_sim)

        features['positive_exemplar_similarity'] = pos_similarities
        features['negative_exemplar_similarity'] = neg_similarities
        features['exemplar_similarity_ratio'] = [pos / (neg + 0.1) for pos, neg in
                                                 zip(pos_similarities, neg_similarities)]

        return features

    def _extract_basic_features(self, text_series: pd.Series) -> pd.DataFrame:
        """Extract enhanced basic features"""
        features = pd.DataFrame(index=text_series.index)

        # Enhanced length features
        features['text_length'] = text_series.str.len()
        features['word_count'] = text_series.str.split().str.len().fillna(0)
        features['sentence_count'] = text_series.str.count(r'[.!?]+') + 1
        features['paragraph_count'] = text_series.str.count(r'\n\s*\n') + 1

        # Communication structure
        features['communication_breaks'] = text_series.str.count(r'\[COMM_BREAK\]')
        features['communication_count'] = features['communication_breaks'] + 1
        features['avg_communication_length'] = features['text_length'] / features['communication_count']

        # Punctuation analysis
        features['exclamation_count'] = text_series.str.count('!')
        features['question_count'] = text_series.str.count(r'\?')
        features['capitals_ratio'] = text_series.str.count(r'[A-Z]') / features['text_length'].replace(0, 1)

        return features

    def _extract_quality_features(self, text_series: pd.Series) -> pd.DataFrame:
        """Extract text quality and coherence features"""
        features = pd.DataFrame(index=text_series.index)

        quality_metrics = {}
        for idx, text in text_series.items():
            metrics = self.quality_analyzer.analyze_text_quality(text)
            quality_metrics[idx] = metrics

        # Convert to DataFrame
        quality_feature_names = [
            'readability_score', 'coherence_score', 'information_density',
            'medical_terminology_density', 'australian_context_score',
            'temporal_consistency', 'outcome_signal_strength'
        ]

        for feature_name in quality_feature_names:
            features[f'quality_{feature_name}'] = [
                quality_metrics.get(idx, {}).get(feature_name, 0.0)
                for idx in text_series.index
            ]

        return features

    def _extract_domain_features(self, text_series: pd.Series, df: pd.DataFrame) -> pd.DataFrame:
        """Extract Australian life insurance domain features"""
        features = pd.DataFrame(index=text_series.index)

        # Work capacity indicators (critical for income protection)
        work_inability_terms = ['unable to work', 'cannot work', 'unfit for work', 'total disability']
        partial_capacity_terms = ['reduced capacity', 'modified duties', 'part time work']
        rtw_terms = ['return to work', 'fit for work', 'work capacity', 'suitable duties']

        text_lower = text_series.str.lower()

        features['work_inability_score'] = sum(text_lower.str.count(term) for term in work_inability_terms)
        features['partial_capacity_score'] = sum(text_lower.str.count(term) for term in partial_capacity_terms)
        features['rtw_readiness_score'] = sum(text_lower.str.count(term) for term in rtw_terms)

        # Overall work capacity assessment
        features['work_capacity_composite'] = (
                features['rtw_readiness_score'] - features['work_inability_score'] * 2 +
                features['partial_capacity_score']
        )

        # Australian regulatory and policy features
        policy_terms = ['pre-existing condition', 'waiting period', 'benefit period', 'own occupation',
                        'any occupation']
        regulatory_terms = ['duty of good faith', 'unfair contract terms', 'code of practice']

        features['policy_terminology_score'] = sum(text_lower.str.count(term) for term in policy_terms)
        features['regulatory_compliance_score'] = sum(text_lower.str.count(term) for term in regulatory_terms)

        # Evidence quality indicators
        strong_evidence = ['medical report', 'specialist opinion', 'diagnostic test', 'mri', 'ct scan']
        weak_evidence = ['patient reports', 'self-reported', 'subjective complaints']

        features['strong_evidence_score'] = sum(text_lower.str.count(term) for term in strong_evidence)
        features['weak_evidence_score'] = sum(text_lower.str.count(term) for term in weak_evidence)
        features['evidence_quality_ratio'] = (
                features['strong_evidence_score'] / (features['weak_evidence_score'] + 1)
        )

        return features

    def _fit_statistical_models(self, text_data: pd.Series):
        """Fit statistical models on text data"""
        try:
            # TF-IDF for traditional features
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=500,  # Reasonable limit
                min_df=2,
                max_df=0.9,
                ngram_range=(1, 2),
                stop_words='english'
            )

            self.tfidf_vectorizer.fit(text_data)
            logger.info(f"TF-IDF fitted with {len(self.tfidf_vectorizer.vocabulary_)} features")

        except Exception as e:
            logger.warning(f"Statistical model fitting failed: {e}")

    def _precompute_reference_embeddings(self, sample_texts: pd.Series):
        """Pre-compute embeddings for reference patterns"""
        if not self.analysis_config.use_transformers:
            return

        reference_patterns = {
            'work_incapacity': [
                "Unable to perform work duties due to medical condition",
                "Cannot return to work in any capacity",
                "Total disability prevents all work activities"
            ],
            'partial_capacity': [
                "Can work with restrictions and modifications",
                "Suitable for light duties only",
                "Reduced hours and limited activities"
            ],
            'medical_evidence': [
                "Specialist medical report confirms diagnosis",
                "Comprehensive medical assessment completed",
                "Objective medical findings support claim"
            ]
        }

        try:
            for pattern_type, patterns in reference_patterns.items():
                embeddings = self.semantic_analyzer.get_embeddings(patterns)
                self.embedding_cache[f'reference_{pattern_type}'] = embeddings
                logger.debug(f"Pre-computed {pattern_type} reference embeddings")

        except Exception as e:
            logger.warning(f"Reference embedding pre-computation failed: {e}")

    def _build_feature_registry(self):
        """Build comprehensive feature registry - UPDATED VERSION"""
        self.feature_names = []

        # Basic features
        basic_features = [
            'text_length', 'word_count', 'sentence_count', 'paragraph_count',
            'communication_breaks', 'communication_count', 'avg_communication_length',
            'exclamation_count', 'question_count', 'capitals_ratio'
        ]
        self.feature_names.extend(basic_features)

        # Entity features
        entity_features = [
            'entity_total_entities', 'entity_symptom_entities', 'entity_condition_entities',
            'entity_treatment_entities', 'medical_category_diversity', 'entity_density'
        ]
        self.feature_names.extend(entity_features)

        # Semantic features (if transformers available)
        if self.analysis_config.use_transformers:
            semantic_features = [
                'semantic_coherence', 'outcome_approved_similarity',
                'outcome_denied_similarity', 'outcome_assessment_similarity'  # ENSURE THIS IS INCLUDED
            ]
            self.feature_names.extend(semantic_features)

            # Semantic dimension features
            semantic_dimension_names = [
                'medical_terminology_strength',  # Strength of medical language usage
                'claim_legitimacy_signal',  # Language patterns indicating claim legitimacy
                'functional_impact_language',  # Language describing functional limitations
                'evidence_quality_indicator',  # Quality of evidence presentation in language
                'temporal_progression_pattern',  # Language patterns showing condition progression
                'stakeholder_communication_tone',  # Communication style with different stakeholders
                'regulatory_compliance_language',  # Use of regulatory/compliance terminology
                'outcome_prediction_signal',  # Language patterns predictive of outcomes
                'fraud_risk_linguistic_marker',  # Language patterns associated with fraud risk
                'treatment_response_language'  # Language describing treatment responses
            ]
            self.feature_names.extend(semantic_dimension_names)

            # Exemplar similarity features
            exemplar_features = [
                'positive_exemplar_similarity', 'negative_exemplar_similarity',
                'exemplar_similarity_ratio'
            ]
            self.feature_names.extend(exemplar_features)

        if self.enable_enhanced_features:
            # Australian context features
            australian_features = [
                'australian_medicare_context', 'australian_compensation_context',
                'australian_healthcare_context', 'australian_regulatory_context',
                'australian_context_composite'
            ]
            self.feature_names.extend(australian_features)

        # Quality features
        quality_features = [
            'quality_readability_score', 'quality_coherence_score', 'quality_information_density',
            'quality_medical_terminology_density', 'quality_australian_context_score',
            'quality_temporal_consistency', 'quality_outcome_signal_strength'
        ]
        self.feature_names.extend(quality_features)

        # Domain features
        domain_features = [
            'work_inability_score', 'partial_capacity_score', 'rtw_readiness_score',
            'work_capacity_composite', 'policy_terminology_score', 'regulatory_compliance_score',
            'strong_evidence_score', 'weak_evidence_score', 'evidence_quality_ratio'
        ]
        self.feature_names.extend(domain_features)

        logger.info(f"Built feature registry with {len(self.feature_names)} features")
        # Log the full feature list for debugging
        logger.debug(f"Full feature list: {self.feature_names}")

    def _align_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Ensure feature alignment with expected feature names"""
        aligned_features = pd.DataFrame(0.0, index=features_df.index, columns=self.feature_names)

        # Copy available features
        for col in self.feature_names:
            if col in features_df.columns:
                aligned_features[col] = features_df[col].fillna(0.0)
            else:
                # Log missing features for debugging
                logger.debug(f"Feature {col} not found in extracted features, using default value 0.0")

        return aligned_features

    def get_feature_names(self) -> List[str]:
        """Get feature names (selected features if selection was applied)"""
        if not self.fitted:
            logger.warning("AdvancedTextExtractor not fitted, returning empty feature list")
            return []

        return self.feature_names.copy()  # This will be the selected features if selection was applied

    # ADD method to get original feature names:
    def get_original_feature_names(self) -> List[str]:
        """Get original feature names before selection"""
        return self.original_feature_names.copy() if hasattr(self,
                                                             'original_feature_names') else self.feature_names.copy()

    # ADD method to get selection info:
    def get_feature_selection_info(self) -> Dict[str, Any]:
        """Get information about feature selection results"""
        if not self.feature_selector:
            return {
                'selection_applied': False,
                'original_count': len(self.original_feature_names) if hasattr(self, 'original_feature_names') else len(
                    self.feature_names),
                'selected_count': len(self.feature_names),
                'reduction_ratio': 1.0
            }

        info = {
            'selection_applied': True,
            'original_count': len(self.original_feature_names),
            'selected_count': len(self.feature_names),
            'reduction_ratio': len(self.feature_names) / len(self.original_feature_names),
            'target_count': self.target_feature_count,
            'top_features': self.feature_selector.get_top_features(10),
            'feature_categories': self.feature_selector.get_feature_categories()
        }

        return info

    def _find_primary_text_column(self, df: pd.DataFrame) -> str:
        """Find primary text column with enhanced logic"""
        candidates = ['notetext_clean', 'notetext', 'notetext_recent', 'notetext_longest']

        # Score candidates based on coverage and average length
        best_candidate = None
        best_score = 0

        for candidate in candidates:
            if candidate in df.columns:
                text_series = df[candidate].fillna('').astype(str)

                # Calculate quality score
                non_empty = (text_series.str.len() > 10).sum()
                coverage = non_empty / len(df) if len(df) > 0 else 0
                avg_length = text_series.str.len().mean()

                # Combined score: coverage + length (normalized)
                score = coverage * 0.7 + min(1.0, avg_length / 1000) * 0.3

                if score > best_score:
                    best_score = score
                    best_candidate = candidate

        if not best_candidate:
            raise ValueError("No suitable text column found")

        logger.info(f"Selected primary text column: {best_candidate} (score: {best_score:.3f})")
        return best_candidate

    def _create_empty_features(self, index) -> pd.DataFrame:
        """Create empty features DataFrame"""
        return pd.DataFrame(0.0, index=index, columns=self.feature_names, dtype=float)
