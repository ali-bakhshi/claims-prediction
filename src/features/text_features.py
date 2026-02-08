# claim_prediction/src/features/text_features.py
import logging
from typing import Dict, List

import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

from .text_quality import TextQualityAnalyzer

logger = logging.getLogger(__name__)


class TextFeatureExtractor:
    """Enhanced text feature extractor for aggregated claim-level data"""

    def __init__(self, config):
        self.config = config
        self.fitted = False

        # Text column configuration
        self.text_columns = {}
        self.primary_text_column = None
        self.available_columns = set()

        # Vectorizers and models
        self.vectorizers = {}
        self.topic_models = {}
        self.feature_names = []

        # Text statistics trackers
        self.vocabulary_stats = {}
        self.text_length_stats = {}

        # Configuration parameters
        self.max_features = getattr(config.features, 'max_text_features', 1000)
        self.min_df = getattr(config.features, 'min_document_frequency', 2)
        self.max_df = getattr(config.features, 'max_document_frequency', 0.95)
        self.ngram_range = getattr(config.features, 'ngram_range', (1, 2))
        self.use_topic_modeling = getattr(config.features, 'use_topic_modeling', True)
        self.n_topics = getattr(config.features, 'n_topics', 10)

        # Domain-specific patterns
        self.domain_patterns = self._initialize_domain_patterns()

    def _safe_categorical_to_string(self, series: pd.Series, fill_value: str = '') -> pd.Series:
        """Safely convert categorical series to string, handling missing categories"""
        try:
            if pd.api.types.is_categorical_dtype(series):
                # Add fill_value to categories if not present
                if fill_value not in series.cat.categories:
                    series = series.cat.add_categories([fill_value])

                # Fill NaN values
                series_filled = series.fillna(fill_value)

                # Convert to string
                return series_filled.astype(str)
            else:
                # Regular series - just fill and convert to string
                return series.fillna(fill_value).astype(str)

        except Exception as e:
            logger.warning(f"Safe categorical conversion failed: {e}, using fallback")
            # Fallback: force conversion
            try:
                return pd.Series(series.astype(str).fillna(fill_value), index=series.index)
            except:
                # Ultimate fallback
                return pd.Series([fill_value] * len(series), index=series.index)

    def fit(self, df: pd.DataFrame) -> 'TextFeatureExtractor':
        """
        Fit the text feature extractor on aggregated claim-level data

        Args:
            df: DataFrame with aggregated claim data containing various text columns

        Returns:
            self: Fitted TextFeatureExtractor instance
        """
        logger.info("=" * 60)
        logger.info("FITTING TEXT FEATURE EXTRACTOR ON AGGREGATED DATA")
        logger.info("=" * 60)

        if df.empty:
            raise ValueError("Cannot fit on empty DataFrame")

        # Step 1: Discover and validate available text columns
        self._discover_text_columns(df)

        # Step 2: Prepare text data for fitting
        text_data = self._prepare_text_data(df)

        # Step 3: Validate text data quality
        self._validate_text_data(text_data)

        # Step 4: Fit vectorizers on different text representations
        self._fit_vectorizers(text_data)

        # Step 5: Fit topic models (if enabled)
        if self.use_topic_modeling:
            self._fit_topic_models(text_data)

        # Step 6: Calculate text statistics for feature engineering
        self._calculate_text_statistics(text_data)

        # Step 7: Build feature name registry
        self._build_feature_registry()

        self.fitted = True

        logger.info("=" * 60)
        logger.info("TEXT FEATURE EXTRACTOR FITTING COMPLETE")
        logger.info(f"Primary text column: {self.primary_text_column}")
        logger.info(f"Available text columns: {len(self.available_columns)}")
        logger.info(f"Total feature names registered: {len(self.feature_names)}")
        logger.info(f"Vectorizers fitted: {list(self.vectorizers.keys())}")
        logger.info("=" * 60)

        return self

    def _create_basic_text_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create basic text features with quality metrics"""
        features = pd.DataFrame(index=df.index)

        if self.primary_text_column not in df.columns:
            return features

        text_series = self._safe_text_preprocessing(df[self.primary_text_column])

        # Basic length and count features
        features['text_length'] = text_series.str.len()
        features['word_count'] = text_series.str.split().str.len().fillna(0)
        features['sentence_count'] = text_series.str.count(r'[.!?]') + 1
        features['char_count_no_spaces'] = text_series.str.replace(' ', '').str.len()

        # Text quality features using your imported TextQualityAnalyzer
        logger.debug("Extracting text quality features...")
        features['vocabulary_richness'] = text_series.apply(TextQualityAnalyzer.vocabulary_richness)
        features['avg_sentence_length'] = text_series.apply(TextQualityAnalyzer.average_sentence_length)
        features['information_density'] = text_series.apply(TextQualityAnalyzer.information_density)

        # Readability proxies
        features['avg_word_length'] = features['char_count_no_spaces'] / features['word_count'].replace(0, 1)
        features['words_per_sentence'] = features['word_count'] / features['sentence_count'].replace(0, 1)

        # Communication pattern features (specific to your aggregated data)
        features['comm_break_count'] = text_series.str.count(r'\[COMM_BREAK\]')
        features['has_multiple_communications'] = (features['comm_break_count'] > 0).astype(int)

        # Domain-specific features
        domain_terms = self._get_domain_vocabulary()
        for term in domain_terms[:10]:  # Top 10 most important terms
            features[f'has_{term}'] = text_series.str.lower().str.contains(term, na=False).astype(int)

        # Urgency/emotion indicators
        urgency_words = ['urgent', 'emergency', 'immediate', 'asap', 'critical']
        features['urgency_score'] = sum(text_series.str.lower().str.count(word) for word in urgency_words)

        emotion_words = ['pain', 'suffering', 'difficult', 'worried', 'concerned', 'frustrated']
        features['emotion_score'] = sum(text_series.str.lower().str.count(word) for word in emotion_words)

        return features

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform aggregated claim data into text features"""

        if not self.fitted:
            raise ValueError("TextFeatureExtractor must be fitted before transform")

        logger.info(f"Transforming text features for {len(df)} claims...")

        # Return minimal features if no primary text column
        if self.primary_text_column not in df.columns:
            logger.warning(f"Primary text column '{self.primary_text_column}' not found in transform data")
            return self._create_minimal_features(df)

        all_features = []

        try:
            # 1. Basic Text Features (ADD THIS FIRST)
            basic_features = self._create_basic_text_features(df)
            if not basic_features.empty:
                all_features.append(basic_features)

            # 2. TF-IDF Features from primary text
            if 'tfidf' in self.vectorizers:
                tfidf_features = self._extract_tfidf_features(df)
                if not tfidf_features.empty:
                    all_features.append(tfidf_features)

            # 3. Count Features
            if 'count' in self.vectorizers:
                count_features = self._extract_count_features(df)
                if not count_features.empty:
                    all_features.append(count_features)

            # 4. Domain-specific Features
            if 'domain' in self.vectorizers:
                domain_features = self._extract_domain_features(df)
                if not domain_features.empty:
                    all_features.append(domain_features)

            # 5. Topic Features
            if 'lda' in self.topic_models:
                topic_features = self._extract_topic_features(df)
                if not topic_features.empty:
                    all_features.append(topic_features)

            # 6. Statistical Features from Aggregation
            statistical_features = self._extract_statistical_features(df)
            if not statistical_features.empty:
                all_features.append(statistical_features)

            # 7. Prioritized Text Features
            prioritized_features = self._extract_prioritized_text_features(df)
            if not prioritized_features.empty:
                all_features.append(prioritized_features)

        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            return self._create_minimal_features(df)

        # Combine all features
        if all_features:
            try:
                combined_features = pd.concat(all_features, axis=1)

                # Ensure consistent feature ordering
                expected_features = self.get_feature_names()
                missing_features = set(expected_features) - set(combined_features.columns)

                if missing_features:
                    # Add missing features as zeros
                    for feature in missing_features:
                        combined_features[feature] = 0.0

                # Reorder to match expected feature names
                combined_features = combined_features.reindex(columns=expected_features, fill_value=0.0)

                logger.info(f"Text features extracted: {combined_features.shape}")
                return combined_features

            except Exception as e:
                logger.error(f"Feature combination failed: {e}")
                return self._create_minimal_features(df)
        else:
            logger.warning("No features were successfully extracted")
            return self._create_minimal_features(df)

    def _create_minimal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create minimal features when extraction fails"""
        feature_names = self.get_feature_names() if self.fitted else ['text_dummy']
        return pd.DataFrame(0.0, index=df.index, columns=feature_names, dtype=float)

    def _extract_tfidf_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract TF-IDF features from primary text"""
        try:
            primary_text = self._safe_text_preprocessing(df[self.primary_text_column])
            tfidf_matrix = self.vectorizers['tfidf'].transform(primary_text)

            feature_names = [f"tfidf_{name}" for name in self.vectorizers['tfidf'].get_feature_names_out()]

            return pd.DataFrame(
                tfidf_matrix.toarray(),
                index=df.index,
                columns=feature_names
            )
        except Exception as e:
            logger.warning(f"TF-IDF extraction failed: {e}")
            return pd.DataFrame(index=df.index)

    def _extract_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract statistical features from aggregated text data"""

        features = pd.DataFrame(index=df.index)

        try:
            # Direct statistical features from aggregation
            stat_columns = ['total_text_length', 'avg_text_length', 'max_text_length', 'unique_words_count']
            for col in stat_columns:
                if col in df.columns:
                    features[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

            # Communication count proxy (if not directly available)
            if 'total_communications' not in df.columns and self.primary_text_column in df.columns:
                # Estimate from communication breaks
                primary_text = self._safe_text_preprocessing(df[self.primary_text_column])
                comm_breaks = primary_text.str.count(r'\[COMM_BREAK\]')
                features['communication_count_proxy'] = comm_breaks + 1
            elif 'total_communications' in df.columns:
                features['communication_count_proxy'] = pd.to_numeric(df['total_communications'],
                                                                      errors='coerce').fillna(1)
            else:
                features['communication_count_proxy'] = 1

            # Text complexity score
            if self.primary_text_column in df.columns:
                primary_text = self._safe_text_preprocessing(df[self.primary_text_column])

                # Calculate text complexity metrics
                word_counts = primary_text.str.split().str.len().fillna(0)
                char_counts = primary_text.str.len().fillna(0)

                # Complexity = words per character ratio + sentence variety
                sentence_counts = primary_text.str.count(r'[.!?]') + 1
                avg_word_length = char_counts / word_counts.replace(0, 1)
                avg_sentence_length = word_counts / sentence_counts.replace(0, 1)

                features['text_complexity_score'] = (
                        avg_word_length * 0.3 +
                        avg_sentence_length * 0.7
                ).fillna(0)
            else:
                features['text_complexity_score'] = 0

            # Domain term density
            if self.primary_text_column in df.columns:
                domain_terms = self._get_domain_vocabulary()
                primary_lower = self._safe_text_preprocessing(df[self.primary_text_column]).str.lower()

                domain_matches = sum(primary_lower.str.count(term) for term in domain_terms)
                total_words = primary_lower.str.split().str.len().fillna(1)

                features['domain_term_density'] = domain_matches / total_words
            else:
                features['domain_term_density'] = 0

        except Exception as e:
            logger.warning(f"Statistical feature extraction failed: {e}")
            # Return minimal statistical features
            features['communication_count_proxy'] = 1
            features['text_complexity_score'] = 0
            features['domain_term_density'] = 0

        return features

    def _extract_prioritized_text_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract features from prioritized text strategies"""

        features = pd.DataFrame(index=df.index)

        # Features for each prioritized text strategy
        for strategy in ['recent', 'initial', 'longest']:
            col_name = f'notetext_{strategy}'

            try:
                if col_name in df.columns:
                    strategy_text = self._safe_text_preprocessing(df[col_name])

                    # Length features
                    features[f'{strategy}_length'] = strategy_text.str.len()

                    # Complexity features
                    word_counts = strategy_text.str.split().str.len().fillna(0)
                    char_counts = strategy_text.str.len().fillna(0)

                    features[f'{strategy}_complexity'] = (
                            char_counts / word_counts.replace(0, 1)
                    ).fillna(0)

                    # Word density relative to primary text
                    if self.primary_text_column in df.columns:
                        primary_length = self._safe_text_preprocessing(df[self.primary_text_column]).str.len()
                        features[f'{strategy}_density'] = (
                                char_counts / primary_length.replace(0, 1)
                        ).fillna(0)
                else:
                    # Fill with zeros if strategy not available
                    features[f'{strategy}_length'] = 0
                    features[f'{strategy}_complexity'] = 0
                    features[f'{strategy}_density'] = 0
            except Exception as e:
                logger.warning(f"Failed to extract {strategy} features: {e}")
                features[f'{strategy}_length'] = 0
                features[f'{strategy}_complexity'] = 0
                features[f'{strategy}_density'] = 0

        return features

    def _safe_text_preprocessing(self, text_series: pd.Series, fill_value: str = '') -> pd.Series:
        """Safely preprocess text data, handling categorical columns"""
        try:
            # Handle categorical columns safely
            processed_text = self._safe_categorical_to_string(text_series, fill_value)

            # Apply text cleaning
            return self._clean_text_for_fitting(processed_text)

        except Exception as e:
            logger.warning(f"Text preprocessing failed: {e}, using fallback")
            # Fallback: return empty strings
            return pd.Series([fill_value] * len(text_series), index=text_series.index)

    def _extract_count_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract count-based features"""

        if 'count' not in self.vectorizers:
            return pd.DataFrame(index=df.index)

        try:
            primary_text = self._safe_text_preprocessing(df[self.primary_text_column])
            count_matrix = self.vectorizers['count'].transform(primary_text)

            feature_names = [f"count_{name}" for name in self.vectorizers['count'].get_feature_names_out()]

            return pd.DataFrame(
                count_matrix.toarray(),
                index=df.index,
                columns=feature_names
            )
        except Exception as e:
            logger.warning(f"Count feature extraction failed: {e}")
            return pd.DataFrame(index=df.index)

    def _extract_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract domain-specific features"""

        if 'domain' not in self.vectorizers:
            return pd.DataFrame(index=df.index)

        try:
            primary_text = self._safe_text_preprocessing(df[self.primary_text_column])
            domain_matrix = self.vectorizers['domain'].transform(primary_text)

            feature_names = [f"domain_{name}" for name in self.vectorizers['domain'].get_feature_names_out()]

            return pd.DataFrame(
                domain_matrix.toarray(),
                index=df.index,
                columns=feature_names
            )
        except Exception as e:
            logger.warning(f"Domain feature extraction failed: {e}")
            return pd.DataFrame(index=df.index)

    def _extract_topic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract topic modeling features"""

        if 'lda' not in self.topic_models or 'tfidf' not in self.vectorizers:
            return pd.DataFrame(index=df.index, columns=[f"topic_{i}" for i in range(self.n_topics)])

        try:
            primary_text = self._safe_text_preprocessing(df[self.primary_text_column])

            # Transform to TF-IDF first, then to topic probabilities
            tfidf_matrix = self.vectorizers['tfidf'].transform(primary_text)
            topic_distributions = self.topic_models['lda'].transform(tfidf_matrix)

            feature_names = [f"topic_{i}" for i in range(self.n_topics)]

            return pd.DataFrame(
                topic_distributions,
                index=df.index,
                columns=feature_names
            )
        except Exception as e:
            logger.warning(f"Topic feature extraction failed: {e}")
            # Return zero topic features
            return pd.DataFrame(0.0, index=df.index, columns=[f"topic_{i}" for i in range(self.n_topics)])

    def _discover_text_columns(self, df: pd.DataFrame) -> None:
        """Discover and categorize available text columns from aggregated data"""

        logger.info("Step 1: Discovering text columns...")

        # Define expected text columns from aggregation process
        expected_text_columns = {
            'primary': ['notetext_clean', 'notetext'],  # Main aggregated text
            'prioritized': ['notetext_recent', 'notetext_initial', 'notetext_longest'],  # Specific strategies
            'statistical': ['total_text_length', 'avg_text_length', 'max_text_length']  # Statistical features
        }

        # Discover available columns
        for category, column_list in expected_text_columns.items():
            available_in_category = [col for col in column_list if col in df.columns]
            if available_in_category:
                self.text_columns[category] = available_in_category
                self.available_columns.update(available_in_category)

        # Determine primary text column priority
        primary_candidates = ['notetext_clean', 'notetext', 'notetext_recent', 'notetext_initial']

        for candidate in primary_candidates:
            if candidate in df.columns:
                # Validate the candidate has sufficient non-empty content
                try:
                    candidate_series = self._safe_categorical_to_string(df[candidate])
                    non_empty_count = candidate_series.str.len().gt(0).sum()
                    coverage = non_empty_count / len(df) if len(df) > 0 else 0

                    if coverage >= 0.5:  # At least 50% coverage
                        self.primary_text_column = candidate
                        logger.info(f"Primary text column set to: {candidate} (coverage: {coverage:.1%})")
                        break
                    else:
                        logger.warning(f"Column {candidate} has low coverage: {coverage:.1%}")
                except Exception as e:
                    logger.warning(f"Failed to evaluate candidate {candidate}: {e}")
                    continue

        if not self.primary_text_column:
            raise ValueError(
                f"No suitable primary text column found. Available columns: {list(df.columns)}"
            )

        # Log discovery results
        logger.info(f"Text columns discovered:")
        for category, columns in self.text_columns.items():
            logger.info(f"  {category}: {columns}")

        # Check for additional text-like columns
        potential_text_cols = []
        for col in df.columns:
            if col not in self.available_columns and col in df.columns:
                try:
                    if df[col].dtype == 'object' or pd.api.types.is_categorical_dtype(df[col]):
                        # Safely check average length
                        col_safe = self._safe_categorical_to_string(df[col])
                        avg_len = col_safe.str.len().mean()
                        if avg_len > 10:
                            potential_text_cols.append(col)
                except:
                    continue

        if potential_text_cols:
            logger.info(f"Additional potential text columns found: {potential_text_cols}")
            self.text_columns['additional'] = potential_text_cols
            self.available_columns.update(potential_text_cols)

    def _prepare_text_data(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Prepare different text representations for fitting"""

        logger.info("Step 2: Preparing text data...")

        text_data = {}

        # Primary aggregated text (full communications)
        if self.primary_text_column in df.columns:
            try:
                primary_text = self._safe_text_preprocessing(df[self.primary_text_column])
                text_data['primary'] = self._clean_text_for_fitting(primary_text)
                logger.info(f"Primary text prepared: {len(primary_text)} documents, "
                            f"avg length: {primary_text.str.len().mean():.0f} chars")
            except Exception as e:
                logger.error(f"Failed to prepare primary text: {e}")
                raise

        # Prioritized text strategies
        prioritized_columns = ['notetext_recent', 'notetext_initial', 'notetext_longest']
        for col in prioritized_columns:
            if col in df.columns:
                try:
                    strategy_name = col.replace('notetext_', '')
                    strategy_text = self._safe_text_preprocessing(df[col])
                    text_data[strategy_name] = self._clean_text_for_fitting(strategy_text)
                    logger.info(f"{strategy_name.capitalize()} text prepared: "
                                f"avg length: {strategy_text.str.len().mean():.0f} chars")
                except Exception as e:
                    logger.warning(f"Failed to prepare {col}: {e}")
                    continue

        # Create combined text for broader vocabulary
        if len(text_data) > 1:
            try:
                # Combine all available text for comprehensive vocabulary
                combined_texts = []
                for text_series in text_data.values():
                    combined_texts.extend(text_series.tolist())

                text_data['combined'] = pd.Series(combined_texts)
                logger.info(f"Combined text corpus created: {len(combined_texts)} total documents")
            except Exception as e:
                logger.warning(f"Failed to create combined text corpus: {e}")

        return text_data

    def _clean_text_for_fitting(self, text_series: pd.Series) -> pd.Series:
        """Clean text data for feature extraction fitting"""

        try:
            # Basic cleaning pipeline
            cleaned = text_series.copy()

            # Remove communication separators from aggregation
            cleaned = cleaned.str.replace(r'\[COMM_BREAK\]', ' ', regex=True)

            # Normalize whitespace
            cleaned = cleaned.str.replace(r'\s+', ' ', regex=True)

            # Remove very short texts (likely noise)
            cleaned = cleaned.where(cleaned.str.len() >= 10, '')

            # Apply domain-specific cleaning
            for pattern, replacement in self.domain_patterns.items():
                cleaned = cleaned.str.replace(pattern, replacement, regex=True)

            return cleaned.str.strip()
        except Exception as e:
            logger.warning(f"Text cleaning failed: {e}")
            return text_series.fillna('').astype(str)

    def _validate_text_data(self, text_data: Dict[str, pd.Series]) -> None:
        """Validate prepared text data quality"""

        logger.info("Step 3: Validating text data quality...")

        validation_results = {}

        for name, text_series in text_data.items():
            try:
                # Calculate validation metrics
                non_empty = text_series.str.len() > 0
                non_empty_count = non_empty.sum()
                total_count = len(text_series)
                coverage = non_empty_count / total_count if total_count > 0 else 0

                avg_length = text_series.str.len().mean()
                unique_ratio = text_series.nunique() / total_count if total_count > 0 else 0

                validation_results[name] = {
                    'coverage': coverage,
                    'avg_length': avg_length,
                    'unique_ratio': unique_ratio,
                    'total_docs': total_count,
                    'non_empty_docs': non_empty_count
                }

                # Log validation results
                logger.info(f"{name.capitalize()} text validation:")
                logger.info(f"  Coverage: {coverage:.1%} ({non_empty_count}/{total_count})")
                logger.info(f"  Avg length: {avg_length:.0f} characters")
                logger.info(f"  Uniqueness: {unique_ratio:.1%}")

                # Validation warnings
                if coverage < 0.3:
                    logger.warning(f"{name} text has low coverage: {coverage:.1%}")

                if avg_length < 50:
                    logger.warning(f"{name} text has short average length: {avg_length:.0f} chars")

                if unique_ratio < 0.5:
                    logger.warning(f"{name} text has low uniqueness: {unique_ratio:.1%}")

            except Exception as e:
                logger.warning(f"Validation failed for {name}: {e}")
                validation_results[name] = {'coverage': 0, 'avg_length': 0, 'unique_ratio': 0}

        # Overall validation
        primary_validation = validation_results.get('primary', {})
        if primary_validation.get('coverage', 0) < 0.1:
            raise ValueError(f"Primary text has insufficient coverage: {primary_validation.get('coverage', 0):.1%}")

        self.text_validation_results = validation_results

    def _fit_vectorizers(self, text_data: Dict[str, pd.Series]) -> None:
        """Fit TF-IDF and Count vectorizers on text data"""

        logger.info("Step 4: Fitting vectorizers...")

        # Primary vectorizers - fit on most comprehensive text
        primary_text_key = 'combined' if 'combined' in text_data else 'primary'
        primary_text = text_data[primary_text_key]

        # TF-IDF Vectorizer - main workhorse
        logger.info("Fitting TF-IDF vectorizer...")
        self.vectorizers['tfidf'] = TfidfVectorizer(
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            ngram_range=self.ngram_range,
            stop_words='english',
            lowercase=True,
            strip_accents='ascii',
            token_pattern=r'\b[a-zA-Z]{2,}\b'  # Only alphabetic tokens, min 2 chars
        )

        try:
            self.vectorizers['tfidf'].fit(primary_text)
            vocab_size = len(self.vectorizers['tfidf'].vocabulary_)
            logger.info(f"TF-IDF fitted: vocabulary size = {vocab_size}")
        except Exception as e:
            logger.error(f"TF-IDF fitting failed: {e}")
            raise

        # Count Vectorizer for simpler features
        logger.info("Fitting Count vectorizer...")
        self.vectorizers['count'] = CountVectorizer(
            max_features=min(500, self.max_features // 2),  # Smaller for count features
            min_df=max(2, self.min_df),
            max_df=self.max_df,
            ngram_range=(1, 1),  # Unigrams only for count
            stop_words='english',
            lowercase=True,
            token_pattern=r'\b[a-zA-Z]{2,}\b'
        )

        try:
            self.vectorizers['count'].fit(primary_text)
            count_vocab_size = len(self.vectorizers['count'].vocabulary_)
            logger.info(f"Count vectorizer fitted: vocabulary size = {count_vocab_size}")
        except Exception as e:
            logger.warning(f"Count vectorizer fitting failed: {e}")
            # Count vectorizer is optional, so continue without it
            self.vectorizers.pop('count', None)

        # Domain-specific vectorizer for insurance terms
        if self._has_sufficient_domain_terms(primary_text):
            logger.info("Fitting domain-specific vectorizer...")
            self.vectorizers['domain'] = TfidfVectorizer(
                max_features=200,
                min_df=1,  # Lower threshold for domain terms
                max_df=0.8,
                ngram_range=(1, 3),  # Include longer phrases
                vocabulary=self._get_domain_vocabulary(),
                stop_words=None,  # Keep domain-specific terms
                lowercase=True
            )

            try:
                self.vectorizers['domain'].fit(primary_text)
                domain_vocab_size = len(self.vectorizers['domain'].vocabulary_)
                logger.info(f"Domain vectorizer fitted: vocabulary size = {domain_vocab_size}")
            except Exception as e:
                logger.warning(f"Domain vectorizer fitting failed: {e}")
                self.vectorizers.pop('domain', None)

    def _fit_topic_models(self, text_data: Dict[str, pd.Series]) -> None:
        """Fit topic models on text data"""

        logger.info("Step 5: Fitting topic models...")

        if 'tfidf' not in self.vectorizers:
            logger.warning("No TF-IDF vectorizer available for topic modeling")
            return

        # Use primary text for topic modeling
        primary_text_key = 'combined' if 'combined' in text_data else 'primary'
        primary_text = text_data[primary_text_key]

        # Filter out very short documents for topic modeling
        valid_docs = primary_text[primary_text.str.len() >= 50]

        if len(valid_docs) < 10:
            logger.warning(f"Insufficient documents for topic modeling: {len(valid_docs)}")
            return

        try:
            # Transform text to TF-IDF for topic modeling
            tfidf_matrix = self.vectorizers['tfidf'].transform(valid_docs)

            # Fit LDA topic model
            self.topic_models['lda'] = LatentDirichletAllocation(
                n_components=self.n_topics,
                random_state=42,
                max_iter=20,  # Limit iterations to prevent long fitting times
                doc_topic_prior=0.1,
                topic_word_prior=0.01
            )

            self.topic_models['lda'].fit(tfidf_matrix)

            logger.info(f"LDA topic model fitted: {self.n_topics} topics on {len(valid_docs)} documents")

            # Log top words for each topic (for debugging)
            feature_names = self.vectorizers['tfidf'].get_feature_names_out()
            for topic_idx in range(min(3, self.n_topics)):  # Log first 3 topics
                top_words_idx = self.topic_models['lda'].components_[topic_idx].argsort()[-10:][::-1]
                top_words = [feature_names[i] for i in top_words_idx]
                logger.debug(f"Topic {topic_idx}: {', '.join(top_words)}")

        except Exception as e:
            logger.warning(f"Topic model fitting failed: {e}")
            self.topic_models.pop('lda', None)

    def _calculate_text_statistics(self, text_data: Dict[str, pd.Series]) -> None:
        """Calculate text statistics for feature engineering"""

        logger.info("Step 6: Calculating text statistics...")

        for name, text_series in text_data.items():
            if name == 'combined':  # Skip combined corpus
                continue

            try:
                # Calculate comprehensive text statistics
                stats = {
                    'lengths': text_series.str.len().describe(),
                    'word_counts': text_series.str.split().str.len().describe(),
                    'char_distributions': self._analyze_character_distribution(text_series),
                    'vocabulary_richness': self._calculate_vocabulary_richness(text_series)
                }

                self.text_length_stats[name] = stats

                logger.debug(f"{name.capitalize()} text statistics:")
                logger.debug(f"  Length stats: mean={stats['lengths']['mean']:.0f}, "
                             f"std={stats['lengths']['std']:.0f}")
                logger.debug(f"  Word count stats: mean={stats['word_counts']['mean']:.0f}")
                logger.debug(f"  Vocabulary richness: {stats['vocabulary_richness']:.3f}")
            except Exception as e:
                logger.warning(f"Statistics calculation failed for {name}: {e}")

    def _build_feature_registry(self) -> None:
        """Build comprehensive feature name registry"""

        logger.info("Step 7: Building feature registry...")

        self.feature_names = []

        # Basic text features (ADD THIS FIRST)
        basic_features = [
            'text_length', 'word_count', 'sentence_count', 'char_count_no_spaces',
            'vocabulary_richness', 'avg_sentence_length', 'information_density',
            'avg_word_length', 'words_per_sentence', 'comm_break_count',
            'has_multiple_communications', 'urgency_score', 'emotion_score'
        ]

        # Add domain term features
        domain_terms = self._get_domain_vocabulary()
        basic_features.extend([f'has_{term}' for term in domain_terms[:10]])

        self.feature_names.extend(basic_features)

        # TF-IDF features
        if 'tfidf' in self.vectorizers:
            tfidf_features = [f"tfidf_{name}" for name in self.vectorizers['tfidf'].get_feature_names_out()]
            self.feature_names.extend(tfidf_features)

        # Count features
        if 'count' in self.vectorizers:
            count_features = [f"count_{name}" for name in self.vectorizers['count'].get_feature_names_out()]
            self.feature_names.extend(count_features)

        # Domain features
        if 'domain' in self.vectorizers:
            domain_features = [f"domain_{name}" for name in self.vectorizers['domain'].get_feature_names_out()]
            self.feature_names.extend(domain_features)

        # Topic features
        if 'lda' in self.topic_models:
            topic_features = [f"topic_{i}" for i in range(self.n_topics)]
            self.feature_names.extend(topic_features)

        # Statistical features from aggregation
        statistical_features = [
            'total_text_length', 'avg_text_length', 'max_text_length',
            'unique_words_count', 'communication_count_proxy',
            'text_complexity_score', 'domain_term_density'
        ]
        self.feature_names.extend(statistical_features)

        # Prioritized text features
        for strategy in ['recent', 'initial', 'longest']:
            strategy_features = [f"{strategy}_length", f"{strategy}_complexity", f"{strategy}_density"]
            self.feature_names.extend(strategy_features)

        logger.info(f"Feature registry built: {len(self.feature_names)} total features")

        # Log feature breakdown
        feature_breakdown = {
            'tfidf': len([f for f in self.feature_names if f.startswith('tfidf_')]),
            'count': len([f for f in self.feature_names if f.startswith('count_')]),
            'domain': len([f for f in self.feature_names if f.startswith('domain_')]),
            'topic': len([f for f in self.feature_names if f.startswith('topic_')]),
            'statistical': len([f for f in self.feature_names if
                                not any(f.startswith(p) for p in ['tfidf_', 'count_', 'domain_', 'topic_'])])
        }

        for feature_type, count in feature_breakdown.items():
            if count > 0:
                logger.info(f"  {feature_type}: {count} features")

    def _initialize_domain_patterns(self) -> Dict[str, str]:
        """Initialize domain-specific text cleaning patterns"""
        return {
            r'\b\d{2}/\d{2}/\d{4}\b': '[DATE]',  # Date patterns
            r'\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM)?\b': '[TIME]',  # Time patterns
            r'\$\d+(?:,\d{3})*(?:\.\d{2})?': '[AMOUNT]',  # Currency amounts
            r'\b(?:\d{4}\s*){3,4}\b': '[CARDNUM]',  # Card/policy numbers
            r'\b[A-Z]{2}\d{6,}\b': '[REFNUM]',  # Reference numbers
        }

    def _has_sufficient_domain_terms(self, text_series: pd.Series) -> bool:
        """Check if text contains sufficient domain-specific terms"""
        try:
            domain_terms = self._get_domain_vocabulary()
            combined_text = ' '.join(text_series.head(100).tolist()).lower()  # Sample for efficiency

            found_terms = sum(1 for term in domain_terms if term in combined_text)
            return found_terms >= 10  # Need at least 10 domain terms present
        except Exception as e:
            logger.warning(f"Domain term check failed: {e}")
            return False

    def _get_domain_vocabulary(self) -> List[str]:
        """Get insurance/claims domain-specific vocabulary"""
        return [
            'claim', 'policy', 'premium', 'deductible', 'coverage', 'benefit',
            'insured', 'insurer', 'claimant', 'injury', 'accident', 'incident',
            'medical', 'treatment', 'hospital', 'doctor', 'physician', 'diagnosis',
            'disability', 'impairment', 'rehabilitation', 'recovery', 'return to work',
            'settlement', 'payment', 'reimbursement', 'assessment', 'investigation',
            'fraud', 'liability', 'negligence', 'damages', 'compensation'
        ]

    def _analyze_character_distribution(self, text_series: pd.Series) -> Dict[str, float]:
        """Analyze character distribution in text"""
        try:
            combined_text = ''.join(text_series.fillna('').tolist())
            total_chars = len(combined_text)

            if total_chars == 0:
                return {'uppercase_ratio': 0, 'digit_ratio': 0, 'punct_ratio': 0}

            return {
                'uppercase_ratio': sum(1 for c in combined_text if c.isupper()) / total_chars,
                'digit_ratio': sum(1 for c in combined_text if c.isdigit()) / total_chars,
                'punct_ratio': sum(1 for c in combined_text if not c.isalnum() and not c.isspace()) / total_chars
            }
        except Exception as e:
            logger.warning(f"Character distribution analysis failed: {e}")
            return {'uppercase_ratio': 0, 'digit_ratio': 0, 'punct_ratio': 0}

    def _calculate_vocabulary_richness(self, text_series: pd.Series) -> float:
        """Calculate vocabulary richness (unique words / total words)"""
        try:
            all_words = []
            for text in text_series.fillna(''):
                all_words.extend(text.lower().split())

            if not all_words:
                return 0.0

            return len(set(all_words)) / len(all_words)
        except Exception as e:
            logger.warning(f"Vocabulary richness calculation failed: {e}")
            return 0.0

    def get_feature_names(self) -> List[str]:
        """Get all feature names that will be generated"""
        if not self.fitted:
            return ['text_dummy']  # Return placeholder if not fitted
        return self.feature_names.copy()

    def get_text_columns_info(self) -> Dict[str, any]:
        """Get information about discovered text columns"""
        return {
            'primary_column': self.primary_text_column,
            'available_columns': list(self.available_columns),
            'columns_by_category': self.text_columns,
            'validation_results': getattr(self, 'text_validation_results', {})
        }
