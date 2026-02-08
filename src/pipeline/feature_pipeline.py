# Fixed src/pipeline/feature_pipeline.py
import hashlib
import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Any, Tuple

import joblib
import numpy as np
import pandas as pd

from ..features.advanced_text_feature_cache import AdvancedTextFeatureCache
from ..features.llm_features import LLMFeatureExtractor
from ..features.structured_features import StructuredFeatureExtractor
from ..features.temporal_features import TemporalFeatureExtractor
from ..features.text_features import TextFeatureExtractor
from ..features.advanced_text_features import AdvancedTextExtractor
from ..features.il_text_features import ILTextExtractor

logger = logging.getLogger(__name__)


class FeatureRegistry:
    """Registry to track and manage feature names throughout training and testing"""

    def __init__(self):
        self.feature_names_by_type = {}
        self.final_feature_order = []
        self.feature_metadata = {}

    def register_extractor_features(self, extractor_name: str, feature_names: List[str]):
        """Register features from a specific extractor"""
        self.feature_names_by_type[extractor_name] = feature_names
        logger.info(f"Registered {len(feature_names)} features from {extractor_name}")

    def set_final_feature_order(self, feature_names: List[str]):
        """Set the final feature order that models will expect"""
        self.final_feature_order = feature_names
        logger.info(f"Set final feature order: {len(feature_names)} features")

    def save_to_disk(self, model_dir: Path):
        """Save feature registry to disk"""
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        # Save feature names by type
        with open(model_dir / "feature_names_by_type.json", 'w') as f:
            json.dump(self.feature_names_by_type, f, indent=2)

        # Save final feature order
        with open(model_dir / "final_feature_order.json", 'w') as f:
            json.dump(self.final_feature_order, f, indent=2)

        # Save the entire registry object
        with open(model_dir / "feature_registry.pkl", 'wb') as f:
            pickle.dump(self, f)

        logger.info(f"Feature registry saved to {model_dir}")

    @classmethod
    def load_from_disk(cls, model_dir: Path) -> 'FeatureRegistry':
        """Load feature registry from disk"""
        model_dir = Path(model_dir)

        # Try to load the complete registry first
        registry_file = model_dir / "feature_registry.pkl"
        if registry_file.exists():
            try:
                with open(registry_file, 'rb') as f:
                    registry = pickle.load(f)
                logger.info("Loaded complete feature registry from pickle")
                return registry
            except Exception as e:
                logger.warning(f"Failed to load registry pickle: {e}")

        # Fallback: reconstruct from JSON files
        registry = cls()

        # Load feature names by type
        feature_types_file = model_dir / "feature_names_by_type.json"
        if feature_types_file.exists():
            with open(feature_types_file, 'r') as f:
                registry.feature_names_by_type = json.load(f)

        # Load final feature order
        feature_order_file = model_dir / "final_feature_order.json"
        if feature_order_file.exists():
            with open(feature_order_file, 'r') as f:
                registry.final_feature_order = json.load(f)

        logger.info("Reconstructed feature registry from JSON files")
        return registry


class FeatureAligner:
    """Aligns features to match expected format from training"""

    def __init__(self, expected_feature_order: List[str], feature_names_by_type: Dict[str, List[str]]):
        self.expected_feature_order = expected_feature_order
        self.feature_names_by_type = feature_names_by_type
        self.expected_feature_set = set(expected_feature_order)

    def align_features(self, features_df: pd.DataFrame, fill_missing_with: float = 0.0) -> pd.DataFrame:
        """Align features to match expected format exactly"""

        # Create output DataFrame with exact expected structure
        aligned_features = pd.DataFrame(
            fill_missing_with,
            index=features_df.index,
            columns=self.expected_feature_order,
            dtype=float
        )

        # Copy available features
        matched_count = 0
        for col in self.expected_feature_order:
            if col in features_df.columns:
                try:
                    aligned_features[col] = features_df[col].fillna(fill_missing_with)
                    matched_count += 1
                except Exception as e:
                    logger.warning(f"Failed to copy feature {col}: {e}")
                    aligned_features[col] = fill_missing_with

        missing_count = len(self.expected_feature_order) - matched_count

        logger.info(f"Feature alignment: {matched_count}/{len(self.expected_feature_order)} matched, "
                    f"{missing_count} filled with {fill_missing_with}")

        if missing_count > len(self.expected_feature_order) * 0.3:
            logger.warning(f"High missing feature rate: {missing_count}/{len(self.expected_feature_order)}")

        return aligned_features


class FeaturePipeline:
    """Main feature extraction pipeline with fixed serialization and feature tracking"""

    def __init__(self, config, azure_authenticator=None):
        self.config = config
        self.azure_authenticator = azure_authenticator
        self.extractors = {}
        self.fitted = False
        self.feature_names_by_type = {}

        # Initialize feature_names attribute
        self.feature_names = []

        # Initialize enhanced caching system
        self.advanced_cache = AdvancedTextFeatureCache(config)

        # Configuration hash for cache invalidation
        self.config_hash = self._generate_config_hash()

        # Feature tracking components
        self.feature_registry = FeatureRegistry()
        self.feature_aligner = None

        # Add error tracking for better diagnostics
        self.initialization_errors = {}
        self.extraction_errors = {}

        self._initialize_extractors()

    def __getstate__(self):
        """Handle serialization by removing non-picklable objects"""
        state = self.__dict__.copy()
        # Remove non-picklable objects
        state['azure_authenticator'] = None
        return state

    def __setstate__(self, state):
        """Handle deserialization"""
        self.__dict__.update(state)
        # Re-initialize as None (can be set later if needed)
        self.azure_authenticator = None

    def _generate_config_hash(self) -> str:
        """Generate hash of configuration for cache invalidation"""
        config_items = {
            'text_mode': getattr(self.config.features, 'text_feature_mode', 'default'),
            'use_transformers': getattr(self.config.features, 'use_transformers', False),
            'transformer_model': getattr(self.config.features, 'transformer_model', ''),
            'use_llm': getattr(self.config.features, 'use_llm_features', False)
        }

        config_str = json.dumps(config_items, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:8]

    def _initialize_extractors(self):
        """Initialize extractors with caching support"""
        logger.info("Initializing feature extractors with enhanced caching...")

        extractor_configs = [
            ('structured', StructuredFeatureExtractor, True),
            ('text', self._get_text_extractor_class(), getattr(self.config.features, 'use_text_features', True)),
            ('temporal', TemporalFeatureExtractor, getattr(self.config.features, 'use_temporal_features', True)),
            ('llm', LLMFeatureExtractor, self.config.features.use_llm_features and self.azure_authenticator is not None)
        ]

        successful_extractors = 0

        for name, extractor_class, should_initialize in extractor_configs:
            if not should_initialize:
                logger.info(f"Skipping {name} extractor (disabled in config)")
                continue

            try:
                if name == 'llm':
                    extractor = extractor_class(self.config, self.azure_authenticator)
                elif name == 'text':
                    extractor = extractor_class(self.config)
                    # Pass caching system if extractor supports it
                    if hasattr(extractor, 'set_cache'):
                        extractor.set_cache(self.advanced_cache)
                    elif hasattr(extractor, 'cache'):
                        extractor.cache = self.advanced_cache
                else:
                    extractor = extractor_class(self.config)

                self.extractors[name] = extractor
                successful_extractors += 1
                logger.info(f"{name.capitalize()} feature extractor initialized")

            except Exception as e:
                error_msg = f"Failed to initialize {name} extractor: {e}"
                logger.error(error_msg)
                self.initialization_errors[name] = error_msg

                if name in ['text', 'structured']:
                    raise RuntimeError(f"Critical extractor {name} failed: {e}")
                else:
                    logger.warning(f"Non-critical extractor {name} failed, continuing...")

        logger.info(f"Feature pipeline initialized with {successful_extractors} extractors")

    def _get_text_extractor_class(self):
        """Get the appropriate text extractor class based on configuration"""
        text_mode = getattr(self.config.features, 'text_feature_mode', 'default')

        if text_mode == 'advanced_australian_life_insurance':
            return AdvancedTextExtractor
        elif text_mode == 'australian_life_insurance':
            return ILTextExtractor
        else:
            return TextFeatureExtractor

    def _analyze_feature_coverage(self, dataset: pd.DataFrame) -> Dict[str, Any]:
        """Analyze feature coverage and quality for a specific dataset"""

        try:
            coverage_analysis = {
                'total_samples': len(dataset),
                'missing_data_analysis': {},
                'feature_availability': {},
                'data_quality_score': 0.0
            }

            # Analyze missing data patterns
            missing_counts = dataset.isnull().sum()
            total_features = len(dataset.columns)

            # Calculate missing data percentages
            missing_percentages = (missing_counts / len(dataset) * 100).round(2)

            # Categorize features by missing data level
            feature_categories = {
                'excellent': [],  # < 5% missing
                'good': [],  # 5-15% missing
                'fair': [],  # 15-30% missing
                'poor': []  # > 30% missing
            }

            for feature, missing_pct in missing_percentages.items():
                if missing_pct < 5:
                    feature_categories['excellent'].append(feature)
                elif missing_pct < 15:
                    feature_categories['good'].append(feature)
                elif missing_pct < 30:
                    feature_categories['fair'].append(feature)
                else:
                    feature_categories['poor'].append(feature)

            coverage_analysis['missing_data_analysis'] = {
                'total_features': total_features,
                'features_with_no_missing': len(feature_categories['excellent']),
                'features_with_high_missing': len(feature_categories['poor']),
                'missing_data_by_category': {
                    cat: len(features) for cat, features in feature_categories.items()
                },
                'worst_features': missing_percentages.nlargest(5).to_dict()
            }

            # Analyze key feature availability
            key_features = [
                'notetext_clean', 'notetext_recent', 'notetext_initial',
                'total_communications', 'communication_span_days',
                'target', 'claimnumber'
            ]

            feature_availability = {}
            for feature in key_features:
                if feature in dataset.columns:
                    non_null_count = dataset[feature].notna().sum()
                    availability_pct = (non_null_count / len(dataset)) * 100
                    feature_availability[feature] = {
                        'available': True,
                        'coverage_percentage': round(availability_pct, 2),
                        'sample_count': int(non_null_count)
                    }
                else:
                    feature_availability[feature] = {
                        'available': False,
                        'coverage_percentage': 0.0,
                        'sample_count': 0
                    }

            coverage_analysis['feature_availability'] = feature_availability

            # Calculate overall data quality score
            # Score based on: sample size, key feature availability, missing data levels
            size_score = min(1.0, len(dataset) / 1000)  # Up to 1000 samples = full score

            key_features_available = sum(1 for f in feature_availability.values()
                                         if f['available'] and f['coverage_percentage'] > 80)
            key_feature_score = key_features_available / len(key_features)

            excellent_feature_ratio = len(feature_categories['excellent']) / total_features
            missing_data_score = excellent_feature_ratio

            overall_score = (size_score * 0.3 + key_feature_score * 0.4 + missing_data_score * 0.3)
            coverage_analysis['data_quality_score'] = round(overall_score, 3)

            # Add text feature analysis if available
            if 'notetext_clean' in dataset.columns:
                text_analysis = self._analyze_text_coverage(dataset['notetext_clean'])
                coverage_analysis['text_analysis'] = text_analysis

            return coverage_analysis

        except Exception as e:
            logger.warning(f"Feature coverage analysis failed: {e}")
            return {
                'total_samples': len(dataset) if dataset is not None else 0,
                'analysis_error': str(e),
                'data_quality_score': 0.0
            }

    def _analyze_text_coverage(self, text_column: pd.Series) -> Dict[str, Any]:
        """Analyze text data coverage and quality"""

        try:
            # Convert to string and handle nulls
            text_series = text_column.fillna('').astype(str)

            # Basic text statistics
            text_lengths = text_series.str.len()
            non_empty_texts = text_series[text_series.str.strip() != '']

            analysis = {
                'total_records': len(text_series),
                'non_empty_count': len(non_empty_texts),
                'empty_count': len(text_series) - len(non_empty_texts),
                'coverage_percentage': round((len(non_empty_texts) / len(text_series)) * 100, 2),
                'length_statistics': {
                    'mean_length': round(text_lengths.mean(), 1),
                    'median_length': round(text_lengths.median(), 1),
                    'max_length': int(text_lengths.max()),
                    'min_length': int(text_lengths.min())
                }
            }

            # Quality indicators
            if len(non_empty_texts) > 0:
                # Check for meaningful content
                word_counts = non_empty_texts.str.split().str.len()
                analysis['word_statistics'] = {
                    'mean_words': round(word_counts.mean(), 1),
                    'median_words': round(word_counts.median(), 1),
                    'records_with_meaningful_text': int((word_counts >= 5).sum())
                }

                # Check for common low-quality patterns
                very_short_texts = (text_lengths < 20).sum()
                repeated_patterns = text_series.duplicated().sum()

                analysis['quality_indicators'] = {
                    'very_short_texts': int(very_short_texts),
                    'duplicate_texts': int(repeated_patterns),
                    'quality_score': round(1.0 - (very_short_texts + repeated_patterns) / len(text_series), 3)
                }

            return analysis

        except Exception as e:
            logger.warning(f"Text coverage analysis failed: {e}")
            return {
                'analysis_error': str(e),
                'coverage_percentage': 0.0
            }

    def log_category_statistics(self):
        """Log statistics for category-specific datasets"""

        if not hasattr(self, 'category_stats') or not self.category_stats:
            logger.info("No category statistics available")
            return

        logger.info("=== CATEGORY-SPECIFIC STATISTICS ===")

        for category_name, stats in self.category_stats.items():
            logger.info(f"\n{category_name}:")
            logger.info(f"  Sample Count: {stats['sample_count']:,}")

            coverage = stats.get('feature_coverage', {})
            if coverage:
                quality_score = coverage.get('data_quality_score', 0)
                logger.info(f"  Data Quality Score: {quality_score:.3f}")

                missing_analysis = coverage.get('missing_data_analysis', {})
                if missing_analysis:
                    logger.info(
                        f"  Features with no missing data: {missing_analysis.get('features_with_no_missing', 0)}")
                    logger.info(
                        f"  Features with high missing data: {missing_analysis.get('features_with_high_missing', 0)}")

                # Log key feature availability
                feature_avail = coverage.get('feature_availability', {})
                key_available = sum(1 for f in feature_avail.values()
                                    if f.get('available', False) and f.get('coverage_percentage', 0) > 80)
                logger.info(f"  Key features available: {key_available}/{len(feature_avail)}")

                # Text analysis if available
                text_analysis = coverage.get('text_analysis', {})
                if text_analysis:
                    text_coverage = text_analysis.get('coverage_percentage', 0)
                    logger.info(f"  Text data coverage: {text_coverage:.1f}%")

    def fit_by_category(self, datasets: Dict[str, pd.DataFrame], target_column: str = None) -> 'FeaturePipeline':
        """Fit pipeline on multiple category datasets"""

        # Fit on the whole dataset first to get comprehensive feature set
        whole_dataset = datasets.get('whole_dataset')
        if whole_dataset is not None:
            self.fit(whole_dataset, target_column)
        else:
            # Fallback: fit on first available dataset
            first_dataset = next(iter(datasets.values()))
            self.fit(first_dataset, target_column)

        # Store category-specific statistics if needed
        self.category_stats = {}
        for name, dataset in datasets.items():
            if name != 'whole_dataset':
                self.category_stats[name] = {
                    'sample_count': len(dataset),
                    'feature_coverage': self._analyze_feature_coverage(dataset)
                }

        # Log the statistics
        self.log_category_statistics()

        return self

    def transform_by_category(self, datasets: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Transform multiple datasets using the fitted pipeline"""

        if not self.fitted:
            raise ValueError("Pipeline must be fitted first")

        results = {}
        for name, dataset in datasets.items():
            logger.info(f"Transforming features for: {name}")
            results[name] = self.transform(dataset, split_type=f"category_{name}")

        return results

    def fit(self, df: pd.DataFrame, target_column: str = None) -> 'FeaturePipeline':
        """Fit all feature extractors with fixed feature name tracking"""

        logger.info("=" * 50)
        logger.info("FITTING FEATURE EXTRACTION PIPELINE")
        logger.info("=" * 50)

        if df.empty:
            raise ValueError("Cannot fit on empty DataFrame")

        # Determine target column if not provided
        if target_column is None:
            target_column = getattr(self.config.pipeline, 'target_column', None)

        if target_column:
            logger.info(f"Using target column: {target_column}")
            if target_column not in df.columns:
                logger.warning(f"Target column '{target_column}' not found in data. Available: {list(df.columns)}")
                target_column = None

        logger.info(f"Input data: {len(df)} rows, {len(df.columns)} columns")

        # Clear previous state
        self.extraction_errors = {}
        self.feature_names = []
        fitted_extractors = 0
        failed_extractors = []

        # Fit extractors and track feature names
        for name, extractor in self.extractors.items():
            try:
                logger.info(f"Fitting {name} feature extractor...")

                # Fit the extractor
                if hasattr(extractor, 'fit'):
                    import inspect
                    sig = inspect.signature(extractor.fit)

                    if 'target_column' in sig.parameters:
                        extractor.fit(df, target_column=target_column)
                    else:
                        extractor.fit(df)
                else:
                    logger.warning(f"{name} extractor has no fit method")

                fitted_extractors += 1

                # CRITICAL FIX: Get feature names immediately after fitting
                try:
                    if hasattr(extractor, 'get_feature_names'):
                        feature_names = extractor.get_feature_names()

                        # Validate we got actual feature names
                        if feature_names and isinstance(feature_names, list) and len(feature_names) > 0:
                            self.feature_registry.register_extractor_features(name, feature_names)
                            self.feature_names_by_type[name] = feature_names
                            self.feature_names.extend(feature_names)

                            logger.info(f"  {name} extractor fitted: {len(feature_names)} features registered")
                        else:
                            logger.warning(f"  {name} extractor returned no/invalid feature names: {feature_names}")

                            # Try to get features by running transform on a small sample
                            try:
                                sample_features = extractor.transform(df.head(1))
                                if not sample_features.empty:
                                    feature_names = list(sample_features.columns)
                                    self.feature_registry.register_extractor_features(name, feature_names)
                                    self.feature_names_by_type[name] = feature_names
                                    self.feature_names.extend(feature_names)
                                    logger.info(f"  {name} recovered {len(feature_names)} features via transform")
                                else:
                                    logger.error(f"  {name} extractor produces no features")
                            except Exception as e:
                                logger.error(f"  Could not recover feature names for {name}: {e}")
                    else:
                        logger.warning(f"  {name} extractor has no get_feature_names method")

                except Exception as e:
                    logger.error(f"  Failed to get feature names from {name}: {e}")

            except Exception as e:
                error_msg = f"Failed to fit {name} feature extractor: {e}"
                logger.error(error_msg)
                self.extraction_errors[name] = error_msg
                failed_extractors.append(name)

                # Don't fail completely for non-critical extractors
                if name in ['text', 'structured']:
                    logger.error(f"Critical extractor {name} failed during fitting")
                    raise RuntimeError(f"Critical extractor {name} failed: {e}")
                else:
                    logger.warning(f"Non-critical extractor {name} failed, continuing...")
                    continue

        # Validate we have features
        if not self.feature_names:
            logger.error("No features were registered from any extractor!")
            # Try to recover by doing sample transform
            try:
                logger.info("Attempting to recover feature names via sample transform...")
                sample_features = self._transform_without_alignment(df.head(1))
                if not sample_features.empty:
                    self.feature_names = list(sample_features.columns)
                    logger.info(f"Recovered {len(self.feature_names)} features via transform")
                else:
                    raise RuntimeError("No features could be extracted from any extractor")
            except Exception as e:
                raise RuntimeError(f"Feature recovery failed: {e}")

        # Establish final feature order
        final_feature_order = self.feature_names.copy()
        self.feature_registry.set_final_feature_order(final_feature_order)

        # Create feature aligner
        self.feature_aligner = FeatureAligner(
            final_feature_order,
            self.feature_names_by_type
        )

        self.fitted = True

        logger.info("=" * 50)
        logger.info(f"FEATURE PIPELINE FITTED SUCCESSFULLY")
        logger.info(f"Fitted extractors: {fitted_extractors}/{len(self.extractors)}")
        logger.info(f"Failed extractors: {len(failed_extractors)}")
        logger.info(f"Total features: {len(self.feature_names)}")
        logger.info("=" * 50)

        return self

    def get_feature_selection_summary(self) -> Dict[str, Any]:
        """Get summary of feature selection across all extractors"""

        summary = {
            'total_extractors': len(self.extractors),
            'selection_applied': False,
            'extractor_details': {}
        }

        for name, extractor in self.extractors.items():
            extractor_info = {
                'has_selection': hasattr(extractor, 'get_feature_selection_info'),
                'feature_count': 0
            }

            try:
                if hasattr(extractor, 'get_feature_names'):
                    feature_names = extractor.get_feature_names()
                    extractor_info['feature_count'] = len(feature_names) if feature_names else 0

                # Get selection info if available
                if hasattr(extractor, 'get_feature_selection_info'):
                    selection_info = extractor.get_feature_selection_info()
                    extractor_info.update(selection_info)

                    if selection_info.get('selection_applied', False):
                        summary['selection_applied'] = True

            except Exception as e:
                extractor_info['error'] = str(e)

            summary['extractor_details'][name] = extractor_info

        return summary

    def transform(self, df: pd.DataFrame, split_type: str = None, fold_id: int = None) -> pd.DataFrame:
        """Transform with enhanced caching context"""
        if not self.fitted:
            raise ValueError("Feature pipeline must be fitted first")

        # Enhanced cache context with fold awareness
        cache_context = self._build_cache_context(split_type, fold_id, df)

        logger.info(f"Transforming data: {len(df)} rows, split_type={split_type}, fold_id={fold_id}")
        logger.info(f"Cache context: {cache_context}")

        if df.empty:
            if self.feature_aligner:
                return pd.DataFrame(
                    0.0, index=df.index,
                    columns=self.feature_aligner.expected_feature_order,
                    dtype=float
                )
            return pd.DataFrame(index=df.index)

        try:
            raw_features = self._transform_without_alignment(df, split_type, cache_context)
            self._log_cache_statistics()
            logger.info(f"Raw features extracted: {raw_features.shape}")

        except Exception as e:
            logger.error(f"Raw feature extraction failed: {e}")
            if self.feature_aligner:
                return pd.DataFrame(
                    0.0, index=df.index,
                    columns=self.feature_aligner.expected_feature_order,
                    dtype=float
                )
            raise

        # Apply feature alignment
        if self.feature_aligner:
            try:
                aligned_features = self.feature_aligner.align_features(raw_features)
                logger.info(f"Features aligned: {raw_features.shape} -> {aligned_features.shape}")
                return aligned_features
            except Exception as e:
                logger.warning(f"Feature alignment failed: {e}")
                return raw_features
        else:
            return raw_features

    def _build_cache_context(self, split_type: str, fold_id: int, df: pd.DataFrame) -> str:
        """Build comprehensive cache context"""
        context_parts = []

        if split_type:
            context_parts.append(split_type)

        if fold_id is not None:
            context_parts.append(f"fold_{fold_id}")

        if len(df) > 0:
            index_hash = hashlib.sha256(
                str(sorted(df.index.tolist())).encode()
            ).hexdigest()[:8]
            context_parts.append(f"data_{index_hash}")

        config_fingerprint = self._get_config_fingerprint()
        context_parts.append(f"config_{config_fingerprint}")

        return "_".join(context_parts)

    def _get_config_fingerprint(self) -> str:
        """Get configuration fingerprint for cache invalidation"""
        return self.config_hash

    def _transform_without_alignment(self, df: pd.DataFrame, split_type: str = None,
                                     cache_context: str = None) -> pd.DataFrame:
        """Enhanced transform with caching support"""
        if df.empty:
            raise ValueError("Cannot transform empty DataFrame")

        all_features = []
        successful_extractions = 0
        extraction_errors = {}

        # Process extractors in optimized order (fastest first)
        extractor_order = ['structured', 'temporal', 'text', 'llm']

        for name in extractor_order:
            if name not in self.extractors:
                continue

            try:
                logger.debug(f"Extracting {name} features...")
                extractor = self.extractors[name]

                # Build parameters based on extractor capabilities
                transform_params = {}
                if hasattr(extractor, 'transform'):
                    import inspect
                    sig_params = inspect.signature(extractor.transform).parameters

                    if 'split_type' in sig_params:
                        transform_params['split_type'] = split_type
                    if 'cache_context' in sig_params:
                        transform_params['cache_context'] = cache_context

                # Extract features
                features = extractor.transform(df, **transform_params)

                if features is not None and not features.empty:
                    if not features.index.equals(df.index):
                        logger.warning(f"{name} features have different index, realigning")
                        features = features.reindex(df.index, fill_value=0.0)

                    all_features.append(features)
                    successful_extractions += 1
                    logger.debug(f"  {name}: extracted {features.shape[1]} features")
                else:
                    logger.warning(f"{name} extractor returned empty/None features")
                    extraction_errors[name] = "Empty features returned"

            except Exception as e:
                error_msg = f"Failed to extract {name} features: {e}"
                logger.error(error_msg)
                extraction_errors[name] = error_msg

                if name in ['text', 'structured']:
                    logger.error(f"Critical extractor {name} failed during transform")
                    try:
                        minimal_features = pd.DataFrame(
                            0.0, index=df.index, columns=[f'{name}_dummy'], dtype=float
                        )
                        all_features.append(minimal_features)
                        logger.warning(f"Created minimal fallback for {name} extractor")
                    except Exception:
                        pass
                continue

        if not all_features:
            raise RuntimeError(f"No features extracted successfully. Errors: {extraction_errors}")

        try:
            combined_features = pd.concat(all_features, axis=1)

            if combined_features.columns.duplicated().any():
                logger.warning("Duplicate feature names detected, making unique")
                combined_features = combined_features.loc[:, ~combined_features.columns.duplicated()]

            logger.info(f"Successfully combined features: {combined_features.shape}")
            return combined_features

        except Exception as e:
            logger.error(f"Failed to combine features: {e}")
            raise RuntimeError(f"Feature combination failed: {e}")

    def _log_cache_statistics(self):
        """Log caching performance statistics"""
        try:
            stats = self.advanced_cache.get_cache_statistics()

            logger.info("=== CACHING PERFORMANCE ===")
            for cache_type, type_stats in stats.items():
                if isinstance(type_stats, dict) and 'hit_rate' in type_stats:
                    hit_rate = type_stats['hit_rate'] * 100
                    total_requests = type_stats['total_requests']
                    logger.info(f"{cache_type.capitalize()}: {hit_rate:.1f}% hit rate ({total_requests} requests)")

            if 'cache_sizes' in stats:
                cache_sizes = stats['cache_sizes']
                total_size = sum(cache_sizes.values())
                logger.info(f"Total cache size: {total_size:.1f} MB")
                for cache_type, size_mb in cache_sizes.items():
                    if size_mb > 0:
                        logger.info(f"  {cache_type}: {size_mb:.1f} MB")

        except Exception as e:
            logger.warning(f"Failed to log cache statistics: {e}")

    def get_feature_names_by_type(self) -> Dict[str, List[str]]:
        """Get feature names organized by extractor type"""
        if not self.fitted:
            logger.warning("Pipeline not fitted, returning empty feature names")
            return {}

        return self.feature_names_by_type.copy()

    def get_feature_names(self) -> List[str]:
        """Get all feature names generated by this pipeline - FIXED"""
        if not self.fitted:
            logger.warning("FeaturePipeline not fitted, returning empty feature list")
            return []

        # FIXED: Return the actual feature_names attribute
        return self.feature_names.copy() if self.feature_names else []

    def cleanup_cache(self) -> Dict[str, Any]:
        """Clean up expired cache entries and return cleanup report"""
        logger.info("Cleaning up expired cache entries...")

        cleanup_report = {}

        try:
            text_cleanup = self.advanced_cache.cleanup_expired_cache()
            cleanup_report['advanced_text'] = text_cleanup

            if 'llm' in self.extractors and hasattr(self.extractors['llm'], 'cleanup_cache'):
                llm_cleanup = self.extractors['llm'].cleanup_cache()
                cleanup_report['llm'] = llm_cleanup

            total_removed = sum(
                report.get('removed', 0) for report in cleanup_report.values()
            )

            logger.info(f"Cache cleanup complete: {total_removed} entries removed")
            cleanup_report['total_removed'] = total_removed

        except Exception as e:
            logger.error(f"Cache cleanup failed: {e}")
            cleanup_report['error'] = str(e)

        return cleanup_report

    def get_comprehensive_cache_report(self) -> Dict[str, Any]:
        """Get comprehensive caching performance report"""
        report = {
            'timestamp': pd.Timestamp.now().isoformat(),
            'cache_enabled': self.advanced_cache.cache_enabled
        }

        try:
            text_stats = self.advanced_cache.get_cache_statistics()
            report['advanced_text_cache'] = text_stats

            if 'llm' in self.extractors and hasattr(self.extractors['llm'], 'get_cache_stats'):
                llm_stats = self.extractors['llm'].get_cache_stats()
                report['llm_cache'] = llm_stats

            total_requests = 0
            total_hits = 0

            for cache_type, stats in text_stats.items():
                if isinstance(stats, dict) and 'total_requests' in stats:
                    total_requests += stats['total_requests']
                    total_hits += stats.get('hits', 0)

            if total_requests > 0:
                report['overall_hit_rate'] = total_hits / total_requests
            else:
                report['overall_hit_rate'] = 0.0

        except Exception as e:
            logger.error(f"Failed to generate cache report: {e}")
            report['error'] = str(e)

        return report

    @classmethod
    def load_with_feature_tracking(cls, config, model_dir: Path, azure_authenticator=None):
        """Load pipeline with existing feature tracking"""
        try:
            pipeline = cls(config, azure_authenticator)

            feature_registry = FeatureRegistry.load_from_disk(model_dir)
            pipeline.feature_registry = feature_registry
            pipeline.feature_names_by_type = feature_registry.feature_names_by_type

            # FIXED: Also set the feature_names attribute
            pipeline.feature_names = feature_registry.final_feature_order.copy()

            if feature_registry.final_feature_order:
                pipeline.feature_aligner = FeatureAligner(
                    feature_registry.final_feature_order,
                    feature_registry.feature_names_by_type
                )
                logger.info("Feature aligner created from saved tracking")

            pipeline.fitted = True
            logger.info("Pipeline loaded with feature tracking successfully")
            return pipeline

        except Exception as e:
            logger.error(f"Failed to load feature tracking: {e}")
            pipeline = cls(config, azure_authenticator)
            logger.warning("Returning pipeline without feature tracking")
            return pipeline

    def __repr__(self):
        tracking_status = "with tracking" if self.feature_aligner else "without tracking"
        return f"FeaturePipeline(fitted={self.fitted}, extractors={list(self.extractors.keys())}, {tracking_status})"

    def save_feature_tracking(self, model_dir: Path):
        """Save feature tracking information for inference"""
        if not self.fitted:
            logger.warning("Cannot save feature tracking - pipeline not fitted")
            return

        try:
            self.feature_registry.save_to_disk(model_dir)
            logger.info(f"Feature tracking saved to {model_dir}")
        except Exception as e:
            logger.error(f"Failed to save feature tracking: {e}")

            try:
                model_dir = Path(model_dir)
                model_dir.mkdir(parents=True, exist_ok=True)

                with open(model_dir / "feature_names_by_type.json", 'w') as f:
                    json.dump(self.feature_names_by_type, f, indent=2)

                logger.info("Basic feature tracking saved as fallback")
            except Exception as e2:
                logger.error(f"Fallback feature tracking save failed: {e2}")

    # Additional methods for completeness
    def save_feature_vectors(self, features_df: pd.DataFrame, metadata: Dict[str, Any],
                             output_path: Path, split_name: str = None):
        """Save final feature vectors with comprehensive metadata"""

        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

        # Create split-specific filename if provided
        if split_name:
            features_filename = f"features_{split_name}_{timestamp}.parquet"
            metadata_filename = f"feature_metadata_{split_name}_{timestamp}.json"
        else:
            features_filename = f"features_{timestamp}.parquet"
            metadata_filename = f"feature_metadata_{timestamp}.json"

        # Save features in efficient format
        features_path = output_path / features_filename
        features_df.to_parquet(features_path, compression='snappy', index=True)

        # Create comprehensive metadata
        feature_metadata = {
            'extraction_info': {
                'timestamp': pd.Timestamp.now().isoformat(),
                'feature_count': len(features_df.columns),
                'record_count': len(features_df),
                'config_hash': self.config_hash,
                'split_name': split_name,
            },
            'feature_details': {
                'feature_names': list(features_df.columns),
                'feature_dtypes': {col: str(dtype) for col, dtype in features_df.dtypes.items()},
                'feature_names_by_type': self.feature_names_by_type.copy(),
            },
            'extractor_info': {
                'extractor_versions': {
                    name: getattr(ext, 'version', '1.0')
                    for name, ext in self.extractors.items()
                },
                'fitted_extractors': list(self.extractors.keys()),
                'initialization_errors': getattr(self, 'initialization_errors', {}),
            },
            'data_quality': {
                'missing_features_pct': (features_df.isnull().sum() / len(features_df) * 100).to_dict(),
                'feature_statistics': {
                    'numeric_features': features_df.select_dtypes(include=[np.number]).describe().to_dict(),
                    'categorical_features': {
                        col: features_df[col].value_counts().head(10).to_dict()
                        for col in features_df.select_dtypes(include=['object', 'category']).columns
                    }
                }
            },
            'cache_performance': self._get_cache_performance_summary(),
            'custom_metadata': metadata
        }

        # Save metadata
        metadata_path = output_path / metadata_filename
        with open(metadata_path, 'w') as f:
            json.dump(feature_metadata, f, indent=2, default=str)

        # Save feature registry for model deployment
        registry_path = output_path / f"feature_registry_{timestamp}.pkl"
        with open(registry_path, 'wb') as f:
            joblib.dump(self.feature_registry, f)

        logger.info(f"Feature vectors saved:")
        logger.info(f"  Features: {features_path}")
        logger.info(f"  Metadata: {metadata_path}")
        logger.info(f"  Registry: {registry_path}")
        logger.info(f"  Shape: {features_df.shape}")

        return {
            'features_path': str(features_path),
            'metadata_path': str(metadata_path),
            'registry_path': str(registry_path),
            'shape': features_df.shape
        }

    def _get_cache_performance_summary(self) -> Dict[str, Any]:
        """Get cache performance summary"""
        try:
            cache_stats = self.get_comprehensive_cache_report()
            return {
                'overall_hit_rate': cache_stats.get('overall_hit_rate', 0.0),
                'cache_enabled': cache_stats.get('cache_enabled', False),
                'total_cache_size_mb': sum(
                    cache_stats.get('advanced_text_cache', {}).get('cache_sizes', {}).values()
                )
            }
        except Exception as e:
            logger.warning(f"Failed to get cache performance summary: {e}")
            return {'error': str(e)}

    @classmethod
    def load_feature_vectors(cls, features_path: Path, metadata_path: Path = None,
                             registry_path: Path = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Load saved feature vectors with metadata"""

        features_path = Path(features_path)

        # Load features
        if features_path.suffix == '.parquet':
            features_df = pd.read_parquet(features_path)
        else:
            raise ValueError(f"Unsupported feature file format: {features_path.suffix}")

        # Load metadata if provided
        metadata = {}
        if metadata_path and Path(metadata_path).exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)

        # Load feature registry if provided
        feature_registry = None
        if registry_path and Path(registry_path).exists():
            with open(registry_path, 'rb') as f:
                feature_registry = joblib.load(f)

        logger.info(f"Loaded feature vectors: {features_df.shape}")

        return features_df, metadata, feature_registry

    def validate_feature_consistency(self, current_features: pd.DataFrame,
                                     reference_metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Validate feature consistency between training and inference"""

        validation_results = {
            'is_consistent': True,
            'issues': [],
            'warnings': []
        }

        # Check feature names
        reference_features = reference_metadata.get('feature_details', {}).get('feature_names', [])
        current_feature_names = list(current_features.columns)

        missing_features = set(reference_features) - set(current_feature_names)
        extra_features = set(current_feature_names) - set(reference_features)

        if missing_features:
            validation_results['issues'].append(f"Missing features: {list(missing_features)}")
            validation_results['is_consistent'] = False

        if extra_features:
            validation_results['warnings'].append(f"Extra features: {list(extra_features)}")

        # Check data types
        reference_dtypes = reference_metadata.get('feature_details', {}).get('feature_dtypes', {})
        for feature in current_feature_names:
            if feature in reference_dtypes:
                expected_dtype = reference_dtypes[feature]
                actual_dtype = str(current_features[feature].dtype)

                if expected_dtype != actual_dtype:
                    validation_results['warnings'].append(
                        f"Feature {feature} dtype mismatch: expected {expected_dtype}, got {actual_dtype}"
                    )

        # Check feature distributions (basic)
        reference_stats = reference_metadata.get('data_quality', {}).get('feature_statistics', {})
        numeric_features = reference_stats.get('numeric_features', {})

        for feature in current_features.select_dtypes(include=[np.number]).columns:
            if feature in numeric_features:
                reference_mean = numeric_features[feature].get('mean', 0)
                current_mean = current_features[feature].mean()

                # Check if mean has shifted significantly (>50%)
                if reference_mean != 0 and abs(current_mean - reference_mean) / abs(reference_mean) > 0.5:
                    validation_results['warnings'].append(
                        f"Feature {feature} mean shifted significantly: {reference_mean:.3f} -> {current_mean:.3f}"
                    )

        return validation_results
