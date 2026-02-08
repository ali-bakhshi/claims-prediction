import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Union

import joblib
import numpy as np
import pandas as pd

from .feature_pipeline import FeaturePipeline, FeatureRegistry
from ..utils.data_utils import simulate_raw_data_from_processed
from ...data.loaders import ClaimsDataLoader
from ...data.processors import DataProcessor

logger = logging.getLogger(__name__)


class TestPipeline:
    """
    Text prediction pipeline for generating predictions on test data using latest trained model.
    Handles feature consistency, claim-level aggregation, and provides comprehensive prediction outputs.
    """

    def __init__(self, config, model_dir: Union[str, Path]):
        """
        Initialize the text prediction pipeline

        Args:
            config: Configuration object with pipeline settings
            model_dir: Directory containing the trained model and feature tracking files
        """
        self.config = config
        self.model_dir = Path(model_dir)
        self.model = None
        self.feature_pipeline = None
        self.feature_registry = None
        self.prediction_metadata = {}

        # Initialize components
        self._initialize_components()
        self._load_model_artifacts()

    def _initialize_components(self):
        """Initialize data processing components - EXACTLY like training"""
        try:
            # Use SAME components as training pipeline
            self.data_loader = ClaimsDataLoader(self.config)
            self.data_processor = DataProcessor(self.config)

            # CRITICAL: Use same data splitter to recreate splits
            from ...data.splitter import DataSplitter
            self.data_splitter = DataSplitter(self.config)

            # Azure authenticator - handle same as training
            if getattr(self.config.features, 'use_llm_features', False):
                try:
                    from ..utils.azure_auth import AzureAuthenticator
                    self.azure_authenticator = AzureAuthenticator(self.config.azure)
                    logger.info("Azure authenticator initialized for LLM features")
                except Exception as e:
                    logger.warning(f"Azure auth failed: {e}. LLM features will be disabled.")
                    self.config.features.use_llm_features = False
                    self.azure_authenticator = None
            else:
                self.azure_authenticator = None

            logger.info("Data processing components initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize components: {e}")
            raise RuntimeError(f"Component initialization failed: {e}")

    def _load_feature_pipeline(self):
        """Load feature pipeline with better error handling"""
        try:
            # Method 1: Try to load saved pipeline directly
            pipeline_path = self.model_dir / "feature_pipeline.pkl"
            if pipeline_path.exists() and pipeline_path.stat().st_size > 1000:
                try:
                    self.feature_pipeline = joblib.load(pipeline_path)

                    # CRITICAL: Re-set azure authenticator after loading
                    if hasattr(self.feature_pipeline, 'azure_authenticator'):
                        self.feature_pipeline.azure_authenticator = self.azure_authenticator

                    # Re-set cache objects that may not serialize
                    for name, extractor in self.feature_pipeline.extractors.items():
                        if hasattr(extractor, 'azure_authenticator'):
                            extractor.azure_authenticator = self.azure_authenticator

                    if self.feature_pipeline.fitted:
                        logger.info("Feature pipeline loaded successfully from saved file")
                        return
                    else:
                        logger.warning("Loaded pipeline not marked as fitted")

                except Exception as e:
                    logger.warning(f"Failed to load saved pipeline: {e}")

            # Method 2: Reconstruct pipeline with feature tracking
            logger.info("Reconstructing feature pipeline with tracking...")
            self.feature_pipeline = FeaturePipeline.load_with_feature_tracking(
                self.config,
                self.model_dir,
                self.azure_authenticator
            )

            if not self.feature_pipeline.fitted:
                logger.error("Reconstructed feature pipeline is not fitted")
                raise RuntimeError("Feature pipeline must be fitted for predictions")

            logger.info("Feature pipeline reconstructed with tracking enabled")

        except Exception as e:
            logger.error(f"Failed to load feature pipeline: {e}")
            raise RuntimeError("Could not load feature pipeline")

    def predict_from_original_data_sources(self,
                                           include_probabilities: bool = True,
                                           include_explanations: bool = False,
                                           use_test_split: bool = True) -> Dict[str, Any]:
        """
        FIXED: Generate predictions by recreating the exact same data processing as training
        """
        logger.info("=" * 60)
        logger.info("STARTING TEST PREDICTION WITH ORIGINAL DATA SOURCES")
        logger.info("=" * 60)

        prediction_start = datetime.now()

        try:
            # STEP 0: Try to load saved test data first (most reliable)
            test_raw_data = None
            y_test = None
            data_source = None

            if use_test_split:
                logger.info("Step 0: Attempting to load saved test data from training...")
                test_raw_data, y_test, data_source = self._load_saved_test_data()

                if test_raw_data is not None:
                    logger.info(f"✓ Using saved test data from training: {data_source}")
                    # Process the saved raw data
                    prediction_data = self._process_raw_data_for_prediction(test_raw_data)
                else:
                    logger.info("No saved test data found - will recreate from original sources")

            # STEP 1-3: Only if no saved test data available
            if test_raw_data is None:
                # Step 1: Load raw data using SAME loader as training
                logger.info("Step 1: Loading raw data using same loader as training...")
                raw_data = self.data_loader.load_all_data()

                total_raw_records = sum(len(df) for df in raw_data.values())
                logger.info(f"Raw data loaded: {total_raw_records:,} total records across {len(raw_data)} datasets")

                # Step 2: Process data using SAME processor as training
                logger.info("Step 2: Processing data with same aggregation as training...")
                processed_data = self.data_processor.process_full_pipeline(raw_data)

                logger.info(f"Data processed: {len(processed_data)} claims after aggregation")

                # Step 3: Split data using SAME splitter as training (if requested)
                if use_test_split:
                    logger.info("Step 3: Recreating test split using same splitter...")

                    # CRITICAL: Verify configuration consistency
                    self._verify_split_configuration()

                    train_df, val_df, test_df = self.data_splitter.split_data_with_validation(processed_data)

                    # Use ONLY the test split for prediction
                    prediction_data = test_df.copy()
                    y_test = test_df['target'].values if 'target' in test_df.columns else None
                    data_source = "recreated_test_split"

                    logger.info(f"Using recreated test split: {len(prediction_data)} claims")
                    logger.info(f"Ground truth available: {y_test is not None}")

                    # CRITICAL: Validate no data leakage
                    self._validate_no_data_leakage(train_df, val_df, test_df)

                else:
                    logger.info("Step 3: Using all processed data for prediction...")
                    prediction_data = processed_data.copy()
                    y_test = processed_data['target'].values if 'target' in processed_data.columns else None
                    data_source = "all_processed_data"

            # Step 4: Extract features using trained pipeline
            logger.info("Step 4: Extracting features using trained pipeline...")
            features_df = self._extract_features_for_prediction(prediction_data)

            # Step 5: Generate predictions
            logger.info("Step 5: Generating predictions...")
            predictions_dict = self._generate_predictions(features_df, include_probabilities)

            # Step 6: Calculate performance metrics if ground truth available
            performance_metrics = None
            if y_test is not None:
                logger.info("Step 6: Computing performance metrics with ground truth...")
                performance_metrics = self._compute_performance_metrics(predictions_dict, y_test)

                if performance_metrics and 'error' not in performance_metrics:
                    accuracy = performance_metrics.get('accuracy', 0)
                    logger.info(f"Test Accuracy: {accuracy:.4f}")
                    if 'roc_auc' in performance_metrics:
                        roc_auc = performance_metrics.get('roc_auc', 0)
                        logger.info(f"Test ROC-AUC: {roc_auc:.4f}")

            # Step 7: Format results
            logger.info("Step 7: Formatting comprehensive results...")
            results = self._format_test_results(
                predictions_dict, prediction_data, features_df,
                include_explanations, prediction_start,
                performance_metrics, use_test_split
            )

            logger.info(f"Test prediction pipeline completed successfully")
            logger.info(
                f"Processed {len(prediction_data)} claims in {(datetime.now() - prediction_start).total_seconds():.1f}s")

            return results

        except Exception as e:
            logger.error(f"Test prediction pipeline failed: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return {
                'error': str(e),
                'timestamp': prediction_start.isoformat(),
                'status': 'failed'
            }

    def _load_saved_test_data(self) -> tuple:
        """Try to load saved test data from training artifacts"""

        model_dir = self.model_dir

        # Try different saved test data formats
        test_data_options = [
            ('test_raw_data.pkl', 'raw_data_format'),
            ('test_processed_data.pkl', 'processed_format'),
            ('test_data.pkl', 'legacy_format')
        ]

        for filename, format_type in test_data_options:
            file_path = model_dir / filename
            if file_path.exists():
                try:
                    import pickle
                    with open(file_path, 'rb') as f:
                        data = pickle.load(f)

                    if format_type == 'raw_data_format':
                        # Already in correct format
                        test_raw_data = data
                    elif format_type == 'processed_format':
                        # Convert processed DataFrame to raw format
                        test_raw_data = simulate_raw_data_from_processed(data)
                    else:
                        # Handle legacy format
                        if isinstance(data, dict):
                            test_raw_data = data
                        else:
                            test_raw_data = simulate_raw_data_from_processed(data)

                    # Try to load corresponding labels
                    y_test = None
                    y_test_path = model_dir / "y_test.pkl"
                    if y_test_path.exists():
                        with open(y_test_path, 'rb') as f:
                            y_test = pickle.load(f)

                    return test_raw_data, y_test, f"saved_training_artifacts/{filename}"

                except Exception as e:
                    logger.warning(f"Failed to load {filename}: {e}")
                    continue

        return None, None, None

    def _verify_split_configuration(self):
        """Verify that split configuration matches training"""

        # Try to load saved split configuration
        split_config_path = self.model_dir / "split_config.json"

        if split_config_path.exists():
            try:
                import json
                with open(split_config_path, 'r') as f:
                    saved_config = json.load(f)

                # Compare with current configuration
                current_config = {
                    'random_state': getattr(self.config.data, 'random_state', 42),
                    'test_size': getattr(self.config.data, 'test_size', 0.2),
                    'validation_size': getattr(self.config.data, 'validation_size', 0.2),
                    'split_strategy': getattr(self.config.data, 'split_strategy', 'random')
                }

                mismatches = []
                for key, current_value in current_config.items():
                    saved_value = saved_config.get(key)
                    if saved_value != current_value:
                        mismatches.append(f"{key}: training={saved_value}, current={current_value}")

                if mismatches:
                    logger.warning("Split configuration mismatches detected:")
                    for mismatch in mismatches:
                        logger.warning(f"  {mismatch}")
                    logger.warning("Test split may not match training exactly")
                else:
                    logger.info("✓ Split configuration matches training")

            except Exception as e:
                logger.warning(f"Could not verify split configuration: {e}")

    def _validate_no_data_leakage(self, train_df, val_df, test_df):
        """Validate no data leakage between splits"""

        if 'claimnumber' in train_df.columns and 'claimnumber' in test_df.columns:
            train_claims = set(train_df['claimnumber'])
            val_claims = set(val_df['claimnumber'])
            test_claims = set(test_df['claimnumber'])

            train_test_overlap = train_claims & test_claims
            train_val_overlap = train_claims & val_claims
            val_test_overlap = val_claims & test_claims

            total_overlap = len(train_test_overlap) + len(train_val_overlap) + len(val_test_overlap)

            if total_overlap > 0:
                logger.error(f"CRITICAL: Data leakage detected!")
                logger.error(f"  Train-Test overlap: {len(train_test_overlap)} claims")
                logger.error(f"  Train-Val overlap: {len(train_val_overlap)} claims")
                logger.error(f"  Val-Test overlap: {len(val_test_overlap)} claims")
                raise ValueError("Data leakage: Same claims appear in multiple splits")
            else:
                logger.info("✓ No data leakage detected between splits")
        else:
            logger.warning("Cannot validate data leakage - no claim identifiers found")

    def _compute_performance_metrics(self, predictions_dict: Dict[str, Any], y_true: np.ndarray) -> Dict[str, Any]:
        """Compute actual performance metrics using ground truth labels"""

        try:
            from sklearn.metrics import (
                accuracy_score, precision_recall_fscore_support,
                roc_auc_score, classification_report, confusion_matrix
            )

            # Extract predictions
            predictions = np.array(predictions_dict['predictions'])
            probabilities = predictions_dict.get('probabilities', [])

            if len(predictions) != len(y_true):
                logger.error(f"Prediction length mismatch: {len(predictions)} vs {len(y_true)}")
                return {'error': 'Prediction length mismatch with ground truth'}

            # Compute metrics
            metrics = {
                'accuracy': float(accuracy_score(y_true, predictions)),
                'confusion_matrix': confusion_matrix(y_true, predictions).tolist()
            }

            # Precision, Recall, F1
            precision, recall, f1, support = precision_recall_fscore_support(y_true, predictions, average=None)
            metrics.update({
                'precision_per_class': precision.tolist(),
                'recall_per_class': recall.tolist(),
                'f1_per_class': f1.tolist(),
                'support_per_class': support.tolist()
            })

            # Macro and micro averages
            precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(y_true, predictions,
                                                                                         average='macro')
            precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(y_true, predictions,
                                                                                         average='micro')

            metrics.update({
                'precision_macro': float(precision_macro),
                'recall_macro': float(recall_macro),
                'f1_macro': float(f1_macro),
                'precision_micro': float(precision_micro),
                'recall_micro': float(recall_micro),
                'f1_micro': float(f1_micro)
            })

            # ROC-AUC for binary classification
            if probabilities and len(probabilities[0]) == 2:
                try:
                    prob_positive = [p[1] for p in probabilities]
                    metrics['roc_auc'] = float(roc_auc_score(y_true, prob_positive))
                except Exception as e:
                    logger.warning(f"ROC-AUC computation failed: {e}")

            # Classification report
            metrics['classification_report'] = classification_report(y_true, predictions, output_dict=True)

            logger.info("Performance metrics computed successfully")
            return metrics

        except Exception as e:
            logger.error(f"Failed to compute performance metrics: {e}")
            return {'error': str(e)}

    def _format_test_results(self, predictions_dict: Dict[str, Any],
                             prediction_data: pd.DataFrame,
                             features_df: pd.DataFrame,
                             include_explanations: bool,
                             prediction_start: datetime,
                             performance_metrics: Dict[str, Any] = None,
                             used_test_split: bool = True) -> Dict[str, Any]:
        """Format test results with performance metrics"""

        if 'error' in predictions_dict:
            return predictions_dict

        # Base results structure
        results = {
            'metadata': {
                'timestamp': prediction_start.isoformat(),
                'processing_time_seconds': (datetime.now() - prediction_start).total_seconds(),
                'model_directory': str(self.model_dir),
                'total_claims': len(prediction_data),
                'features_used': len(features_df.columns),
                'data_source': 'original_training_sources',
                'used_test_split': used_test_split,
                'has_ground_truth': performance_metrics is not None
            },
            'predictions': {
                'binary_predictions': predictions_dict['predictions'],
                'prediction_summary': {
                    'total_predictions': predictions_dict['prediction_count'],
                    'positive_predictions': predictions_dict['positive_predictions'],
                    'negative_predictions': predictions_dict['negative_predictions'],
                    'positive_rate': predictions_dict['positive_predictions'] / predictions_dict['prediction_count'] if
                    predictions_dict['prediction_count'] > 0 else 0
                }
            }
        }

        # Add probabilities if available
        if 'probabilities' in predictions_dict:
            results['predictions']['probabilities'] = predictions_dict['probabilities']
            results['predictions']['probability_stats'] = predictions_dict.get('probability_stats', {})
            results['predictions']['confidence_analysis'] = predictions_dict.get('confidence_analysis', {})

        # Add performance metrics if available
        if performance_metrics and 'error' not in performance_metrics:
            results['performance_metrics'] = performance_metrics
            results['test_validation'] = {
                'validation_type': 'ground_truth_comparison',
                'metrics_reliable': True,
                'test_passed': performance_metrics.get('accuracy', 0) > 0.5  # Basic threshold
            }

        # Add claim-level results
        claim_results = []
        for i, (idx, row) in enumerate(prediction_data.iterrows()):
            claim_result = {
                'claim_index': int(idx),
                'prediction': int(predictions_dict['predictions'][i]),
            }

            # Add claim identifier if available
            if 'claimnumber' in prediction_data.columns:
                claim_result['claim_number'] = row['claimnumber']

            # Add probabilities if available
            if 'probabilities' in predictions_dict:
                if len(predictions_dict['probabilities'][i]) == 2:
                    claim_result['probability_positive'] = float(predictions_dict['probabilities'][i][1])
                    claim_result['probability_negative'] = float(predictions_dict['probabilities'][i][0])
                    claim_result['confidence'] = max(predictions_dict['probabilities'][i])

            # Add ground truth if available
            if 'target' in prediction_data.columns:
                claim_result['actual'] = int(row['target'])
                claim_result['correct'] = claim_result['prediction'] == claim_result['actual']

            claim_results.append(claim_result)

        results['claim_level_results'] = claim_results

        return results

    def _load_model_artifacts(self):
        """Load trained model and feature tracking artifacts"""
        logger.info(f"Loading model artifacts from {self.model_dir}")

        if not self.model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

        # Load feature tracking (critical for consistency)
        self._load_feature_tracking()

        # Load feature pipeline with tracking
        self._load_feature_pipeline()

        # Load trained model
        self._load_trained_model()

        # Load training metadata
        self._load_training_metadata()

        logger.info("Model artifacts loaded successfully")

    def _load_feature_tracking(self):
        """Load feature registry for consistent feature generation"""
        try:
            self.feature_registry = FeatureRegistry.load_from_disk(self.model_dir)
            logger.info(f"Feature registry loaded: {len(self.feature_registry.final_feature_order)} features tracked")

            # Log feature breakdown
            for ftype, fnames in self.feature_registry.feature_names_by_type.items():
                logger.info(f"  {ftype}: {len(fnames)} features")

        except Exception as e:
            logger.error(f"Failed to load feature tracking: {e}")
            raise RuntimeError("Feature tracking is required for consistent predictions")

    def _load_trained_model(self):
        """Load the trained model"""
        model_files = [
            "final_model.pkl",
            "final_model_clean.pkl"
        ]

        model_loaded = False

        for model_file in model_files:
            model_path = self.model_dir / model_file
            if model_path.exists():
                try:
                    self.model = joblib.load(model_path)
                    logger.info(f"Model loaded from {model_file}")

                    # Validate model has required methods
                    if not (hasattr(self.model, 'predict') and hasattr(self.model, 'predict_proba')):
                        raise ValueError("Model missing required prediction methods")

                    model_loaded = True
                    break

                except Exception as e:
                    logger.warning(f"Failed to load {model_file}: {e}")
                    continue

        if not model_loaded:
            # Try to load from components
            logger.info("Attempting to load model from components...")
            try:
                self._load_model_from_components()
                model_loaded = True
            except Exception as e:
                logger.error(f"Component loading failed: {e}")

        if not model_loaded:
            raise RuntimeError("Could not load trained model from any available file")

    def _load_model_from_components(self):
        """Load model from individual components if full model failed"""
        components_dir = self.model_dir / "model_components"

        if not components_dir.exists():
            raise FileNotFoundError("No model components directory found")

        # Load model metadata
        metadata_path = components_dir / "model_metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError("Model metadata not found")

        with open(metadata_path, 'r') as f:
            model_metadata = json.load(f)

        # For ensemble models, try to reconstruct
        if model_metadata.get('model_type') == 'EnsembleModel':
            logger.info("Reconstructing ensemble model from components...")

            # This would require importing the EnsembleModel class
            from ..models.ensemble import EnsembleModel

            # Create new ensemble model
            reconstructed_model = EnsembleModel(self.config)

            # Load individual base models
            base_models = {}
            for component in model_metadata.get('components', []):
                model_name = component['name']
                model_file = component['file']
                model_path = components_dir / model_file

                if model_path.exists():
                    try:
                        base_model = joblib.load(model_path)
                        base_models[model_name] = base_model
                        logger.info(f"Loaded base model: {model_name}")
                    except Exception as e:
                        logger.warning(f"Failed to load base model {model_name}: {e}")

            if not base_models:
                raise ValueError("No base models could be loaded")

            # Set base models and other attributes
            reconstructed_model.base_models = base_models

            # Load weights if available
            weights_path = components_dir / "ensemble_weights.json"
            if weights_path.exists():
                with open(weights_path, 'r') as f:
                    reconstructed_model.weights = json.load(f)

            # Mark as fitted
            reconstructed_model.fitted = True

            self.model = reconstructed_model
            logger.info("Ensemble model reconstructed from components")
        else:
            raise ValueError(f"Cannot reconstruct model type: {model_metadata.get('model_type')}")

    def _load_training_metadata(self):
        """Load training metadata for validation"""
        metadata_path = self.model_dir / "training_metadata.json"

        if metadata_path.exists():
            try:
                with open(metadata_path, 'r') as f:
                    self.training_metadata = json.load(f)
                logger.info("Training metadata loaded")
            except Exception as e:
                logger.warning(f"Failed to load training metadata: {e}")
                self.training_metadata = {}
        else:
            logger.warning("No training metadata found")
            self.training_metadata = {}

    def predict_from_raw_data(self, raw_data: Dict[str, pd.DataFrame],
                              include_probabilities: bool = True,
                              include_explanations: bool = False,
                              output_format: str = 'detailed') -> Dict[str, Any]:
        """
        Generate predictions from raw data (same format as training)

        Args:
            raw_data: Dictionary of raw DataFrames (same structure as training)
            include_probabilities: Whether to include prediction probabilities
            include_explanations: Whether to include prediction explanations
            output_format: 'simple', 'detailed', or 'comprehensive'

        Returns:
            Dictionary containing predictions and metadata
        """
        logger.info("=" * 60)
        logger.info("STARTING TEXT PREDICTION PIPELINE")
        logger.info("=" * 60)

        prediction_start = datetime.now()

        try:
            # Step 1: Process raw data (includes claim-level aggregation)
            logger.info("Step 1: Processing and aggregating raw data...")
            processed_data = self._process_raw_data_for_prediction(raw_data)

            # Step 2: Extract features using trained pipeline
            logger.info("Step 2: Extracting features...")
            features_df = self._extract_features_for_prediction(processed_data)

            # Step 3: Generate predictions
            logger.info("Step 3: Generating predictions...")
            predictions_dict = self._generate_predictions(features_df, include_probabilities)

            # Step 4: Post-process and format results
            logger.info("Step 4: Formatting results...")
            results = self._format_prediction_results(
                predictions_dict, processed_data, features_df,
                include_explanations, output_format, prediction_start
            )

            logger.info(f"Prediction pipeline completed successfully")
            logger.info(
                f"Processed {len(processed_data)} claims in {(datetime.now() - prediction_start).total_seconds():.1f}s")

            return results

        except Exception as e:
            logger.error(f"Prediction pipeline failed: {e}")
            return {
                'error': str(e),
                'timestamp': prediction_start.isoformat(),
                'status': 'failed'
            }

    def predict_from_processed_data(self, processed_df: pd.DataFrame,
                                    include_probabilities: bool = True,
                                    include_explanations: bool = False) -> Dict[str, Any]:
        """
        Generate predictions from already processed claim-level data

        Args:
            processed_df: DataFrame with claim-level aggregated data
            include_probabilities: Whether to include prediction probabilities
            include_explanations: Whether to include prediction explanations

        Returns:
            Dictionary containing predictions and metadata
        """
        logger.info("Generating predictions from processed claim data...")

        try:
            # Extract features
            features_df = self._extract_features_for_prediction(processed_df)

            # Generate predictions
            predictions_dict = self._generate_predictions(features_df, include_probabilities)

            # Format results
            results = self._format_prediction_results(
                predictions_dict, processed_df, features_df,
                include_explanations, 'detailed', datetime.now()
            )

            return results

        except Exception as e:
            logger.error(f"Prediction from processed data failed: {e}")
            return {'error': str(e), 'status': 'failed'}

    def _process_raw_data_for_prediction(self, raw_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Process raw data using same pipeline as training (with claim aggregation)"""
        logger.info("Processing raw data for prediction...")

        # Use the same data processor as training
        processed_data = self.data_processor.process_full_pipeline(raw_data)

        logger.info(f"Data processing complete: {len(processed_data)} claims")

        # Log aggregation results
        if 'total_communications' in processed_data.columns:
            comm_stats = processed_data['total_communications'].describe()
            logger.info(f"Communications per claim - Mean: {comm_stats['mean']:.1f}")

        if 'notetext_clean' in processed_data.columns:
            text_lengths = processed_data['notetext_clean'].str.len()
            logger.info(f"Text lengths - Mean: {text_lengths.mean():.0f}")

        return processed_data

    def _extract_features_for_prediction(self, processed_df: pd.DataFrame) -> pd.DataFrame:
        """Extract features using trained feature pipeline"""
        logger.info("Extracting features for prediction...")

        if not self.feature_pipeline or not self.feature_pipeline.fitted:
            raise RuntimeError("Feature pipeline not available or not fitted")

        # Validate required columns
        required_columns = ['notetext_clean']
        missing_columns = [col for col in required_columns if col not in processed_df.columns]

        if missing_columns:
            logger.error(f"Missing required columns: {missing_columns}")
            logger.error(f"Available columns: {list(processed_df.columns)}")
            raise ValueError(f"Required columns missing: {missing_columns}")

        # Extract features using fitted pipeline
        features_df = self.feature_pipeline.transform(processed_df, split_type='prediction')

        # Validate feature consistency with training
        expected_features = self.feature_registry.final_feature_order
        actual_features = list(features_df.columns)

        if len(actual_features) != len(expected_features):
            logger.warning(f"Feature count mismatch: expected {len(expected_features)}, got {len(actual_features)}")

        # Check for critical missing features
        missing_features = set(expected_features) - set(actual_features)
        if missing_features:
            logger.warning(f"Missing features: {len(missing_features)} features")
            if len(missing_features) > len(expected_features) * 0.1:
                logger.error("Too many missing features for reliable predictions")
                raise ValueError("Feature consistency validation failed")

        logger.info(f"Feature extraction complete: {features_df.shape}")
        return features_df

    def _generate_predictions(self, features_df: pd.DataFrame,
                              include_probabilities: bool = True) -> Dict[str, Any]:
        """Generate predictions using trained model"""
        logger.info("Generating model predictions...")

        if features_df.empty:
            logger.warning("No features available for prediction")
            return {'predictions': [], 'probabilities': [], 'error': 'No features'}

        try:
            # Generate predictions
            predictions = self.model.predict(features_df)

            results = {
                'predictions': predictions.tolist(),
                'prediction_count': len(predictions),
                'positive_predictions': int(np.sum(predictions == 1)) if len(np.unique(predictions)) > 1 else 0,
                'negative_predictions': int(np.sum(predictions == 0)) if len(np.unique(predictions)) > 1 else len(
                    predictions)
            }

            # Generate probabilities if requested
            if include_probabilities:
                probabilities = self.model.predict_proba(features_df)
                results['probabilities'] = probabilities.tolist()

                # Add probability statistics
                if probabilities.shape[1] == 2:  # Binary classification
                    positive_probs = probabilities[:, 1]
                    results['probability_stats'] = {
                        'mean_positive_prob': float(np.mean(positive_probs)),
                        'median_positive_prob': float(np.median(positive_probs)),
                        'min_positive_prob': float(np.min(positive_probs)),
                        'max_positive_prob': float(np.max(positive_probs)),
                        'std_positive_prob': float(np.std(positive_probs))
                    }

                    # Confidence metrics
                    high_confidence_threshold = 0.8
                    low_confidence_threshold = 0.2

                    high_confidence_count = np.sum((positive_probs >= high_confidence_threshold) |
                                                   (positive_probs <= (1 - high_confidence_threshold)))

                    results['confidence_analysis'] = {
                        'high_confidence_predictions': int(high_confidence_count),
                        'high_confidence_rate': float(high_confidence_count / len(positive_probs)),
                        'uncertain_predictions': int(np.sum((positive_probs > low_confidence_threshold) &
                                                            (positive_probs < high_confidence_threshold)))
                    }

            logger.info(f"Predictions generated: {len(predictions)} samples")
            if 'positive_predictions' in results:
                logger.info(
                    f"Positive predictions: {results['positive_predictions']} ({results['positive_predictions'] / len(predictions):.1%})")

            return results

        except Exception as e:
            logger.error(f"Prediction generation failed: {e}")
            return {'error': str(e), 'predictions': [], 'probabilities': []}

    def _format_prediction_results(self, predictions_dict: Dict[str, Any],
                                   processed_df: pd.DataFrame,
                                   features_df: pd.DataFrame,
                                   include_explanations: bool,
                                   output_format: str,
                                   prediction_start: datetime) -> Dict[str, Any]:
        """Format prediction results according to specified format"""

        if 'error' in predictions_dict:
            return predictions_dict

        # Base results
        results = {
            'metadata': {
                'timestamp': prediction_start.isoformat(),
                'processing_time_seconds': (datetime.now() - prediction_start).total_seconds(),
                'model_directory': str(self.model_dir),
                'total_claims': len(processed_df),
                'features_used': len(features_df.columns),
                'output_format': output_format
            },
            'predictions': {
                'binary_predictions': predictions_dict['predictions'],
                'prediction_summary': {
                    'total_predictions': predictions_dict['prediction_count'],
                    'positive_predictions': predictions_dict['positive_predictions'],
                    'negative_predictions': predictions_dict['negative_predictions'],
                    'positive_rate': predictions_dict['positive_predictions'] / predictions_dict['prediction_count'] if
                    predictions_dict['prediction_count'] > 0 else 0
                }
            }
        }

        # Add probabilities if available
        if 'probabilities' in predictions_dict:
            results['predictions']['probabilities'] = predictions_dict['probabilities']
            results['predictions']['probability_stats'] = predictions_dict.get('probability_stats', {})
            results['predictions']['confidence_analysis'] = predictions_dict.get('confidence_analysis', {})

        # Add claim-level results for detailed/comprehensive formats
        if output_format in ['detailed', 'comprehensive']:
            claim_results = []

            for i, (idx, row) in enumerate(processed_df.iterrows()):
                claim_result = {
                    'claim_index': int(idx),
                    'prediction': int(predictions_dict['predictions'][i]),
                }

                # Add claim identifier if available
                if 'claimnumber' in processed_df.columns:
                    claim_result['claim_number'] = row['claimnumber']

                # Add probabilities if available
                if 'probabilities' in predictions_dict:
                    if len(predictions_dict['probabilities'][i]) == 2:
                        claim_result['probability_positive'] = float(predictions_dict['probabilities'][i][1])
                        claim_result['probability_negative'] = float(predictions_dict['probabilities'][i][0])
                        claim_result['confidence'] = max(predictions_dict['probabilities'][i])

                # Add key claim features for comprehensive format
                if output_format == 'comprehensive':
                    claim_result['claim_features'] = {
                        'total_communications': row.get('total_communications', 0),
                        'communication_span_days': row.get('communication_span_days', 0),
                        'text_length': len(str(row.get('notetext_clean', '')))
                    }

                claim_results.append(claim_result)

            results['claim_level_results'] = claim_results

        # Add feature importance analysis if comprehensive
        if output_format == 'comprehensive':
            try:
                if hasattr(self.model, 'get_feature_importance'):
                    feature_importance = self.model.get_feature_importance()
                    if feature_importance:
                        # Get top features
                        sorted_importance = sorted(feature_importance.items(),
                                                   key=lambda x: x[1], reverse=True)

                        results['feature_analysis'] = {
                            'top_10_features': sorted_importance[:10],
                            'total_features': len(feature_importance),
                            'feature_importance_by_type': self._analyze_importance_by_type(feature_importance)
                        }
            except Exception as e:
                logger.warning(f"Feature importance analysis failed: {e}")

        # Add model validation info
        results['model_info'] = {
            'model_type': type(self.model).__name__,
            'feature_tracking_enabled': True,
            'expected_feature_count': len(self.feature_registry.final_feature_order),
            'training_metadata': self.training_metadata.get('training_completed', 'Unknown')
        }

        # Add recommendations based on results
        results['recommendations'] = self._generate_prediction_recommendations(predictions_dict, results)

        return results

    def _analyze_importance_by_type(self, feature_importance: Dict[str, float]) -> Dict[str, Any]:
        """Analyze feature importance by extractor type"""
        importance_by_type = {}

        for feature_type, feature_names in self.feature_registry.feature_names_by_type.items():
            type_importance = []
            total_importance = 0

            for feature_name in feature_names:
                if feature_name in feature_importance:
                    importance = feature_importance[feature_name]
                    type_importance.append((feature_name, importance))
                    total_importance += importance

            if type_importance:
                importance_by_type[feature_type] = {
                    'total_importance': total_importance,
                    'average_importance': total_importance / len(type_importance),
                    'top_features': sorted(type_importance, key=lambda x: x[1], reverse=True)[:3]
                }

        return importance_by_type

    def _generate_prediction_recommendations(self, predictions_dict: Dict[str, Any],
                                             results: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on prediction results"""
        recommendations = []

        # Prediction distribution analysis
        positive_rate = results['predictions']['prediction_summary']['positive_rate']

        if positive_rate > 0.8:
            recommendations.append("High approval rate detected - consider reviewing model calibration")
        elif positive_rate < 0.1:
            recommendations.append("Very low approval rate - verify data quality and model performance")

        # Confidence analysis
        if 'confidence_analysis' in predictions_dict:
            high_conf_rate = predictions_dict['confidence_analysis']['high_confidence_rate']
            if high_conf_rate < 0.6:
                recommendations.append("Many uncertain predictions - consider collecting more training data")

        # Feature consistency
        expected_features = len(self.feature_registry.final_feature_order)
        actual_features = results['metadata']['features_used']

        if actual_features < expected_features * 0.9:
            recommendations.append("Feature count lower than expected - verify feature pipeline consistency")

        return recommendations

    def save_predictions(self, results: Dict[str, Any], output_path: Union[str, Path],
                         save_format: str = 'json') -> str:
        """
        Save prediction results to file

        Args:
            results: Prediction results dictionary
            output_path: Path to save predictions
            save_format: 'json', 'csv', or 'excel'

        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if save_format == 'json':
            output_file = output_path.with_suffix('.json')
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False, default=str)

        elif save_format == 'csv':
            if 'claim_level_results' not in results:
                raise ValueError("CSV format requires claim-level results")

            # Create DataFrame from claim results
            claim_df = pd.DataFrame(results['claim_level_results'])
            output_file = output_path.with_suffix('.csv')
            claim_df.to_csv(output_file, index=False)

        elif save_format == 'excel':
            if 'claim_level_results' not in results:
                raise ValueError("Excel format requires claim-level results")

            output_file = output_path.with_suffix('.xlsx')

            with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
                # Claim-level results
                claim_df = pd.DataFrame(results['claim_level_results'])
                claim_df.to_excel(writer, sheet_name='Predictions', index=False)

                # Summary sheet
                summary_data = {
                    'Metric': ['Total Claims', 'Positive Predictions', 'Negative Predictions',
                               'Positive Rate', 'Processing Time (s)'],
                    'Value': [
                        results['predictions']['prediction_summary']['total_predictions'],
                        results['predictions']['prediction_summary']['positive_predictions'],
                        results['predictions']['prediction_summary']['negative_predictions'],
                        f"{results['predictions']['prediction_summary']['positive_rate']:.2%}",
                        f"{results['metadata']['processing_time_seconds']:.1f}"
                    ]
                }
                summary_df = pd.DataFrame(summary_data)
                summary_df.to_excel(writer, sheet_name='Summary', index=False)

        else:
            raise ValueError(f"Unsupported save format: {save_format}")

        logger.info(f"Predictions saved to {output_file}")
        return str(output_file)

    def batch_predict(self, data_sources: List[Dict[str, Any]],
                      batch_size: int = 1000,
                      include_probabilities: bool = True) -> Dict[str, Any]:
        """
        Process multiple data sources in batches

        Args:
            data_sources: List of dictionaries with 'name' and 'data' keys
            batch_size: Number of claims to process per batch
            include_probabilities: Whether to include probabilities

        Returns:
            Aggregated results from all batches
        """
        logger.info(f"Starting batch prediction for {len(data_sources)} data sources")

        all_results = []
        processing_stats = {
            'total_sources': len(data_sources),
            'total_claims': 0,
            'successful_sources': 0,
            'failed_sources': 0,
            'processing_errors': []
        }

        for i, source in enumerate(data_sources):
            logger.info(f"Processing source {i + 1}/{len(data_sources)}: {source.get('name', 'unnamed')}")

            try:
                # Process this data source
                source_results = self.predict_from_raw_data(
                    source['data'],
                    include_probabilities=include_probabilities,
                    output_format='detailed'
                )

                if 'error' not in source_results:
                    source_results['source_name'] = source.get('name', f'source_{i}')
                    all_results.append(source_results)

                    processing_stats['successful_sources'] += 1
                    processing_stats['total_claims'] += source_results['metadata']['total_claims']
                else:
                    processing_stats['failed_sources'] += 1
                    processing_stats['processing_errors'].append({
                        'source': source.get('name', f'source_{i}'),
                        'error': source_results['error']
                    })

            except Exception as e:
                logger.error(f"Failed to process source {source.get('name', f'source_{i}')}: {e}")
                processing_stats['failed_sources'] += 1
                processing_stats['processing_errors'].append({
                    'source': source.get('name', f'source_{i}'),
                    'error': str(e)
                })

        # Aggregate results
        aggregated_results = {
            'batch_processing_stats': processing_stats,
            'individual_results': all_results,
            'aggregated_predictions': self._aggregate_batch_results(all_results) if all_results else {},
            'timestamp': datetime.now().isoformat()
        }

        logger.info(
            f"Batch processing complete: {processing_stats['successful_sources']}/{processing_stats['total_sources']} sources successful")
        return aggregated_results

    def _aggregate_batch_results(self, all_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate results from multiple batches"""
        if not all_results:
            return {}

        # Aggregate basic statistics
        total_predictions = sum(r['predictions']['prediction_summary']['total_predictions'] for r in all_results)
        total_positive = sum(r['predictions']['prediction_summary']['positive_predictions'] for r in all_results)
        total_negative = sum(r['predictions']['prediction_summary']['negative_predictions'] for r in all_results)

        # Aggregate probability statistics if available
        prob_stats = {}
        if all('probability_stats' in r['predictions'] for r in all_results):
            all_means = [r['predictions']['probability_stats']['mean_positive_prob'] for r in all_results]
            all_stds = [r['predictions']['probability_stats']['std_positive_prob'] for r in all_results]

            prob_stats = {
                'overall_mean_positive_prob': np.mean(all_means),
                'overall_std_positive_prob': np.mean(all_stds),
                'mean_range': [min(all_means), max(all_means)]
            }

        return {
            'total_predictions': total_predictions,
            'total_positive': total_positive,
            'total_negative': total_negative,
            'overall_positive_rate': total_positive / total_predictions if total_predictions > 0 else 0,
            'sources_processed': len(all_results),
            'probability_stats': prob_stats
        }

    def validate_model_consistency(self) -> Dict[str, Any]:
        """Validate that the loaded model is consistent with training expectations"""
        logger.info("Validating model consistency...")

        validation_results = {
            'is_consistent': True,
            'issues': [],
            'warnings': [],
            'validation_timestamp': datetime.now().isoformat()
        }

        # Check if model exists
        if not self.model:
            validation_results['is_consistent'] = False
            validation_results['issues'].append("No model loaded")
            return validation_results

        # Check if feature pipeline exists and is fitted
        if not self.feature_pipeline or not self.feature_pipeline.fitted:
            validation_results['is_consistent'] = False
            validation_results['issues'].append("Feature pipeline not available or not fitted")

        # Check feature registry consistency
        if not self.feature_registry or not self.feature_registry.final_feature_order:
            validation_results['is_consistent'] = False
            validation_results['issues'].append("Feature registry not available or empty")

        # Check model prediction capabilities
        try:
            # Create dummy data for testing
            dummy_features = pd.DataFrame(
                np.random.randn(2, len(self.feature_registry.final_feature_order)),
                columns=self.feature_registry.final_feature_order
            )

            # Test prediction
            test_pred = self.model.predict(dummy_features)
            test_proba = self.model.predict_proba(dummy_features)

            if len(test_pred) != 2:
                validation_results['warnings'].append("Unexpected prediction output length")

            if test_proba.shape != (2, 2):  # Assuming binary classification
                validation_results['warnings'].append(f"Unexpected probability shape: {test_proba.shape}")

        except Exception as e:
            validation_results['is_consistent'] = False
            validation_results['issues'].append(f"Model prediction test failed: {str(e)}")

        # Check training metadata consistency
        if self.training_metadata:
            expected_features = self.training_metadata.get('feature_tracking', {}).get('total_features', 0)
            actual_features = len(self.feature_registry.final_feature_order)

            if expected_features != actual_features:
                validation_results['warnings'].append(
                    f"Feature count mismatch with training: expected {expected_features}, got {actual_features}"
                )

        # Check feature pipeline components
        if self.feature_pipeline:
            missing_extractors = []
            for extractor_type in ['structured', 'text']:
                if extractor_type not in self.feature_pipeline.extractors:
                    missing_extractors.append(extractor_type)

            if missing_extractors:
                validation_results['warnings'].append(f"Missing critical extractors: {missing_extractors}")

        validation_status = "PASSED" if validation_results['is_consistent'] else "FAILED"
        logger.info(f"Model consistency validation: {validation_status}")

        if validation_results['issues']:
            for issue in validation_results['issues']:
                logger.error(f"  Issue: {issue}")

        if validation_results['warnings']:
            for warning in validation_results['warnings']:
                logger.warning(f"  Warning: {warning}")

        return validation_results

    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get comprehensive information about the loaded pipeline"""
        return {
            'model_info': {
                'model_type': type(self.model).__name__ if self.model else None,
                'model_loaded': self.model is not None,
                'has_predict_method': hasattr(self.model, 'predict') if self.model else False,
                'has_predict_proba_method': hasattr(self.model, 'predict_proba') if self.model else False
            },
            'feature_pipeline_info': {
                'pipeline_loaded': self.feature_pipeline is not None,
                'pipeline_fitted': self.feature_pipeline.fitted if self.feature_pipeline else False,
                'extractors_available': list(self.feature_pipeline.extractors.keys()) if self.feature_pipeline else [],
                'feature_aligner_enabled': hasattr(self.feature_pipeline,
                                                   'feature_aligner') and self.feature_pipeline.feature_aligner is not None if self.feature_pipeline else False
            },
            'feature_registry_info': {
                'registry_loaded': self.feature_registry is not None,
                'total_features': len(self.feature_registry.final_feature_order) if self.feature_registry else 0,
                'feature_types': list(
                    self.feature_registry.feature_names_by_type.keys()) if self.feature_registry else [],
                'features_by_type': {k: len(v) for k, v in
                                     self.feature_registry.feature_names_by_type.items()} if self.feature_registry else {}
            },
            'configuration_info': {
                'llm_features_enabled': getattr(self.config.features, 'use_llm_features', False),
                'text_features_enabled': getattr(self.config.features, 'use_text_features', True),
                'azure_auth_available': self.azure_authenticator is not None
            },
            'training_metadata': self.training_metadata,
            'model_directory': str(self.model_dir)
        }


# Example usage and utility functions
def load_and_predict(model_dir: Union[str, Path],
                     raw_data: Dict[str, pd.DataFrame],
                     config,
                     include_probabilities: bool = True,
                     output_format: str = 'detailed') -> Dict[str, Any]:
    """
    Convenience function to load model and generate predictions in one call

    Args:
        model_dir: Directory containing trained model artifacts
        raw_data: Raw data dictionary (same format as training)
        config: Configuration object
        include_probabilities: Whether to include prediction probabilities
        output_format: Output format ('simple', 'detailed', 'comprehensive')

    Returns:
        Prediction results dictionary
    """
    # Initialize pipeline
    pipeline = TextPredictionPipeline(config, model_dir)

    # Validate pipeline
    validation = pipeline.validate_model_consistency()
    if not validation['is_consistent']:
        return {
            'error': 'Model validation failed',
            'validation_issues': validation['issues'],
            'status': 'failed'
        }

    # Generate predictions
    results = pipeline.predict_from_raw_data(
        raw_data,
        include_probabilities=include_probabilities,
        output_format=output_format
    )

    return results


def create_prediction_report(results: Dict[str, Any],
                             output_path: Union[str, Path]) -> str:
    """
    Create a comprehensive prediction report

    Args:
        results: Prediction results from TextPredictionPipeline
        output_path: Path to save the report

    Returns:
        Path to saved report
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report_content = []
    report_content.append("# Prediction Report")
    report_content.append(f"Generated: {results.get('metadata', {}).get('timestamp', 'Unknown')}")
    report_content.append("")

    # Summary section
    report_content.append("## Summary")
    if 'predictions' in results:
        pred_summary = results['predictions']['prediction_summary']
        report_content.append(f"- Total Claims: {pred_summary['total_predictions']}")
        report_content.append(
            f"- Positive Predictions: {pred_summary['positive_predictions']} ({pred_summary['positive_rate']:.1%})")
        report_content.append(f"- Negative Predictions: {pred_summary['negative_predictions']}")

    # Processing info
    if 'metadata' in results:
        metadata = results['metadata']
        report_content.append(f"- Processing Time: {metadata.get('processing_time_seconds', 0):.1f} seconds")
        report_content.append(f"- Features Used: {metadata.get('features_used', 0)}")

    report_content.append("")

    # Confidence analysis
    if 'predictions' in results and 'confidence_analysis' in results['predictions']:
        conf_analysis = results['predictions']['confidence_analysis']
        report_content.append("## Confidence Analysis")
        report_content.append(f"- High Confidence Predictions: {conf_analysis.get('high_confidence_predictions', 0)}")
        report_content.append(f"- High Confidence Rate: {conf_analysis.get('high_confidence_rate', 0):.1%}")
        report_content.append(f"- Uncertain Predictions: {conf_analysis.get('uncertain_predictions', 0)}")
        report_content.append("")

    # Recommendations
    if 'recommendations' in results:
        report_content.append("## Recommendations")
        for rec in results['recommendations']:
            report_content.append(f"- {rec}")
        report_content.append("")

    # Model info
    if 'model_info' in results:
        model_info = results['model_info']
        report_content.append("## Model Information")
        report_content.append(f"- Model Type: {model_info.get('model_type', 'Unknown')}")
        report_content.append(f"- Feature Tracking: {model_info.get('feature_tracking_enabled', False)}")
        report_content.append(f"- Expected Features: {model_info.get('expected_feature_count', 0)}")
        report_content.append("")

    # Write report
    report_path = output_path.with_suffix('.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_content))

    return str(report_path)
