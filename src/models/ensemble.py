import logging
from typing import Dict, Optional, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .base_model import BaseModel
from .traditional_ml import ModelFactory

logger = logging.getLogger(__name__)


class EnsembleModel(BaseModel):
    """Enhanced ensemble with dynamic model selection and proper calibration"""

    def __init__(self, config):
        super().__init__(config)
        self.base_models = {}
        self.selected_models = {}
        self.ensemble = None
        self.model_performance = {}
        self.calibrated_ensemble = None
        self.ensemble_feature_importance = {}  # Store ensemble feature importance
        self.feature_names_ = None  # Store feature names for consistency

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series,
            X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None) -> 'EnsembleModel':
        """Enhanced fitting with consistent data handling"""

        logger.info("Training enhanced ensemble model...")

        # CRITICAL: Clean duplicate columns and store feature names consistently
        X_train_clean = self._clean_duplicate_columns(X_train)
        self.feature_names_ = list(X_train_clean.columns)

        logger.info(f"Training with {len(self.feature_names_)} features (after cleaning duplicates)")

        # Align validation columns to training columns if needed
        X_val_aligned = None
        if X_val is not None:
            X_val_cleaned = self._clean_duplicate_columns(X_val)
            X_val_aligned = X_val_cleaned.reindex(columns=X_train_clean.columns, fill_value=0)
            logger.info("Cleaned and aligned validation columns to match training columns.")
        else:
            X_val_aligned = None

        # Validate input data
        self._validate_input_data(X_train_clean, y_train, X_val_aligned, y_val)

        # Step 1: Train and evaluate all base models
        self.base_models = self._train_base_models(X_train_clean, y_train)

        # Step 2: Select best performing models
        if X_val_aligned is not None and y_val is not None:
            X_val_clean = self._clean_duplicate_columns(X_val_aligned)
            self.selected_models = self._select_models_validation(X_val_clean, y_val)
        else:
            self.selected_models = self._select_models_cv(X_train_clean, y_train)

        # Step 3: Create ensemble from selected models
        self.ensemble = self._create_ensemble(X_train_clean, y_train)

        # Step 4: Calibrate ensemble probabilities
        self.calibrated_ensemble = self._calibrate_ensemble(X_train_clean, y_train)

        # Step 5: Calculate ensemble feature importance
        self._calculate_ensemble_feature_importance()

        self.model = self.calibrated_ensemble
        self.is_fitted = True

        logger.info(f"Enhanced ensemble trained with {len(self.selected_models)} models")
        logger.info(f"Final feature count: {len(self.feature_names_)}")
        return self

    def _clean_duplicate_columns(self, X: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate columns consistently"""

        original_cols = len(X.columns)
        X_clean = X.loc[:, ~X.columns.duplicated(keep='first')]
        cleaned_cols = len(X_clean.columns)

        if original_cols != cleaned_cols:
            logger.info(f"Removed {original_cols - cleaned_cols} duplicate columns")

        return X_clean

    def _validate_input_data(self, X_train: pd.DataFrame, y_train: pd.Series,
                             X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None):
        """Validate and log input data characteristics"""

        if len(X_train) == 0:
            raise ValueError("No training data available")

        if len(X_train) != len(y_train):
            raise ValueError(f"Feature/target length mismatch: {len(X_train)} vs {len(y_train)}")

        if len(np.unique(y_train)) < 2:
            raise ValueError(f"Insufficient classes in target: {np.unique(y_train)}")

        # Log data characteristics
        logger.info(f"Training data - Samples: {len(X_train)}, Features: {len(X_train.columns)}")
        logger.info(f"Target distribution: {pd.Series(y_train).value_counts().to_dict()}")

        if X_val is not None:
            logger.info(f"Validation data - Samples: {len(X_val)}, Features: {len(X_val.columns)}")
            if not X_train.columns.equals(X_val.columns):
                raise ValueError("Training and validation feature columns don't match")

    def _prepare_data_consistent(self, X: pd.DataFrame, y: Optional[pd.Series] = None,
                                 as_array: bool = False) -> Tuple[Any, Optional[Any]]:
        """
        Prepare data with consistent formatting - handles both DataFrame and array outputs
        """
        try:
            # Clean DataFrame first
            X_clean = X.copy()
            X_clean = X_clean.fillna(0.0)
            X_clean = X_clean.replace([np.inf, -np.inf], 0.0)

            # FIXED: Handle duplicate columns and ensure all columns are numeric
            # First, remove any duplicate columns
            X_clean = X_clean.loc[:, ~X_clean.columns.duplicated()]

            for col in X_clean.columns:
                try:
                    column_data = X_clean[col]

                    # Handle case where column selection returns DataFrame (duplicate columns)
                    if isinstance(column_data, pd.DataFrame):
                        logger.warning(f"Column {col} returned DataFrame, taking first column")
                        column_data = column_data.iloc[:, 0]

                    # Now check if it's object dtype and needs conversion
                    if hasattr(column_data, 'dtype') and column_data.dtype == 'object':
                        try:
                            X_clean[col] = pd.to_numeric(column_data, errors='coerce').fillna(0.0)
                        except Exception as convert_e:
                            logger.warning(f"Failed to convert column {col} to numeric: {convert_e}")
                            X_clean[col] = 0.0
                    elif not hasattr(column_data, 'dtype'):
                        logger.warning(f"Column {col} has no dtype attribute, setting to 0")
                        X_clean[col] = 0.0

                except Exception as col_e:
                    logger.warning(f"Error processing column {col}: {col_e}")
                    X_clean[col] = 0.0

            # Convert to requested format
            if as_array:
                try:
                    X_prepared = X_clean.astype(np.float32).values
                except Exception as convert_e:
                    logger.warning(f"Could not convert to float32 array: {convert_e}")
                    X_prepared = X_clean.values.astype(np.float32)
            else:
                try:
                    X_prepared = X_clean.astype(np.float32)
                except Exception as convert_e:
                    logger.warning(f"Could not convert DataFrame to float32: {convert_e}")
                    # Try column by column
                    for col in X_clean.columns:
                        try:
                            X_clean[col] = X_clean[col].astype(np.float32)
                        except:
                            X_clean[col] = 0.0
                    X_prepared = X_clean

            # Handle target if provided
            if y is not None:
                try:
                    if as_array:
                        y_prepared = np.asarray(y, dtype=np.int32)
                    else:
                        y_prepared = pd.Series(y, dtype=np.int32)
                    return X_prepared, y_prepared
                except Exception as y_e:
                    logger.warning(f"Target preparation failed: {y_e}")
                    # Fallback - keep original target format but ensure it's clean
                    y_clean = pd.Series(y).fillna(0).astype(int)
                    return X_prepared, y_clean if not as_array else y_clean.values

            return X_prepared, None

        except Exception as e:
            logger.error(f"Data preparation failed: {e}")
            logger.error(f"Input data info - Type: {type(X)}, Shape: {getattr(X, 'shape', 'unknown')}")
            if hasattr(X, 'dtypes'):
                logger.error(f"Column dtypes: {dict(X.dtypes)}")
            raise ValueError(f"Failed to prepare data: {e}")

    def _prepare_data_for_model(self, X: pd.DataFrame, y: pd.Series = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Prepare data for model training by converting to appropriate format
        """
        # Convert DataFrame to numpy array and handle missing values
        X_array = X.fillna(0.0).replace([np.inf, -np.inf], 0.0).astype(np.float32).values

        if y is not None:
            # Ensure target is numpy array with proper dtype
            y_array = np.asarray(y, dtype=np.int32)
            return X_array, y_array

        return X_array, None

    def _train_base_models(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
        """Train base models with consistent error handling"""

        models = {}
        algorithms = self.config.model.models_to_train.copy()

        # Prepare data in both formats
        X_train_df, y_train_series = self._prepare_data_consistent(X_train, y_train, as_array=False)
        X_train_array, y_train_array = self._prepare_data_consistent(X_train, y_train, as_array=True)

        logger.info(f"Prepared data formats - DataFrame: {X_train_df.shape}, Array: {X_train_array.shape}")

        for algorithm in algorithms:
            try:
                logger.info(f"Training base model: {algorithm}")

                # Create model
                model = ModelFactory.create_model(self.config, algorithm)

                # Try DataFrame first (preferred for most models)
                try:
                    model.fit(X_train_df, y_train_series, optimize_hyperparameters=True)

                    # Test prediction to ensure model works
                    test_pred = model.predict(X_train_df.iloc[:1])
                    test_proba = model.predict_proba(X_train_df.iloc[:1])

                    models[algorithm] = model
                    logger.info(f"[SUCCESS] {algorithm} trained with DataFrame")

                except Exception as e:
                    logger.warning(f"DataFrame training failed for {algorithm}: {e}")
                    logger.info(f"Retrying {algorithm} with numpy arrays...")

                    # Fallback to numpy arrays
                    model_array = ModelFactory.create_model(self.config, algorithm)

                    # For array-based training, we need to modify the model pipeline
                    model_array._train_with_arrays(X_train_array, y_train_array)

                    models[algorithm] = model_array
                    logger.info(f"[SUCCESS] {algorithm} trained with numpy arrays")

            except Exception as e:
                logger.error(f"[FAILED] {algorithm} training failed: {e}")
                continue

        if not models:
            raise RuntimeError("No base models were successfully trained")

        logger.info(f"Successfully trained {len(models)} base models: {list(models.keys())}")
        return models

    def _select_models_validation(self, X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, Any]:
        """Select models based on validation performance with error handling"""

        model_scores = {}

        # Prepare validation data in both formats
        X_val_df, y_val_series = self._prepare_data_consistent(X_val, y_val, as_array=False)
        X_val_array, y_val_array = self._prepare_data_consistent(X_val, y_val, as_array=True)

        for name, model in self.base_models.items():
            try:
                # Try DataFrame prediction first
                y_pred_proba = self._predict_with_fallback(model, X_val_df, X_val_array, 'predict_proba')

                if y_pred_proba is not None and len(np.unique(y_val)) == 2 and y_pred_proba.shape[1] == 2:
                    score = roc_auc_score(y_val, y_pred_proba[:, 1])
                    metric_name = 'roc_auc'
                else:
                    y_pred = self._predict_with_fallback(model, X_val_df, X_val_array, 'predict')
                    if y_pred is not None:
                        score = (y_pred == y_val).mean()
                        metric_name = 'accuracy'
                    else:
                        continue

                model_scores[name] = score
                self.model_performance[name] = {
                    'validation_score': score,
                    'metric': metric_name
                }

                logger.info(f"{name} validation {metric_name}: {score:.4f}")

            except Exception as e:
                logger.error(f"Failed to evaluate {name}: {e}")
                continue

        # Select top performing models
        if not model_scores:
            raise RuntimeError("No models could be evaluated")

        sorted_models = sorted(model_scores.items(), key=lambda x: x[1], reverse=True)

        # Select top models (at least 1, max 4)
        selected = []
        if sorted_models:
            best_score = sorted_models[0][1]
            threshold = best_score - 0.05

            for name, score in sorted_models:
                if score >= threshold and len(selected) < 4:
                    selected.append(name)

            # Ensure at least one model
            if not selected:
                selected = [sorted_models[0][0]]

        selected_models = {name: self.base_models[name] for name in selected}
        logger.info(f"Selected models for ensemble: {list(selected_models.keys())}")
        return selected_models

    def _predict_with_fallback(self, model, X_df: pd.DataFrame, X_array: np.ndarray,
                               method: str) -> Optional[np.ndarray]:
        """Try prediction with DataFrame first, fallback to array"""

        try:
            # Try DataFrame first
            predict_func = getattr(model, method)
            return predict_func(X_df)

        except Exception as e:
            logger.debug(f"DataFrame prediction failed, trying array: {e}")

            try:
                # Fallback to array
                predict_func = getattr(model, method)
                return predict_func(X_array)

            except Exception as e2:
                logger.warning(f"Both prediction methods failed for {method}: {e2}")
                return None

    def _select_models_cv(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
        """Select models using cross-validation"""

        model_scores = {}
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

        # Prepare training data for CV
        try:
            X_train_array, y_train_array = self._prepare_data_for_model(X_train, y_train)
        except Exception as e:
            logger.error(f"Failed to prepare training data for CV: {e}")
            X_train_array, y_train_array = X_train, y_train

        for name, model in self.base_models.items():
            try:
                # Try with DataFrame first, fallback to array
                try:
                    X_clean = X_train.fillna(0).replace([np.inf, -np.inf], 0)
                    scores = cross_val_score(
                        model.pipeline, X_clean, y_train,
                        cv=cv, scoring='roc_auc', n_jobs=-1
                    )
                except Exception as e:
                    logger.warning(f"DataFrame CV failed for {name}, trying numpy array: {e}")
                    scores = cross_val_score(
                        model.pipeline, X_train_array, y_train_array,
                        cv=cv, scoring='roc_auc', n_jobs=-1
                    )

                mean_score = scores.mean()
                model_scores[name] = mean_score

                self.model_performance[name] = {
                    'cv_score_mean': mean_score,
                    'cv_score_std': scores.std(),
                    'cv_scores': scores.tolist()
                }

                logger.info(f"{name} CV roc_auc: {mean_score:.4f} ± {scores.std():.4f}")

            except Exception as e:
                logger.error(f"CV evaluation failed for {name}: {e}")
                import traceback
                logger.error(f"Traceback: {traceback.format_exc()}")
                continue

        # Select top performers
        sorted_models = sorted(model_scores.items(), key=lambda x: x[1], reverse=True)
        selected = [name for name, _ in sorted_models[:min(4, len(sorted_models))]]

        if not selected and sorted_models:
            selected = [sorted_models[0][0]]

        selected_models = {name: self.base_models[name] for name in selected}
        return selected_models

    def _create_ensemble(self, X_train: pd.DataFrame, y_train: pd.Series) -> VotingClassifier:
        """Create ensemble with consistent data handling"""

        if len(self.selected_models) < 2:
            # Return single best model
            return list(self.selected_models.values())[0].pipeline

        # Calculate weights and create estimators
        weights = []
        estimators = []

        for name, model in self.selected_models.items():
            estimators.append((name, model.pipeline))

            # Weight based on performance
            if name in self.model_performance:
                score = self.model_performance[name].get('validation_score', 0.5)
                weights.append(max(0.1, score))
            else:
                weights.append(0.5)

        # Normalize weights
        weights = np.array(weights) / np.sum(weights)

        ensemble = VotingClassifier(
            estimators=estimators,
            voting='soft',
            weights=weights
        )

        # Fit ensemble with proper data handling
        X_clean, y_clean = self._prepare_data_consistent(X_train, y_train, as_array=False)

        try:
            ensemble.fit(X_clean, y_clean)
        except Exception as e:
            logger.warning(f"Ensemble DataFrame fit failed: {e}, trying arrays")
            X_array, y_array = self._prepare_data_consistent(X_train, y_train, as_array=True)
            ensemble.fit(X_array, y_array)

        logger.info(f"Ensemble weights: {dict(zip([name for name, _ in estimators], weights))}")
        return ensemble

    def _calibrate_ensemble(self, X_train: pd.DataFrame, y_train: pd.Series) -> CalibratedClassifierCV:
        """Calibrate ensemble probabilities"""

        logger.info("Calibrating ensemble probabilities...")

        try:
            calibrated = CalibratedClassifierCV(
                self.ensemble,
                method='isotonic',
                cv=3
            )

            try:
                X_clean = X_train.fillna(0).replace([np.inf, -np.inf], 0)
                calibrated.fit(X_clean, y_train)
            except Exception as e:
                logger.warning(f"Calibration with DataFrame failed: {e}, trying numpy array")
                X_train_array, y_train_array = self._prepare_data_for_model(X_train, y_train)
                calibrated.fit(X_train_array, y_train_array)

            return calibrated

        except Exception as e:
            logger.warning(f"Calibration failed: {e}. Using uncalibrated ensemble.")
            return self.ensemble

    def _calculate_ensemble_feature_importance(self):
        """Calculate ensemble feature importance with error handling"""

        logger.info("Calculating ensemble feature importance...")

        try:
            all_importances = {}
            total_weight = 0

            for name, model in self.selected_models.items():
                try:
                    # Get model weight
                    model_weight = 1.0
                    if name in self.model_performance:
                        score = self.model_performance[name].get('validation_score', 0.5)
                        model_weight = max(0.1, score)

                    # Get feature importance
                    importance_dict = model.get_feature_importance()

                    if importance_dict and isinstance(importance_dict, dict):
                        total_weight += model_weight

                        for feature, importance in importance_dict.items():
                            if feature not in all_importances:
                                all_importances[feature] = 0.0
                            all_importances[feature] += importance * model_weight

                        logger.debug(f"Added feature importance from {name} (weight: {model_weight:.3f})")
                    else:
                        logger.warning(f"No feature importance available from {name}")

                except Exception as e:
                    logger.warning(f"Failed to get feature importance from {name}: {e}")
                    continue

            # Normalize by total weight
            if total_weight > 0 and all_importances:
                for feature in all_importances:
                    all_importances[feature] /= total_weight

                self.ensemble_feature_importance = all_importances
                self.feature_importance_ = all_importances

                # Log top features
                top_features = sorted(all_importances.items(), key=lambda x: x[1], reverse=True)[:10]
                logger.info("Top 10 ensemble features:")
                for i, (feature, importance) in enumerate(top_features, 1):
                    logger.info(f"  {i:2d}. {feature}: {importance:.4f}")

            else:
                logger.warning("Could not calculate ensemble feature importance")
                self.ensemble_feature_importance = {}
                self.feature_importance_ = {}

        except Exception as e:
            logger.error(f"Feature importance calculation failed: {e}")
            self.ensemble_feature_importance = {}
            self.feature_importance_ = {}

    def get_feature_importance(self) -> Dict[str, float]:
        """Return ensemble feature importance"""
        return self.ensemble_feature_importance

    def _ensure_feature_count_match(self, X: pd.DataFrame) -> pd.DataFrame:
        """Ensure feature count matches expected training features"""

        if self.feature_names_ is None:
            return X

        expected_count = len(self.feature_names_)
        actual_count = len(X.columns)

        if actual_count == expected_count:
            return X
        elif actual_count < expected_count:
            # Add missing features as zeros
            missing_features = [f for f in self.feature_names_ if f not in X.columns]
            logger.warning(f"Adding {len(missing_features)} missing features as zeros")

            for feature in missing_features:
                X[feature] = 0.0

            return X[self.feature_names_]  # Ensure correct order

        else:
            # Too many features - select only the expected ones
            available_features = [f for f in self.feature_names_ if f in X.columns]
            logger.warning(f"Selecting {len(available_features)} features from {actual_count} available")

            X_selected = X[available_features].copy()

            # Add any still missing features
            missing_features = [f for f in self.feature_names_ if f not in X_selected.columns]
            for feature in missing_features:
                X_selected[feature] = 0.0

            return X_selected[self.feature_names_]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions with consistent data handling"""

        if not self.is_fitted:
            raise ValueError("Ensemble must be fitted first")

        # Ensure feature consistency
        X_prepared = self._prepare_features_for_prediction(X)
        X_clean, _ = self._prepare_data_consistent(X_prepared, as_array=False)

        try:
            return self.model.predict(X_clean)
        except Exception as e:
            logger.debug(f"DataFrame prediction failed: {e}, trying array")
            X_array, _ = self._prepare_data_consistent(X_prepared, as_array=True)
            return self.model.predict(X_array)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probabilities with consistent data handling"""

        if not self.is_fitted:
            raise ValueError("Ensemble must be fitted first")

        # Ensure feature consistency
        X_prepared = self._prepare_features_for_prediction(X)
        X_clean, _ = self._prepare_data_consistent(X_prepared, as_array=False)

        try:
            return self.model.predict_proba(X_clean)
        except Exception as e:
            logger.debug(f"DataFrame predict_proba failed: {e}, trying array")
            X_array, _ = self._prepare_data_consistent(X_prepared, as_array=True)
            return self.model.predict_proba(X_array)

    def _prepare_features_for_prediction(self, X: pd.DataFrame) -> pd.DataFrame:
        """Ensure features match training format"""

        if self.feature_names_ is None:
            logger.warning("No stored feature names, using input as-is")
            return X

        # Always deduplicate columns before reindexing
        X_clean = self._clean_duplicate_columns(X)
        try:
            X_aligned = X_clean.reindex(columns=self.feature_names_, fill_value=0.0)
            logger.debug(f"Aligned features from {len(X_clean.columns)} to {len(X_aligned.columns)}")
            return X_aligned
        except Exception as e:
            logger.warning(f"Feature alignment failed: {e}, using original")
            return X_clean

    def get_model_contributions(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Get individual model predictions for analysis"""
        contributions = {}

        try:
            X_clean = X.fillna(0).replace([np.inf, -np.inf], 0)
            # Ensure columns match training
            if hasattr(self, 'feature_names_'):
                X_clean = X_clean.reindex(columns=self.feature_names_, fill_value=0)

            for name, model in self.selected_models.items():
                try:
                    contributions[name] = model.predict_proba(X_clean)
                except Exception as e:
                    logger.warning(f"Failed to get contribution from {name} with DataFrame: {e}")
                    try:
                        X_array, _ = self._prepare_data_for_model(X)
                        contributions[name] = model.predict_proba(X_array)
                    except Exception as e2:
                        logger.warning(f"Failed to get contribution from {name} with numpy array: {e2}")

        except Exception as e:
            logger.error(f"Failed to get model contributions: {e}")

        return contributions

    def save_lightweight(self, filepath: str):
        """Save only the essential parts needed for prediction"""

        try:
            # Create a lightweight version without unpickleable objects
            lightweight_data = {
                'ensemble_type': type(self.ensemble).__name__,
                'model_performance': self.model_performance,
                'ensemble_feature_importance': self.ensemble_feature_importance,
                'selected_models': list(self.selected_models.keys()),
                'is_fitted': self.is_fitted
            }

            # Try to save the calibrated ensemble
            if hasattr(self.calibrated_ensemble, 'estimators_'):
                # Save individual estimators separately
                lightweight_data['calibrated_estimators'] = []
                for estimator in self.calibrated_ensemble.estimators_:
                    try:
                        # Convert to a pickleable format
                        estimator_data = {
                            'type': type(estimator).__name__,
                            'fitted': hasattr(estimator, 'coef_') or hasattr(estimator, 'feature_importances_')
                        }
                        lightweight_data['calibrated_estimators'].append(estimator_data)
                    except:
                        continue

            # Save lightweight data
            import pickle
            with open(filepath, 'wb') as f:
                pickle.dump(lightweight_data, f)

            logger.info(f"Lightweight model saved to {filepath}")

        except Exception as e:
            logger.error(f"Failed to save lightweight model: {e}")
            raise
