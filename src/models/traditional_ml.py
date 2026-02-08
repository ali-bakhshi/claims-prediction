import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, FunctionTransformer


def to_numpy_array(X):
    """Convert DataFrame to numpy array if possible, else return as-is."""
    return X.values if hasattr(X, "values") else X


from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb
import lightgbm as lgb
import warnings
from .base_model import BaseModel

logger = logging.getLogger(__name__)


class LightGBMWrapper:
    """Wrapper for LightGBM to handle feature name warnings properly"""

    def __init__(self, **params):
        # Set default parameters to reduce warnings
        default_params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'boosting_type': 'gbdt',
            'verbose': -1,  # Suppress all output
            'force_col_wise': True,
            'feature_pre_filter': False,
            'lambda_l1': 0.1,
            'lambda_l2': 0.1,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'min_child_samples': 20
        }
        default_params.update(params)

        self.params = default_params
        self.model = None
        self.feature_names = None
        self.classes_ = None

    def fit(self, X, y, eval_set=None, **fit_params):
        """Fit LightGBM with proper feature name handling"""

        # Store feature names
        if hasattr(X, 'columns'):
            self.feature_names = list(X.columns)
            X_values = X.values
        else:
            X_values = X
            self.feature_names = [f'feature_{i}' for i in range(X.shape[1])]

        # Store classes
        self.classes_ = np.unique(y)

        # Create LightGBM datasets with proper feature names
        train_data = lgb.Dataset(X_values, label=y, feature_name=self.feature_names)

        valid_sets = [train_data]
        valid_names = ['train']

        if eval_set is not None:
            for eval_X, eval_y in eval_set:
                if hasattr(eval_X, 'values'):
                    eval_X_values = eval_X.values
                else:
                    eval_X_values = eval_X

                eval_data = lgb.Dataset(eval_X_values, label=eval_y,
                                        feature_name=self.feature_names, reference=train_data)
                valid_sets.append(eval_data)
                valid_names.append('eval')

        # Suppress warnings during training
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=UserWarning)

            self.model = lgb.train(
                self.params,
                train_data,
                valid_sets=valid_sets,
                valid_names=valid_names,
                callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)],  # Silent training
                **fit_params
            )

        return self

    def predict(self, X):
        """Predict with proper feature handling"""
        if self.model is None:
            raise ValueError("Model not fitted yet")

        if hasattr(X, 'values'):
            X_values = X.values
        else:
            X_values = X

        # Get predictions
        pred_proba = self.model.predict(X_values, num_iteration=self.model.best_iteration)

        # Convert to binary predictions
        return (pred_proba >= 0.5).astype(int)

    def predict_proba(self, X):
        """Predict probabilities with proper feature handling"""
        if self.model is None:
            raise ValueError("Model not fitted yet")

        if hasattr(X, 'values'):
            X_values = X.values
        else:
            X_values = X

        # Get predictions
        pred_proba = self.model.predict(X_values, num_iteration=self.model.best_iteration)

        # Convert to binary classification probabilities
        prob_positive = pred_proba
        prob_negative = 1 - pred_proba

        return np.column_stack([prob_negative, prob_positive])

    def get_feature_importance(self):
        """Get feature importance as dictionary"""
        if self.model is None:
            return {}

        importance = self.model.feature_importance(importance_type='gain')
        return dict(zip(self.feature_names, importance))


class TraditionalMLModel(BaseModel):
    """Enhanced traditional ML model with proper class handling"""

    def __init__(self, config, algorithm: str = "random_forest", class_weights: Optional[Dict] = None):
        super().__init__(config)
        self.algorithm = algorithm
        self.class_weights = class_weights or 'balanced'
        self.pipeline = None
        self.calibrated_model = None
        self.hyperparameter_grid = {}

        self._initialize_model_with_hp_grid()

    def _initialize_model_with_hp_grid(self):
        """Initialize model with hyperparameter grids"""

        models_config = {
            'random_forest': {
                'pipeline': Pipeline([
                    ('scaler', StandardScaler()),
                    ('model', RandomForestClassifier(
                        random_state=42,
                        n_jobs=-1,
                        class_weight=self.class_weights
                    ))
                ]),
                'param_grid': {
                    'model__n_estimators': [100, 200, 300],
                    'model__max_depth': [10, 15, 20, None],
                    'model__min_samples_split': [5, 10, 20],
                    'model__min_samples_leaf': [2, 5, 10]
                }
            },

            'xgboost': {
                'pipeline': Pipeline([
                    ('scaler', StandardScaler()),
                    ('to_numpy', FunctionTransformer(to_numpy_array)),
                    ('model', xgb.XGBClassifier(
                        random_state=42,
                        n_jobs=-1,
                        eval_metric='logloss',
                        scale_pos_weight=self._get_scale_pos_weight()
                    ))
                ]),
                'param_grid': {
                    'model__n_estimators': [100, 200, 300],
                    'model__max_depth': [4, 6, 8],
                    'model__learning_rate': [0.05, 0.1, 0.2],
                    'model__subsample': [0.8, 0.9, 1.0],
                    'model__colsample_bytree': [0.8, 0.9, 1.0]
                }
            },

            'lightgbm': {
                'pipeline': Pipeline([
                    ('scaler', StandardScaler()),
                    ('to_numpy', FunctionTransformer(to_numpy_array)),
                    ('model', lgb.LGBMClassifier(
                        random_state=42,
                        n_jobs=-1,
                        verbose=-1,
                        class_weight=self.class_weights
                    ))
                ]),
                'param_grid': {
                    'model__n_estimators': [100, 200, 300],
                    'model__max_depth': [6, 8, 10],
                    'model__learning_rate': [0.05, 0.1, 0.2],
                    'model__subsample': [0.8, 0.9],
                    'model__colsample_bytree': [0.8, 0.9]
                }
            },

            'logistic_regression': {
                'pipeline': Pipeline([
                    ('scaler', StandardScaler()),
                    ('model', LogisticRegression(
                        max_iter=2000,
                        random_state=42,
                        n_jobs=-1,
                        class_weight=self.class_weights
                    ))
                ]),
                'param_grid': {
                    'model__C': [0.01, 0.1, 1.0, 10.0, 100.0],
                    'model__penalty': ['l2'],
                    'model__solver': ['liblinear', 'lbfgs']
                }
            }
        }

        if self.algorithm not in models_config:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")

        config = models_config[self.algorithm]
        self.pipeline = config['pipeline']
        self.hyperparameter_grid = config['param_grid']
        self.model = self.pipeline

    def _get_scale_pos_weight(self) -> float:
        """Calculate scale_pos_weight for XGBoost"""
        if isinstance(self.class_weights, dict) and len(self.class_weights) == 2:
            # Assuming binary classification with classes 0 and 1
            return self.class_weights.get(0, 1.0) / self.class_weights.get(1, 1.0)
        return 1.0

    def fit(self, X: pd.DataFrame, y: pd.Series,
            optimize_hyperparameters: bool = True) -> 'TraditionalMLModel':
        """Fit model with optional hyperparameter optimization"""

        logger.info(f"Training {self.algorithm}...")

        # Prepare data
        X_clean = self._prepare_data(X)

        if optimize_hyperparameters and self.hyperparameter_grid:
            self._fit_with_grid_search(X_clean, y)
        else:
            self._fit_basic(X_clean, y)

        # Calibrate probabilities
        self._calibrate_probabilities(X_clean, y)

        # Extract feature importance
        self._extract_feature_importance(X_clean.columns)

        self.is_fitted = True
        logger.info(f"{self.algorithm} training completed")

        return self

    def _fit_with_grid_search(self, X: pd.DataFrame, y: pd.Series):
        """Fit with hyperparameter optimization"""
        logger.info(f"Performing hyperparameter optimization for {self.algorithm}...")

        # Use stratified CV for hyperparameter search
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

        # Define scoring
        scoring = 'roc_auc' if len(np.unique(y)) == 2 else 'f1_weighted'

        grid_search = GridSearchCV(
            self.pipeline,
            param_grid=self.hyperparameter_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=0
        )

        grid_search.fit(X, y)

        self.pipeline = grid_search.best_estimator_
        self.model = self.pipeline

        # Log best parameters
        logger.info(f"Best parameters for {self.algorithm}:")
        for param, value in grid_search.best_params_.items():
            logger.info(f"  {param}: {value}")
        logger.info(f"Best CV score: {grid_search.best_score_:.4f}")

        # Store hyperparameter results
        self.training_metrics['best_params'] = grid_search.best_params_
        self.training_metrics['best_cv_score'] = grid_search.best_score_

    def _fit_basic(self, X: pd.DataFrame, y: pd.Series):
        """Basic fitting without hyperparameter optimization"""
        self.pipeline.fit(X, y)
        self.model = self.pipeline

    def _calibrate_probabilities(self, X: pd.DataFrame, y: pd.Series):
        """Calibrate probability outputs"""
        logger.info(f"Calibrating probabilities for {self.algorithm}...")

        try:
            # Use isotonic calibration for better probability estimates
            self.calibrated_model = CalibratedClassifierCV(
                self.pipeline,
                method='isotonic',
                cv=3
            )
            self.calibrated_model.fit(X, y)

            # Test calibration quality
            y_proba_cal = self.calibrated_model.predict_proba(X)
            y_proba_uncal = self.pipeline.predict_proba(X)

            # Log calibration impact
            logger.info(f"Calibration completed for {self.algorithm}")

        except Exception as e:
            logger.warning(f"Calibration failed for {self.algorithm}: {e}")
            self.calibrated_model = self.pipeline

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict with calibrated probabilities"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        X_clean = self._prepare_data(X)

        # Use calibrated model if available
        if self.calibrated_model:
            return self.calibrated_model.predict_proba(X_clean)
        else:
            return self.pipeline.predict_proba(X_clean)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")

        X_clean = self._prepare_data(X)
        return self.pipeline.predict(X_clean)

    def _prepare_data(self, X) -> pd.DataFrame:
        """Enhanced data preparation with comprehensive logging and error handling"""

        logger.info(f"_prepare_data called with type: {type(X)}")

        if isinstance(X, pd.DataFrame):
            logger.info(f"DataFrame shape: {X.shape}, columns: {len(X.columns)}")

            X_clean = X.copy()

            # Handle missing values
            X_clean = X_clean.fillna(0.0)

            # Handle infinite values
            X_clean = X_clean.replace([np.inf, -np.inf], 0.0)

            # Ensure all columns are numeric with detailed logging
            for col in X_clean.columns:
                original_dtype = X_clean[col].dtype

                if X_clean[col].dtype == 'object':
                    try:
                        X_clean[col] = pd.to_numeric(X_clean[col], errors='coerce').fillna(0.0)
                        logger.debug(f"Converted {col} from {original_dtype} to numeric")
                    except Exception as e:
                        logger.warning(f"Failed to convert column {col} to numeric: {e}")
                        X_clean[col] = 0.0

            # Final dtype conversion
            try:
                X_clean = X_clean.astype(np.float32)
            except Exception as e:
                logger.warning(f"Could not convert to float32: {e}")

            return X_clean

        elif isinstance(X, np.ndarray):
            logger.info(f"Numpy array shape: {X.shape}, dtype: {X.dtype}")

            # Handle nan/inf values
            X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

            # Ensure proper dtype
            if X_clean.dtype != np.float32:
                try:
                    X_clean = X_clean.astype(np.float32)
                except Exception as e:
                    logger.warning(f"Could not convert array to float32: {e}")

            return X_clean

        else:
            logger.warning(f"Unknown input type: {type(X)}, attempting conversion")
            try:
                # Try to convert to DataFrame
                if hasattr(X, 'values'):
                    return self._prepare_data(pd.DataFrame(X.values))
                else:
                    return self._prepare_data(pd.DataFrame(X))
            except Exception as e:
                logger.error(f"Could not convert input to usable format: {e}")
                raise ValueError(f"Unsupported input type: {type(X)}")

    def _train_with_arrays(self, X_array: np.ndarray, y_array: np.ndarray):
        """Special method for training with numpy arrays when DataFrame fails"""

        logger.info(f"Training with arrays - X: {X_array.shape}, y: {y_array.shape}")

        # Modify pipeline to handle arrays directly
        try:
            # For models that need DataFrames, wrap the array
            if self.algorithm in ['random_forest', 'lightgbm']:
                # Create temporary DataFrame for these models
                temp_df = pd.DataFrame(X_array, columns=[f'feature_{i}' for i in range(X_array.shape[1])])
                temp_series = pd.Series(y_array)
                self.pipeline.fit(temp_df, temp_series)
            else:
                # Direct array fitting for XGBoost and others
                self.pipeline.fit(X_array, y_array)

            self.model = self.pipeline
            self.is_fitted = True

            logger.info(f"Array-based training successful for {self.algorithm}")

        except Exception as e:
            logger.error(f"Array-based training failed for {self.algorithm}: {e}")
            raise

    def _extract_feature_importance(self, feature_names: List[str]):
        """Enhanced feature importance extraction"""
        try:
            model = self.pipeline.named_steps['model']

            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
            elif hasattr(model, 'coef_'):
                # For linear models, use absolute coefficients
                importances = np.abs(model.coef_[0]) if model.coef_.ndim > 1 else np.abs(model.coef_)
            else:
                logger.warning(f"No feature importance available for {self.algorithm}")
                return

            # Ensure importances sum to 1 for consistency
            importances = importances / importances.sum()

            self.feature_importance_ = dict(zip(feature_names, importances))

            # Log top features
            top_features = sorted(
                self.feature_importance_.items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]

            logger.info(f"Top 10 features for {self.algorithm}:")
            for feature, importance in top_features:
                logger.info(f"  {feature}: {importance:.4f}")

        except Exception as e:
            logger.warning(f"Feature importance extraction failed for {self.algorithm}: {e}")


class ModelFactory:
    """Factory for creating traditional ML models"""

    @staticmethod
    def create_model(config, algorithm: str) -> TraditionalMLModel:
        """Create a traditional ML model"""
        return TraditionalMLModel(config, algorithm)

    @staticmethod
    def create_all_models(config) -> Dict[str, TraditionalMLModel]:
        """Create all configured models"""
        models = {}

        for algorithm in config.model.algorithms:
            try:
                models[algorithm] = ModelFactory.create_model(config, algorithm)
                logger.info(f"Created {algorithm} model")
            except Exception as e:
                logger.error(f"Failed to create {algorithm} model: {e}")

        return models
