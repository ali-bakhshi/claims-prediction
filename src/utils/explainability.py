import logging
from pathlib import Path
from typing import Dict, Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# SHAP imports with proper error handling
try:
    import shap
    import matplotlib

    matplotlib.use('Agg')  # Use non-interactive backend for server environments
    SHAP_AVAILABLE = True

    # Configure SHAP for better performance
    shap.initjs()  # Initialize JavaScript for notebooks

except ImportError:
    SHAP_AVAILABLE = False
    logging.warning("SHAP not available. Install with: pip install shap")

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """Comprehensive SHAP-based model explanations"""

    def __init__(self, output_dir: str = "explanations"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Configure matplotlib for server environments
        plt.style.use('default')
        plt.ioff()  # Turn off interactive mode

    def explain_model(self, model, X_train: pd.DataFrame, X_test: pd.DataFrame,
                      y_test: Optional[pd.Series] = None,
                      model_name: str = "model") -> Dict[str, Any]:
        """Generate comprehensive SHAP explanations"""

        if not SHAP_AVAILABLE:
            logger.warning("SHAP not available - skipping SHAP analysis")
            return {'error': 'SHAP not installed'}

        try:
            logger.info(f"Generating SHAP explanations for {model_name}...")

            # Sample data for efficiency (SHAP can be memory intensive)
            max_background = 100  # Limit background samples
            max_test = 500  # Limit test samples for explanation

            # Deduplicate columns in background and test data
            X_train = X_train.loc[:, ~X_train.columns.duplicated(keep='first')]
            X_test = X_test.loc[:, ~X_test.columns.duplicated(keep='first')]

            # Prepare background data (for TreeExplainer)
            if len(X_train) > max_background:
                background_idx = np.random.choice(len(X_train), max_background, replace=False)
                X_background = X_train.iloc[background_idx]
            else:
                X_background = X_train

            # Prepare test data for explanation
            if len(X_test) > max_test:
                test_idx = np.random.choice(len(X_test), max_test, replace=False)
                X_explain = X_test.iloc[test_idx]
                y_explain = y_test.iloc[test_idx] if y_test is not None else None
            else:
                X_explain = X_test
                y_explain = y_test

            # Ensure feature names are unique and match columns
            X_explain = X_explain.loc[:, ~X_explain.columns.duplicated(keep='first')]
            feature_names = list(X_explain.columns)

            # Create appropriate explainer based on model type
            explainer = self._create_explainer(model, X_background, model_name)

            if explainer is None:
                return {'error': f'Could not create explainer for {model_name}'}

            # Generate SHAP values
            logger.info("Computing SHAP values...")
            shap_values = explainer(X_explain)

            # Generate visualizations
            plots_created = self._create_shap_visualizations(
                shap_values, X_explain, y_explain, model_name
            )

            # Calculate feature importance from SHAP
            feature_importance = self._calculate_shap_importance(shap_values, feature_names)

            # Generate explanation summary
            explanation_summary = self._generate_explanation_summary(
                shap_values, X_explain, feature_importance, model_name
            )

            return {
                'explainer_type': type(explainer).__name__,
                'background_samples': len(X_background),
                'explained_samples': len(X_explain),
                'feature_importance': feature_importance,
                'plots_created': plots_created,
                'explanation_summary': explanation_summary,
                'shap_values_shape': shap_values.values.shape
            }

        except Exception as e:
            logger.error(f"SHAP explanation failed for {model_name}: {e}")
            return {'error': str(e)}

    def _create_explainer(self, model, X_background, model_name):
        """Create appropriate SHAP explainer for the model type"""

        try:
            # For tree-based models, use TreeExplainer
            if any(tree_type in str(type(model)).lower()
                   for tree_type in ['lightgbm', 'xgb', 'randomforest', 'tree']):

                # Handle different model types
                if hasattr(model, 'model'):  # Our LightGBM wrapper
                    explainer = shap.TreeExplainer(model.model)
                elif 'lightgbm' in str(type(model)).lower():
                    explainer = shap.TreeExplainer(model)
                elif 'xgb' in str(type(model)).lower():
                    explainer = shap.TreeExplainer(model)
                elif 'forest' in str(type(model)).lower():
                    explainer = shap.TreeExplainer(model)
                else:
                    # Fallback to general explainer
                    explainer = shap.Explainer(model, X_background)

            # For ensemble models, use the best performing base model
            elif hasattr(model, 'selected_models') and model.selected_models:
                best_model_name = max(
                    model.model_performance.keys(),
                    key=lambda x: model.model_performance[x].get('roc_auc', 0)
                )
                best_model = model.selected_models[best_model_name]
                logger.info(f"Using {best_model_name} from ensemble for SHAP")

                explainer = shap.TreeExplainer(best_model)

            else:
                # General explainer for other model types
                explainer = shap.Explainer(model, X_background)

            logger.info(f"Created {type(explainer).__name__} for {model_name}")
            return explainer

        except Exception as e:
            logger.error(f"Failed to create SHAP explainer: {e}")
            return None

    def _create_shap_visualizations(self, shap_values, X_explain, y_explain, model_name):
        """Create comprehensive SHAP visualizations"""

        plots_created = []

        try:
            # 1. Summary Plot (Feature Importance)
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_explain, plot_type="bar", show=False, max_display=20)
            plt.title(f'SHAP Feature Importance - {model_name}')
            plt.tight_layout()

            importance_path = self.output_dir / f'shap_importance_{model_name}.png'
            plt.savefig(importance_path, bbox_inches='tight', dpi=300)
            plt.close()
            plots_created.append(str(importance_path))
            logger.info(f"SHAP importance plot saved: {importance_path}")

        except Exception as e:
            logger.warning(f"SHAP importance plot failed: {e}")

        try:
            # 2. Summary Plot (Feature Effects)
            plt.figure(figsize=(12, 10))
            shap.summary_plot(shap_values, X_explain, show=False, max_display=20)
            plt.title(f'SHAP Feature Effects - {model_name}')
            plt.tight_layout()

            effects_path = self.output_dir / f'shap_effects_{model_name}.png'
            plt.savefig(effects_path, bbox_inches='tight', dpi=300)
            plt.close()
            plots_created.append(str(effects_path))
            logger.info(f"SHAP effects plot saved: {effects_path}")

        except Exception as e:
            logger.warning(f"SHAP effects plot failed: {e}")

        try:
            # 3. Waterfall plot for first few predictions
            n_waterfall = min(3, len(X_explain))

            for i in range(n_waterfall):
                plt.figure(figsize=(10, 6))
                shap.waterfall_plot(shap_values[i], show=False)
                plt.title(f'SHAP Explanation - {model_name} - Sample {i + 1}')
                plt.tight_layout()

                waterfall_path = self.output_dir / f'shap_waterfall_{model_name}_sample_{i + 1}.png'
                plt.savefig(waterfall_path, bbox_inches='tight', dpi=300)
                plt.close()
                plots_created.append(str(waterfall_path))

            logger.info(f"Generated {n_waterfall} waterfall plots")

        except Exception as e:
            logger.warning(f"SHAP waterfall plots failed: {e}")

        try:
            # 4. Dependence plots for top features
            feature_importance = np.abs(shap_values.values).mean(0)
            top_feature_indices = np.argsort(feature_importance)[-5:]  # Top 5 features

            for i, feat_idx in enumerate(top_feature_indices):
                feature_name = X_explain.columns[feat_idx]

                plt.figure(figsize=(10, 6))
                shap.dependence_plot(feat_idx, shap_values.values, X_explain, show=False)
                plt.title(f'SHAP Dependence - {feature_name} - {model_name}')
                plt.tight_layout()

                dep_path = self.output_dir / f'shap_dependence_{model_name}_{feature_name.replace("/", "_")}.png'
                plt.savefig(dep_path, bbox_inches='tight', dpi=300)
                plt.close()
                plots_created.append(str(dep_path))

            logger.info(f"Generated {len(top_feature_indices)} dependence plots")

        except Exception as e:
            logger.warning(f"SHAP dependence plots failed: {e}")

        return plots_created

    def _calculate_shap_importance(self, shap_values, feature_names):
        """Calculate feature importance from SHAP values"""

        try:
            # Calculate mean absolute SHAP values
            importance_values = np.abs(shap_values.values).mean(0)

            # Create importance dictionary
            importance_dict = dict(zip(feature_names, importance_values))

            # Sort by importance
            sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)

            return {
                'feature_importance_dict': importance_dict,
                'top_20_features': sorted_importance[:20],
                'total_importance': importance_values.sum()
            }

        except Exception as e:
            logger.error(f"SHAP importance calculation failed: {e}")
            return {}

    def _generate_explanation_summary(self, shap_values, X_explain, feature_importance, model_name):
        """Generate textual summary of explanations"""

        try:
            summary = {
                'model_name': model_name,
                'total_features': X_explain.shape[1],
                'samples_explained': X_explain.shape[0],
            }

            if feature_importance and 'top_20_features' in feature_importance:
                top_features = feature_importance['top_20_features']

                summary['top_5_features'] = [
                    {'feature': name, 'importance': float(imp)}
                    for name, imp in top_features[:5]
                ]

                # Identify feature types
                feature_types = {}
                for name, imp in top_features:
                    ftype = self._identify_feature_type(name)
                    if ftype not in feature_types:
                        feature_types[ftype] = []
                    feature_types[ftype].append({'feature': name, 'importance': float(imp)})

                summary['importance_by_type'] = feature_types

            # Calculate explanation statistics
            if hasattr(shap_values, 'values'):
                values = shap_values.values
                summary['explanation_stats'] = {
                    'mean_abs_shap': float(np.abs(values).mean()),
                    'max_abs_shap': float(np.abs(values).max()),
                    'shap_std': float(np.abs(values).std()),
                }

            return summary

        except Exception as e:
            logger.error(f"Summary generation failed: {e}")
            return {'error': str(e)}

    def _identify_feature_type(self, feature_name: str) -> str:
        """Identify feature type from name"""

        feature_lower = feature_name.lower()

        if any(keyword in feature_lower for keyword in ['text', 'word', 'sentiment', 'length']):
            return 'Text'
        elif any(keyword in feature_lower for keyword in ['date', 'age', 'days', 'duration', 'tenure']):
            return 'Temporal'
        elif any(keyword in feature_lower for keyword in ['amount', 'premium', 'benefit', 'ratio', 'sum']):
            return 'Financial'
        elif any(keyword in feature_lower for keyword in ['encoded', 'category']):
            return 'Categorical'
        elif any(keyword in feature_lower for keyword in ['event', 'count', 'flag']):
            return 'Event-based'
        else:
            return 'Other'
