"""
MLflow Manager for Insurance Claims Model Tracking
Handles experiment tracking, model logging, and metrics visualization
"""

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from pathlib import Path
from typing import Dict, Any, Optional, List
import logging
import json
import pandas as pd
import numpy as np
from datetime import datetime

logger = logging.getLogger(__name__)


class MLflowManager:
    """
    Manages MLflow experiment tracking and model registry operations
    """

    def __init__(self, config, experiment_name: str = "insurance_claims_prediction"):
        """
        Initialize MLflow manager

        Args:
            config: Configuration object
            experiment_name: Name of the MLflow experiment
        """
        self.config = config
        self.experiment_name = experiment_name
        self.client = MlflowClient()

        # Set tracking URI (can be local or remote)
        tracking_uri = getattr(config.mlflow, 'tracking_uri', 'mlruns')
        mlflow.set_tracking_uri(tracking_uri)

        # Create or get experiment
        try:
            self.experiment = mlflow.get_experiment_by_name(experiment_name)
            if self.experiment is None:
                self.experiment_id = mlflow.create_experiment(
                    experiment_name,
                    tags={"project": "insurance_claims", "version": "v1"}
                )
            else:
                self.experiment_id = self.experiment.experiment_id

            mlflow.set_experiment(experiment_name)
            logger.info(f"MLflow experiment set: {experiment_name}")

        except Exception as e:
            logger.error(f"Failed to initialize MLflow experiment: {e}")
            self.experiment_id = None

    def start_run(self, run_name: Optional[str] = None,
                  tags: Optional[Dict[str, str]] = None) -> Optional[mlflow.ActiveRun]:
        """
        Start a new MLflow run

        Args:
            run_name: Name for the run
            tags: Additional tags for the run

        Returns:
            Active MLflow run or None if failed
        """
        try:
            if run_name is None:
                run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

            run = mlflow.start_run(run_name=run_name, tags=tags or {})
            logger.info(f"Started MLflow run: {run_name}")
            return run

        except Exception as e:
            logger.error(f"Failed to start MLflow run: {e}")
            return None

    def log_params(self, params: Dict[str, Any]) -> bool:
        """
        Log parameters to current run

        Args:
            params: Dictionary of parameters to log

        Returns:
            True if successful, False otherwise
        """
        try:
            # Flatten nested dictionaries
            flat_params = self._flatten_dict(params)

            # MLflow has limitations on param values
            for key, value in flat_params.items():
                try:
                    # Convert to string and truncate if needed
                    str_value = str(value)
                    if len(str_value) > 250:
                        str_value = str_value[:250] + "..."
                    mlflow.log_param(key, str_value)
                except Exception as e:
                    logger.warning(f"Failed to log param {key}: {e}")

            logger.info(f"Logged {len(flat_params)} parameters to MLflow")
            return True

        except Exception as e:
            logger.error(f"Failed to log parameters: {e}")
            return False

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> bool:
        """
        Log metrics to current run

        Args:
            metrics: Dictionary of metrics to log
            step: Optional step number for metrics

        Returns:
            True if successful, False otherwise
        """
        try:
            for key, value in metrics.items():
                if isinstance(value, (int, float, np.number)):
                    mlflow.log_metric(key, float(value), step=step)
                else:
                    logger.warning(f"Skipping non-numeric metric {key}: {type(value)}")

            logger.info(f"Logged {len(metrics)} metrics to MLflow")
            return True

        except Exception as e:
            logger.error(f"Failed to log metrics: {e}")
            return False

    def log_model(self, model, artifact_path: str = "model",
                  registered_model_name: Optional[str] = None,
                  signature=None, input_example=None) -> bool:
        try:
            # Sanitize artifact_path
            import re
            safe_artifact_path = re.sub(r'[^A-Za-z0-9_/]', '_', artifact_path)

            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path=safe_artifact_path,  # Path in artifact store
                registered_model_name=registered_model_name,  # Model registry name (no slashes)
                signature=signature,
                input_example=input_example
            )

            logger.info(f"Model logged to MLflow at {safe_artifact_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to log model: {e}")
            return False

    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None) -> bool:
        """
        Log artifact file to MLflow

        Args:
            local_path: Path to local file
            artifact_path: Path within artifacts directory

        Returns:
            True if successful, False otherwise
        """
        try:
            mlflow.log_artifact(local_path, artifact_path)
            logger.info(f"Artifact logged: {local_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to log artifact: {e}")
            return False

    def log_dict(self, dictionary: Dict, filename: str) -> bool:
        """
        Log dictionary as JSON artifact

        Args:
            dictionary: Dictionary to log
            filename: Name for the JSON file

        Returns:
            True if successful, False otherwise
        """
        try:
            mlflow.log_dict(dictionary, filename)
            logger.info(f"Dictionary logged as {filename}")
            return True

        except Exception as e:
            logger.error(f"Failed to log dictionary: {e}")
            return False

    def log_figure(self, figure, filename: str) -> bool:
        """
        Log matplotlib/plotly figure

        Args:
            figure: Figure object to log
            filename: Name for the figure file

        Returns:
            True if successful, False otherwise
        """
        try:
            mlflow.log_figure(figure, filename)
            logger.info(f"Figure logged as {filename}")
            return True

        except Exception as e:
            logger.error(f"Failed to log figure: {e}")
            return False

    def log_dataframe(self, df: pd.DataFrame, filename: str) -> bool:
        """
        Log pandas DataFrame as CSV artifact

        Args:
            df: DataFrame to log
            filename: Name for the CSV file

        Returns:
            True if successful, False otherwise
        """
        try:
            # Save temporarily and log
            temp_path = f"/tmp/{filename}"
            df.to_csv(temp_path, index=False)
            mlflow.log_artifact(temp_path)

            # Clean up
            Path(temp_path).unlink(missing_ok=True)

            logger.info(f"DataFrame logged as {filename}")
            return True

        except Exception as e:
            logger.error(f"Failed to log DataFrame: {e}")
            return False

    def create_model_comparison_chart(self, model_metrics: Dict[str, Dict[str, float]]) -> bool:
        """
        Create and log model comparison visualization

        Args:
            model_metrics: Dictionary mapping model names to their metrics

        Returns:
            True if successful, False otherwise
        """
        try:
            import matplotlib.pyplot as plt

            # Extract metrics
            models = list(model_metrics.keys())
            accuracy = [model_metrics[m].get('accuracy', 0) for m in models]
            roc_auc = [model_metrics[m].get('roc_auc', 0) for m in models]

            # Create comparison chart
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

            # Accuracy comparison
            ax1.barh(models, accuracy, color='skyblue')
            ax1.set_xlabel('Accuracy')
            ax1.set_title('Model Accuracy Comparison')
            ax1.set_xlim([0, 1])

            # ROC-AUC comparison
            ax2.barh(models, roc_auc, color='lightcoral')
            ax2.set_xlabel('ROC-AUC')
            ax2.set_title('Model ROC-AUC Comparison')
            ax2.set_xlim([0, 1])

            plt.tight_layout()

            # Log figure
            self.log_figure(fig, "model_comparison.png")
            plt.close(fig)

            return True

        except Exception as e:
            logger.error(f"Failed to create model comparison chart: {e}")
            return False

    def log_category_summary(self, category_results: Dict[str, Any]) -> bool:
        """
        Log summary of category-based training results

        Args:
            category_results: Dictionary of results per category

        Returns:
            True if successful, False otherwise
        """
        try:
            summary = {
                'total_categories': 0,
                'successful_categories': 0,
                'avg_accuracy': 0,
                'avg_roc_auc': 0,
                'category_details': {}
            }

            accuracies = []
            roc_aucs = []

            for category_name, results in category_results.items():
                if category_name.startswith('_') or not isinstance(results, dict):
                    continue

                summary['total_categories'] += 1

                final_eval = results.get('final_evaluation', {})
                if isinstance(final_eval, dict):
                    accuracy = final_eval.get('accuracy', 0)
                    roc_auc = final_eval.get('roc_auc', 0)

                    if accuracy > 0:
                        summary['successful_categories'] += 1
                        accuracies.append(accuracy)

                        if roc_auc > 0:
                            roc_aucs.append(roc_auc)

                    summary['category_details'][category_name] = {
                        'accuracy': accuracy,
                        'roc_auc': roc_auc
                    }

            # Calculate averages
            if accuracies:
                summary['avg_accuracy'] = float(np.mean(accuracies))
            if roc_aucs:
                summary['avg_roc_auc'] = float(np.mean(roc_aucs))

            # Log summary
            self.log_dict(summary, "category_training_summary.json")

            # Log aggregate metrics
            mlflow.log_metric("total_categories", summary['total_categories'])
            mlflow.log_metric("successful_categories", summary['successful_categories'])
            mlflow.log_metric("avg_category_accuracy", summary['avg_accuracy'])
            mlflow.log_metric("avg_category_roc_auc", summary['avg_roc_auc'])

            logger.info("Category summary logged to MLflow")
            return True

        except Exception as e:
            logger.error(f"Failed to log category summary: {e}")
            return False

    def end_run(self, status: str = "FINISHED") -> bool:
        """
        End current MLflow run

        Args:
            status: Run status (FINISHED, FAILED, KILLED)

        Returns:
            True if successful, False otherwise
        """
        try:
            mlflow.end_run(status=status)
            logger.info(f"MLflow run ended with status: {status}")
            return True

        except Exception as e:
            logger.error(f"Failed to end MLflow run: {e}")
            return False

    def _flatten_dict(self, d: Dict, parent_key: str = '', sep: str = '.') -> Dict:
        """
        Flatten nested dictionary

        Args:
            d: Dictionary to flatten
            parent_key: Parent key prefix
            sep: Separator for nested keys

        Returns:
            Flattened dictionary
        """
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k

            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            elif isinstance(v, (list, tuple)):
                # Convert lists to string representation
                items.append((new_key, str(v)))
            else:
                items.append((new_key, v))

        return dict(items)


def log_training_run(mlflow_manager: MLflowManager,
                     config: Any,
                     results: Dict[str, Any],
                     models: Dict[str, Any],
                     run_name: Optional[str] = None) -> bool:
    """
    Comprehensive logging of training run to MLflow

    Args:
        mlflow_manager: MLflow manager instance
        config: Configuration object
        results: Training results dictionary
        models: Dictionary of trained models
        run_name: Optional name for the run

    Returns:
        True if successful, False otherwise
    """
    try:
        # Start MLflow run
        training_metadata = results.get('training_metadata', {})
        if run_name is None:
            training_type = training_metadata.get('training_type', 'unknown')
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            run_name = f"{training_type}_{timestamp}"

        tags = {
            "training_type": training_metadata.get('training_type', 'unknown'),
            "model_version": "v1",
            "environment": "production"
        }

        mlflow_manager.start_run(run_name=run_name, tags=tags)

        # Log configuration parameters
        config_params = {
            'features.use_llm_features': config.features.use_llm_features,
            'model.output_dir': config.model.output_dir,
            'data.split_strategy': getattr(config.data, 'split_strategy', 'random'),
            'training_type': training_metadata.get('training_type', 'unknown'),
            'models_created': training_metadata.get('models_created', 0)
        }
        mlflow_manager.log_params(config_params)

        # Log overall training metrics
        overall_metrics = {
            'total_training_time': training_metadata.get('total_training_time', 0),
            'models_created': training_metadata.get('models_created', 0)
        }
        mlflow_manager.log_metrics(overall_metrics)

        # Log per-model metrics
        for dataset_name, result in results.items():
            if dataset_name in ['training_metadata', 'performance_tracking', 'artifacts']:
                continue

            if not isinstance(result, dict):
                continue

            final_eval = result.get('final_evaluation', {})
            if isinstance(final_eval, dict):
                prefix = dataset_name.replace('category_', '').replace('whole_dataset', 'main')

                model_metrics = {
                    f'{prefix}_accuracy': final_eval.get('accuracy', 0),
                    f'{prefix}_roc_auc': final_eval.get('roc_auc', 0)
                }
                mlflow_manager.log_metrics(model_metrics)

        # Log models
        for dataset_name, model in models.items():
            try:
                artifact_path = f"models/{dataset_name}"
                mlflow_manager.log_model(model, artifact_path=artifact_path)
            except Exception as e:
                logger.warning(f"Failed to log model {dataset_name}: {e}")

        # Log training summary
        mlflow_manager.log_dict(training_metadata, "training_metadata.json")

        # End run
        mlflow_manager.end_run(status="FINISHED")

        logger.info("Training run successfully logged to MLflow")
        return True

    except Exception as e:
        logger.error(f"Failed to log training run to MLflow: {e}")
        try:
            mlflow_manager.end_run(status="FAILED")
        except:
            pass
        return False