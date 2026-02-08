import logging
from datetime import datetime
from typing import Dict, Any

logger = logging.getLogger(__name__)


class ModelPerformanceTracker:
    """Track and log model performance metrics"""

    def __init__(self):
        self.performance_history = {}
        self.training_metadata = {}

    def log_training_step(self, step_name: str, duration: float, metadata: Dict[str, Any] = None):
        """Log training step with timing"""

        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'duration_seconds': duration,
            'metadata': metadata or {}
        }

        self.training_metadata[step_name] = log_entry

        logger.info(f"Step '{step_name}' completed in {duration:.1f}s")

        if metadata:
            for key, value in metadata.items():
                logger.info(f"  {key}: {value}")

    def log_model_performance(self, model_name: str, metrics: Dict[str, Any], dataset: str = ""):
        """Log detailed model performance"""

        if model_name not in self.performance_history:
            self.performance_history[model_name] = {}

        self.performance_history[model_name][dataset] = {
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics
        }

        # Log key metrics
        accuracy = metrics.get('accuracy', 0)
        roc_auc = metrics.get('roc_auc', None)

        log_msg = f"{model_name} ({dataset}): Accuracy={accuracy:.4f}"
        if roc_auc:
            log_msg += f", ROC-AUC={roc_auc:.4f}"

        logger.info(log_msg)

    def get_performance_summary(self) -> Dict[str, Any]:
        """Get comprehensive performance summary"""
        return {
            'training_metadata': self.training_metadata,
            'model_performance': self.performance_history,
            'total_training_time': sum(
                step.get('duration_seconds', 0)
                for step in self.training_metadata.values()
            )
        }
