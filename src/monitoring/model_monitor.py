import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ModelMonitor:
    """Monitor model performance and data drift in production"""

    def __init__(self, model_path: str, alert_thresholds: Optional[Dict[str, float]] = None):
        self.model_path = Path(model_path)
        self.alert_thresholds = alert_thresholds or {
            'accuracy_drop': 0.05,  # Alert if accuracy drops by 5%
            'feature_drift': 0.1,  # Alert if feature mean shifts by 10%
            'prediction_drift': 0.1  # Alert if prediction distribution shifts by 10%
        }

        self.baseline_metrics = self._load_baseline_metrics()
        self.monitoring_history = []

    def _load_baseline_metrics(self) -> Dict[str, Any]:
        """Load baseline metrics from training"""

        baseline_file = self.model_path / "performance_summary.json"
        if baseline_file.exists():
            try:
                with open(baseline_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load baseline metrics: {e}")

        return {}

    def monitor_batch(self, predictions: np.ndarray, actuals: Optional[np.ndarray] = None,
                      features: Optional[pd.DataFrame] = None,
                      metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Monitor a batch of predictions"""

        monitoring_result = {
            'timestamp': datetime.now().isoformat(),
            'batch_size': len(predictions),
            'metadata': metadata or {}
        }

        # Performance monitoring (if actuals available)
        if actuals is not None:
            performance_alerts = self._check_performance_drift(predictions, actuals)
            monitoring_result['performance_alerts'] = performance_alerts

        # Feature drift monitoring (if features available)
        if features is not None:
            drift_alerts = self._check_feature_drift(features)
            monitoring_result['drift_alerts'] = drift_alerts

        # Prediction distribution monitoring
        prediction_alerts = self._check_prediction_drift(predictions)
        monitoring_result['prediction_alerts'] = prediction_alerts

        # Store monitoring history
        self.monitoring_history.append(monitoring_result)

        # Generate alerts
        all_alerts = []
        for alert_type in ['performance_alerts', 'drift_alerts', 'prediction_alerts']:
            if alert_type in monitoring_result:
                all_alerts.extend(monitoring_result[alert_type])

        if all_alerts:
            logger.warning(f"Model monitoring alerts: {len(all_alerts)} issues detected")
            for alert in all_alerts:
                logger.warning(f"  {alert}")
        else:
            logger.info("Model monitoring: No alerts detected")

        return monitoring_result

    def _check_performance_drift(self, predictions: np.ndarray, actuals: np.ndarray) -> List[str]:
        """Check for performance drift"""

        alerts = []
        current_accuracy = (predictions == actuals).mean()

        # Compare with baseline
        baseline_accuracy = self._get_baseline_accuracy()
        if baseline_accuracy and current_accuracy < (baseline_accuracy - self.alert_thresholds['accuracy_drop']):
            alerts.append(f"Accuracy dropped: {current_accuracy:.3f} vs baseline {baseline_accuracy:.3f}")

        return alerts

    def _check_feature_drift(self, features: pd.DataFrame) -> List[str]:
        """Check for feature drift"""

        alerts = []

        # Load baseline feature statistics
        baseline_features = self._get_baseline_features()
        if not baseline_features:
            return alerts

        for col in features.columns:
            if col in baseline_features:
                current_mean = features[col].mean()
                baseline_mean = baseline_features[col].get('mean', current_mean)

                if abs(current_mean - baseline_mean) > abs(baseline_mean * self.alert_thresholds['feature_drift']):
                    alerts.append(f"Feature drift in {col}: {current_mean:.3f} vs baseline {baseline_mean:.3f}")

        return alerts

    def _check_prediction_drift(self, predictions: np.ndarray) -> List[str]:
        """Check for prediction distribution drift"""

        alerts = []

        # Check acceptance rate drift
        current_acceptance_rate = predictions.mean() if len(np.unique(predictions)) == 2 else None
        baseline_acceptance_rate = self._get_baseline_acceptance_rate()

        if current_acceptance_rate and baseline_acceptance_rate:
            drift = abs(current_acceptance_rate - baseline_acceptance_rate)
            if drift > self.alert_thresholds['prediction_drift']:
                alerts.append(
                    f"Prediction drift: acceptance rate {current_acceptance_rate:.3f} vs baseline {baseline_acceptance_rate:.3f}")

        return alerts

    def _get_baseline_accuracy(self) -> Optional[float]:
        """Get baseline accuracy from training results"""
        try:
            return self.baseline_metrics['model_performance']['final_test']['accuracy']
        except (KeyError, TypeError):
            return None

    def _get_baseline_features(self) -> Dict[str, Dict[str, float]]:
        """Get baseline feature statistics"""
        # This would ideally be saved during training
        # For now, return empty dict
        return {}

    def _get_baseline_acceptance_rate(self) -> Optional[float]:
        """Get baseline acceptance rate"""
        try:
            test_dist = self.baseline_metrics.get('data_summary', {}).get('test_class_distribution', {})
            total = sum(test_dist.values())
            return test_dist.get('1', 0) / total if total > 0 else None
        except (KeyError, TypeError, ZeroDivisionError):
            return None

    def generate_monitoring_report(self, days: int = 7) -> Dict[str, Any]:
        """Generate monitoring report for specified period"""

        cutoff_date = datetime.now() - timedelta(days=days)
        recent_history = [
            record for record in self.monitoring_history
            if datetime.fromisoformat(record['timestamp']) > cutoff_date
        ]

        if not recent_history:
            return {'message': 'No monitoring data available for specified period'}

        # Aggregate metrics
        total_predictions = sum(record['batch_size'] for record in recent_history)
        total_alerts = sum(
            len(record.get('performance_alerts', [])) +
            len(record.get('drift_alerts', [])) +
            len(record.get('prediction_alerts', []))
            for record in recent_history
        )

        return {
            'period_days': days,
            'total_predictions': total_predictions,
            'total_batches': len(recent_history),
            'total_alerts': total_alerts,
            'alert_rate': total_alerts / len(recent_history),
            'recent_history': recent_history[-10:]  # Last 10 entries
        }
