"""
Rule Performance Monitoring System
Tracks and analyzes rule performance, impact, and effectiveness
"""

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional
import json
import numpy as np
import pandas as pd
from collections import defaultdict, Counter

from claim_prediction.src.modules.rulebook.core import RuleStatus

logger = logging.getLogger(__name__)


class RuleMonitor:
    """
    Monitors rule performance and provides analytics
    """

    def __init__(self, rulebook):
        """
        Initialize monitor with rulebook

        Args:
            rulebook: ClaimsRulebook instance to monitor
        """
        self.rulebook = rulebook
        self.decision_log: List[Dict[str, Any]] = []
        self.performance_metrics: Dict[str, Any] = defaultdict(dict)
        self.monitoring_start = datetime.now()

    def log_decision(self, claim_data: Dict[str, Any],
                     decision_result: Dict[str, Any],
                     actual_outcome: Optional[bool] = None):
        """
        Log a decision for monitoring

        Args:
            claim_data: Original claim data
            decision_result: Result from rulebook.process_claim()
            actual_outcome: Actual outcome if known (True=approve, False=reject)
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'claim_id': claim_data.get('claimnumber', 'unknown'),
            'decision': decision_result.get('decision'),
            'decision_source': decision_result.get('decision_source'),
            'rules_applied': decision_result.get('rules_applied', []),
            'claim_amount': claim_data.get('claim_amount', 0),
            'actual_outcome': actual_outcome,
            'ml_probability': decision_result.get('probability'),
            'confidence': decision_result.get('confidence')
        }

        self.decision_log.append(log_entry)
        self._update_performance_metrics(log_entry)

    def _update_performance_metrics(self, log_entry: Dict[str, Any]):
        """Update performance metrics based on new log entry"""
        decision_source = log_entry['decision_source']

        if decision_source not in self.performance_metrics:
            self.performance_metrics[decision_source] = {
                'count': 0,
                'total_amount': 0,
                'decisions': Counter(),
                'correct_predictions': 0,
                'incorrect_predictions': 0
            }

        metrics = self.performance_metrics[decision_source]
        metrics['count'] += 1
        metrics['total_amount'] += log_entry.get('claim_amount', 0)
        metrics['decisions'][log_entry['decision']] += 1

        # Track accuracy if actual outcome is known
        if log_entry['actual_outcome'] is not None:
            predicted = log_entry['decision'] == 'approve'
            if predicted == log_entry['actual_outcome']:
                metrics['correct_predictions'] += 1
            else:
                metrics['incorrect_predictions'] += 1

    def get_rule_performance(self, rule_id: str) -> Dict[str, Any]:
        """
        Get detailed performance metrics for a specific rule

        Args:
            rule_id: Rule identifier

        Returns:
            Performance metrics dictionary
        """
        rule = self.rulebook.get_rule(rule_id)
        if not rule:
            return {'error': f'Rule {rule_id} not found'}

        # Get decisions where this rule was applied
        rule_decisions = [log for log in self.decision_log
                          if rule_id in log.get('rules_applied', [])]

        if not rule_decisions:
            return {
                'rule_id': rule_id,
                'rule_name': rule.name,
                'decisions_influenced': 0,
                'message': 'No decisions influenced yet'
            }

        # Calculate metrics
        total_decisions = len(rule_decisions)
        total_amount = sum(d.get('claim_amount', 0) for d in rule_decisions)

        decision_breakdown = Counter(d['decision'] for d in rule_decisions)

        # Accuracy calculation (if actual outcomes available)
        decisions_with_outcome = [d for d in rule_decisions if d['actual_outcome'] is not None]
        accuracy = None
        if decisions_with_outcome:
            correct = sum(1 for d in decisions_with_outcome
                          if (d['decision'] == 'approve') == d['actual_outcome'])
            accuracy = correct / len(decisions_with_outcome)

        return {
            'rule_id': rule_id,
            'rule_name': rule.name,
            'rule_type': rule.rule_type.value,
            'decisions_influenced': total_decisions,
            'total_claim_amount': total_amount,
            'avg_claim_amount': total_amount / total_decisions if total_decisions > 0 else 0,
            'decision_breakdown': dict(decision_breakdown),
            'accuracy': accuracy,
            'times_evaluated': rule.times_evaluated,
            'times_triggered': rule.times_triggered,
            'trigger_rate': rule.times_triggered / max(rule.times_evaluated, 1),
            'last_triggered': rule.last_triggered
        }

    def get_decision_source_breakdown(self) -> Dict[str, Any]:
        """Analyze breakdown of decision sources"""
        if not self.decision_log:
            return {'message': 'No decisions logged yet'}

        source_stats = {}
        total_decisions = len(self.decision_log)

        for source, metrics in self.performance_metrics.items():
            count = metrics['count']
            source_stats[source] = {
                'count': count,
                'percentage': count / total_decisions * 100,
                'total_amount': metrics['total_amount'],
                'avg_amount': metrics['total_amount'] / count if count > 0 else 0,
                'decision_breakdown': dict(metrics['decisions'])
            }

            # Add accuracy if available
            total_with_outcome = metrics['correct_predictions'] + metrics['incorrect_predictions']
            if total_with_outcome > 0:
                source_stats[source]['accuracy'] = metrics['correct_predictions'] / total_with_outcome
                source_stats[source]['samples_with_outcome'] = total_with_outcome

        return {
            'total_decisions': total_decisions,
            'by_source': source_stats,
            'monitoring_period': {
                'start': self.monitoring_start.isoformat(),
                'duration_hours': (datetime.now() - self.monitoring_start).total_seconds() / 3600
            }
        }

    def identify_problematic_rules(self, min_evaluations: int = 50) -> List[Dict[str, Any]]:
        """
        Identify rules that may need attention

        Args:
            min_evaluations: Minimum evaluations before considering rule

        Returns:
            List of potentially problematic rules with reasons
        """
        problematic = []

        for rule in self.rulebook.rule_index.values():
            if rule.times_evaluated < min_evaluations:
                continue

            issues = []

            # Never triggered despite many evaluations
            if rule.times_triggered == 0:
                issues.append('never_triggered')

            # Very low trigger rate (< 1%)
            trigger_rate = rule.times_triggered / max(rule.times_evaluated, 1)
            if trigger_rate < 0.01:
                issues.append('very_low_trigger_rate')

            # Very high trigger rate for soft features (> 90%) - might be redundant
            if rule.rule_type.value == 'soft_feature' and trigger_rate > 0.9:
                issues.append('always_triggers_may_be_redundant')

            # Check accuracy if we have actual outcomes
            rule_decisions = [log for log in self.decision_log
                              if rule.rule_id in log.get('rules_applied', [])]
            decisions_with_outcome = [d for d in rule_decisions if d['actual_outcome'] is not None]

            if len(decisions_with_outcome) >= 20:  # Minimum sample size
                correct = sum(1 for d in decisions_with_outcome
                              if (d['decision'] == 'approve') == d['actual_outcome'])
                accuracy = correct / len(decisions_with_outcome)

                # Low accuracy (< 60%)
                if accuracy < 0.6:
                    issues.append(f'low_accuracy_{accuracy:.1%}')

            if issues:
                problematic.append({
                    'rule_id': rule.rule_id,
                    'rule_name': rule.name,
                    'rule_type': rule.rule_type.value,
                    'issues': issues,
                    'times_evaluated': rule.times_evaluated,
                    'times_triggered': rule.times_triggered,
                    'trigger_rate': trigger_rate
                })

        return problematic

    def generate_performance_report(self, output_path: str):
        """
        Generate comprehensive performance report

        Args:
            output_path: Path to save HTML report
        """
        stats = self.rulebook.get_statistics()
        source_breakdown = self.get_decision_source_breakdown()
        problematic = self.identify_problematic_rules()

        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>Rule Performance Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; line-height: 1.6; }}
                .summary {{ background: #f4f4f4; padding: 20px; border-radius: 8px; margin: 20px 0; }}
                .metric {{ display: inline-block; margin: 10px 20px; }}
                .metric-value {{ font-size: 2em; font-weight: bold; color: #007bff; }}
                .metric-label {{ color: #666; }}
                .section {{ margin: 30px 0; }}
                table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
                th {{ background: #007bff; color: white; }}
                tr:nth-child(even) {{ background: #f9f9f9; }}
                .warning {{ background: #fff3cd; border-left: 4px solid #ffc107; padding: 15px; margin: 10px 0; }}
                .good {{ color: #28a745; font-weight: bold; }}
                .bad {{ color: #dc3545; font-weight: bold; }}
            </style>
        </head>
        <body>
            <h1>Rule Performance Monitoring Report</h1>
            <p><strong>Report Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

            <div class="summary">
                <h2>Executive Summary</h2>
                <div class="metric">
                    <div class="metric-value">{stats['total_rules']}</div>
                    <div class="metric-label">Total Rules</div>
                </div>
                <div class="metric">
                    <div class="metric-value">{source_breakdown.get('total_decisions', 0):,}</div>
                    <div class="metric-label">Decisions Processed</div>
                </div>
                <div class="metric">
                    <div class="metric-value">{len(problematic)}</div>
                    <div class="metric-label">Rules Needing Attention</div>
                </div>
            </div>

            <div class="section">
                <h2>Decision Source Breakdown</h2>
                <table>
                    <tr>
                        <th>Source</th>
                        <th>Count</th>
                        <th>Percentage</th>
                        <th>Total Amount</th>
                        <th>Avg Amount</th>
                        <th>Accuracy</th>
                    </tr>"""

        for source, source_stats in source_breakdown.get('by_source', {}).items():
            accuracy = source_stats.get('accuracy')
            accuracy_display = f"{accuracy:.1%}" if accuracy else "N/A"
            accuracy_class = 'good' if accuracy and accuracy > 0.8 else 'bad' if accuracy and accuracy < 0.6 else ''

            html += f"""
                    <tr>
                        <td><strong>{source}</strong></td>
                        <td>{source_stats['count']:,}</td>
                        <td>{source_stats['percentage']:.1f}%</td>
                        <td>${source_stats['total_amount']:,.0f}</td>
                        <td>${source_stats['avg_amount']:,.0f}</td>
                        <td class="{accuracy_class}">{accuracy_display}</td>
                    </tr>"""

        html += """
                </table>
            </div>

            <div class="section">
                <h2>Top Performing Rules</h2>
                <table>
                    <tr>
                        <th>Rule ID</th>
                        <th>Name</th>
                        <th>Times Triggered</th>
                        <th>Trigger Rate</th>
                    </tr>"""

        for rule_info in stats.get('most_triggered_rules', [])[:10]:
            html += f"""
                    <tr>
                        <td>{rule_info['rule_id']}</td>
                        <td>{rule_info['name']}</td>
                        <td>{rule_info['times_triggered']:,}</td>
                        <td>{rule_info['trigger_rate']:.1%}</td>
                    </tr>"""

        html += """
                </table>
            </div>"""

        if problematic:
            html += """
            <div class="section">
                <h2>Rules Requiring Attention</h2>"""

            for rule in problematic:
                html += f"""
                <div class="warning">
                    <strong>{rule['rule_id']}: {rule['rule_name']}</strong>
                    <p><strong>Issues:</strong> {', '.join(rule['issues'])}</p>
                    <p>Evaluated: {rule['times_evaluated']:,} | Triggered: {rule['times_triggered']:,} | Rate: {rule['trigger_rate']:.1%}</p>
                </div>"""

            html += """
            </div>"""

        html += """
        </body>
        </html>"""

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html)

        logger.info(f"Performance report generated at {output_path}")

    def export_decision_log(self, output_path: str):
        """Export decision log to CSV for analysis"""
        if not self.decision_log:
            logger.warning("No decisions logged yet")
            return

        df = pd.DataFrame(self.decision_log)

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(output_file, index=False)
        logger.info(f"Decision log exported to {output_path}")

    def calculate_business_impact(self) -> Dict[str, Any]:
        """
        Calculate business impact of rules

        Returns:
            Dictionary with business metrics
        """
        if not self.decision_log:
            return {'message': 'No decisions logged yet'}

        # Cost assumptions (should be configurable)
        COST_FALSE_POSITIVE = 5000  # Incorrectly approved claim
        COST_FALSE_NEGATIVE = 1500  # Incorrectly rejected claim
        COST_MANUAL_REVIEW = 250  # Manual review cost

        total_claims = len(self.decision_log)

        # Decisions with known outcomes
        decisions_with_outcome = [d for d in self.decision_log if d['actual_outcome'] is not None]

        if not decisions_with_outcome:
            return {
                'total_decisions': total_claims,
                'message': 'No actual outcomes available for business impact calculation'
            }

        # Calculate errors
        false_positives = sum(1 for d in decisions_with_outcome
                              if d['decision'] == 'approve' and not d['actual_outcome'])
        false_negatives = sum(1 for d in decisions_with_outcome
                              if d['decision'] == 'reject' and d['actual_outcome'])
        manual_reviews = sum(1 for d in self.decision_log if d['decision'] == 'manual_review')

        # Calculate costs
        fp_cost = false_positives * COST_FALSE_POSITIVE
        fn_cost = false_negatives * COST_FALSE_NEGATIVE
        manual_cost = manual_reviews * COST_MANUAL_REVIEW
        total_cost = fp_cost + fn_cost + manual_cost

        # Calculate savings from automation
        automated_decisions = sum(1 for d in self.decision_log
                                  if d['decision_source'] in ['hard_reject_rule', 'hard_approve_rule'])
        automation_savings = automated_decisions * COST_MANUAL_REVIEW

        net_benefit = automation_savings - total_cost

        return {
            'total_decisions': total_claims,
            'decisions_with_outcome': len(decisions_with_outcome),
            'automated_decisions': automated_decisions,
            'manual_reviews': manual_reviews,
            'automation_rate': automated_decisions / total_claims if total_claims > 0 else 0,
            'errors': {
                'false_positives': false_positives,
                'false_negatives': false_negatives,
                'total_errors': false_positives + false_negatives
            },
            'costs': {
                'false_positive_cost': fp_cost,
                'false_negative_cost': fn_cost,
                'manual_review_cost': manual_cost,
                'total_cost': total_cost
            },
            'savings': {
                'automation_savings': automation_savings,
                'net_benefit': net_benefit
            },
            'cost_assumptions': {
                'false_positive': COST_FALSE_POSITIVE,
                'false_negative': COST_FALSE_NEGATIVE,
                'manual_review': COST_MANUAL_REVIEW
            }
        }

    def compare_ml_vs_rules(self) -> Dict[str, Any]:
        """
        Compare ML model performance vs rule-based decisions

        Returns:
            Comparison metrics
        """
        if not self.decision_log:
            return {'message': 'No decisions logged yet'}

        # Separate decisions by source
        ml_decisions = [d for d in self.decision_log
                        if d['decision_source'] == 'ml_model' and d['actual_outcome'] is not None]
        rule_decisions = [d for d in self.decision_log
                          if d['decision_source'] in ['hard_reject_rule', 'hard_approve_rule']
                          and d['actual_outcome'] is not None]
        override_decisions = [d for d in self.decision_log
                              if d['decision_source'] == 'override_rule' and d['actual_outcome'] is not None]

        def calculate_accuracy(decisions):
            if not decisions:
                return None
            correct = sum(1 for d in decisions if (d['decision'] == 'approve') == d['actual_outcome'])
            return correct / len(decisions)

        comparison = {
            'ml_model': {
                'count': len(ml_decisions),
                'accuracy': calculate_accuracy(ml_decisions)
            },
            'rule_based': {
                'count': len(rule_decisions),
                'accuracy': calculate_accuracy(rule_decisions)
            },
            'override': {
                'count': len(override_decisions),
                'accuracy': calculate_accuracy(override_decisions)
            }
        }

        # Add interpretation
        if comparison['ml_model']['accuracy'] and comparison['rule_based']['accuracy']:
            if comparison['rule_based']['accuracy'] > comparison['ml_model']['accuracy']:
                comparison['interpretation'] = 'Rules outperforming ML model'
            elif comparison['ml_model']['accuracy'] > comparison['rule_based']['accuracy']:
                comparison['interpretation'] = 'ML model outperforming rules'
            else:
                comparison['interpretation'] = 'ML and rules performing similarly'

        return comparison

    def get_monitoring_dashboard_data(self) -> Dict[str, Any]:
        """
        Get comprehensive data for monitoring dashboard

        Returns:
            All monitoring data in single dictionary
        """
        return {
            'timestamp': datetime.now().isoformat(),
            'monitoring_duration_hours': (datetime.now() - self.monitoring_start).total_seconds() / 3600,
            'rule_statistics': self.rulebook.get_statistics(),
            'decision_source_breakdown': self.get_decision_source_breakdown(),
            'business_impact': self.calculate_business_impact(),
            'ml_vs_rules_comparison': self.compare_ml_vs_rules(),
            'problematic_rules': self.identify_problematic_rules(),
            'total_decisions_logged': len(self.decision_log)
        }

    def reset_statistics(self):
        """Reset all monitoring statistics (use with caution)"""
        self.decision_log.clear()
        self.performance_metrics.clear()
        self.monitoring_start = datetime.now()

        # Reset rule statistics
        for rule in self.rulebook.rule_index.values():
            rule.times_evaluated = 0
            rule.times_triggered = 0
            rule.last_triggered = None

        logger.warning("All monitoring statistics have been reset")


class RuleABTester:
    """
    A/B testing framework for rules
    """

    def __init__(self, rulebook, test_rule_ids: List[str], control_rule_ids: List[str]):
        """
        Initialize A/B tester

        Args:
            rulebook: ClaimsRulebook instance
            test_rule_ids: Rule IDs for test group
            control_rule_ids: Rule IDs for control group
        """
        self.rulebook = rulebook
        self.test_rule_ids = set(test_rule_ids)
        self.control_rule_ids = set(control_rule_ids)
        self.test_results: Dict[str, List[Dict[str, Any]]] = {
            'test': [],
            'control': []
        }

    def assign_to_group(self, claim_id: str) -> str:
        """
        Assign claim to test or control group (50/50 split)

        Args:
            claim_id: Claim identifier

        Returns:
            'test' or 'control'
        """
        # Use hash for consistent assignment
        return 'test' if hash(claim_id) % 2 == 0 else 'control'

    def process_claim_ab(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process claim with A/B testing logic

        Args:
            claim_data: Claim information

        Returns:
            Decision result with A/B group assignment
        """
        claim_id = claim_data.get('claimnumber', 'unknown')
        group = self.assign_to_group(claim_id)

        # Temporarily disable/enable rules based on group
        if group == 'test':
            # Disable control rules
            for rule_id in self.control_rule_ids:
                rule = self.rulebook.get_rule(rule_id)
                if rule:
                    rule._original_status = rule.status
                    rule.status = RuleStatus.INACTIVE
        else:
            # Disable test rules
            for rule_id in self.test_rule_ids:
                rule = self.rulebook.get_rule(rule_id)
                if rule:
                    rule._original_status = rule.status
                    rule.status = RuleStatus.INACTIVE

        # Process claim
        result = self.rulebook.process_claim(claim_data)
        result['ab_group'] = group

        # Restore rule statuses
        for rule_id in self.test_rule_ids | self.control_rule_ids:
            rule = self.rulebook.get_rule(rule_id)
            if rule and hasattr(rule, '_original_status'):
                rule.status = rule._original_status
                delattr(rule, '_original_status')

        # Log result
        self.test_results[group].append(result)

        return result

    def get_ab_results(self) -> Dict[str, Any]:
        """
        Get A/B test results

        Returns:
            Comparison of test vs control performance
        """
        test_decisions = self.test_results['test']
        control_decisions = self.test_results['control']

        if not test_decisions or not control_decisions:
            return {'message': 'Insufficient data for A/B analysis'}

        def calculate_metrics(decisions):
            with_outcome = [d for d in decisions if d.get('actual_outcome') is not None]
            if not with_outcome:
                return {}

            correct = sum(1 for d in with_outcome
                          if (d['decision'] == 'approve') == d['actual_outcome'])

            return {
                'count': len(decisions),
                'with_outcome': len(with_outcome),
                'accuracy': correct / len(with_outcome) if with_outcome else None,
                'approval_rate': sum(1 for d in decisions if d['decision'] == 'approve') / len(decisions)
            }

        test_metrics = calculate_metrics(test_decisions)
        control_metrics = calculate_metrics(control_decisions)

        # Statistical significance (simple chi-square test)
        significance = self._calculate_significance(test_metrics, control_metrics)

        return {
            'test_group': test_metrics,
            'control_group': control_metrics,
            'statistical_significance': significance,
            'recommendation': self._generate_ab_recommendation(test_metrics, control_metrics, significance)
        }

    def _calculate_significance(self, test_metrics: Dict, control_metrics: Dict) -> Dict[str, Any]:
        """Calculate statistical significance of A/B test"""
        # Simplified significance calculation
        if not test_metrics.get('accuracy') or not control_metrics.get('accuracy'):
            return {'significant': False, 'reason': 'Insufficient outcome data'}

        # Simple threshold-based significance (in practice, use proper statistical tests)
        accuracy_diff = abs(test_metrics['accuracy'] - control_metrics['accuracy'])
        min_sample_size = min(test_metrics['with_outcome'], control_metrics['with_outcome'])

        is_significant = accuracy_diff > 0.05 and min_sample_size >= 100

        return {
            'significant': is_significant,
            'accuracy_difference': accuracy_diff,
            'min_sample_size': min_sample_size,
            'note': 'Use proper statistical tests for production'
        }

    def _generate_ab_recommendation(self, test_metrics: Dict, control_metrics: Dict,
                                    significance: Dict) -> str:
        """Generate recommendation based on A/B test results"""
        if not significance['significant']:
            return "No significant difference detected. Continue testing or maintain current setup."

        if test_metrics.get('accuracy', 0) > control_metrics.get('accuracy', 0):
            return f"Test group shows {significance['accuracy_difference']:.1%} improvement. Recommend implementing test rules."
        else:
            return f"Control group performing better by {significance['accuracy_difference']:.1%}. Recommend keeping current rules."