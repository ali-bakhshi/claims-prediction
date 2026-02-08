import json
import logging
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import joblib
import mlflow
import numpy as np
import pandas as pd

from .feature_pipeline import FeaturePipeline
from ..models.ensemble import EnsembleModel
from ..modules.business_reporting import CategoryBusinessAnalyzer
from ..modules.explainability_module import CategoryExplainabilityManager
from ..modules.imbalance_handler import ImbalanceHandler
from ..modules.model_performance_tracker import ModelPerformanceTracker
from ..utils.azure_auth import AzureAuthenticator
from ..utils.data_utils import simulate_raw_data_from_processed
from ...data.loaders import ClaimsDataLoader
from ...data.processors import DataProcessor
from ...data.splitter import DataSplitter
from ..modules.rulebook.core import ClaimsRulebook, RuleType
from ..modules.rulebook.australian_rules import create_australian_insurance_rulebook
from ..modules.rulebook.monitor import RuleMonitor, RuleABTester

logger = logging.getLogger(__name__)


class TrainingPipeline:
    def __init__(self, config):
        self.config = config
        self.components = {}
        self.artifacts = {}
        self.performance_tracker = ModelPerformanceTracker()

        # Initialize MLflow manager
        try:
            from ..utils.mlflow_manager import MLflowManager
            self.mlflow_manager = MLflowManager(config)
            logger.info("MLflow manager initialized successfully")
        except Exception as e:
            logger.warning(f"MLflow initialization failed: {e}. Continuing without MLflow tracking.")
            self.mlflow_manager = None

        # Initialize explainability and business analyzer with default output dirs (will be set in run_training)
        self.category_explainability_manager = CategoryExplainabilityManager(config,
                                                                             base_output_dir="explainability_reports")
        self.category_business_analyzer = CategoryBusinessAnalyzer(config, base_output_dir="business_reports")

        self._initialize_components()

        # Initialize rulebook
        self.rulebook = create_australian_insurance_rulebook()
        self.rule_monitor = RuleMonitor(self.rulebook)

        self.save_dir = self._get_saving_directory()

        logger.info(f"Rulebook initialized with {sum(len(rules) for rules in self.rulebook.rules.values())} rules")

    def _initialize_components(self):
        """Initialize pipeline components including business reporter"""

        # Azure authenticator
        if self.config.features.use_llm_features:
            try:
                self.components['azure_auth'] = AzureAuthenticator(self.config.azure)
                logger.info("Azure authenticator initialized")
            except Exception as e:
                logger.warning(f"Azure auth failed: {e}. Disabling LLM features.")
                self.config.features.use_llm_features = False

        # Core components
        self.components['data_loader'] = ClaimsDataLoader(self.config)
        self.components['data_processor'] = DataProcessor(self.config)
        self.components['data_splitter'] = DataSplitter(self.config)
        self.components['imbalance_handler'] = ImbalanceHandler(self.config)

        # Feature pipeline
        self.components['feature_pipeline'] = FeaturePipeline(
            self.config,
            self.components.get('azure_auth')
        )

        # Business reporting (NEW COMPONENT)
        try:
            from ..modules.business_reporting import BusinessReportGenerator
            self.business_reporter = BusinessReportGenerator(
                self.config,
                output_dir=str(Path(self.save_dir) / "business_reports")
            )
            logger.info("Business reporter initialized")
        except Exception as e:
            logger.warning(f"Business reporter initialization failed: {e}")
            # Create dummy business reporter that returns empty results
            self.business_reporter = self._create_dummy_business_reporter()

    def _get_saving_directory(self):
        # Set up SINGLE output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = Path("models") / (f"claim_prediction_by_category_{timestamp}")
        save_dir.mkdir(parents=True, exist_ok=True)
        return save_dir

    def _apply_rules_before_ml(self, processed_data: pd.DataFrame) -> pd.DataFrame:
        """
        ENHANCED: Apply rules with LLM feature integration and advanced filtering
        """
        logger.info("=" * 60)
        logger.info("APPLYING ENHANCED BUSINESS RULES TO TRAINING DATA")
        logger.info("=" * 60)

        enhanced_data = []
        hard_reject_count = 0
        hard_approve_count = 0
        workcover_coordination_count = 0  # NEW

        # Enhanced tracking
        rule_trigger_counts = {}
        soft_feature_counts = {}
        dynamic_threshold_adjustments = []  # NEW
        llm_enhanced_decisions = 0  # NEW

        for idx, row in processed_data.iterrows():
            claim_data = row.to_dict()

            # Check hard rejects (including LLM-enhanced rules)
            hard_reject = self.rulebook.apply_hard_rejects(claim_data)
            if hard_reject:
                hard_reject_count += 1
                rule_id = hard_reject.get('rule_id', 'unknown')
                rule_trigger_counts[rule_id] = rule_trigger_counts.get(rule_id, 0) + 1

                # Track if LLM features contributed to decision
                if rule_id in ['HR005', 'HR006', 'HR007', 'HR008']:  # LLM-enhanced rules
                    llm_enhanced_decisions += 1

                continue  # Don't train on these

            # Check hard approves
            hard_approve = self.rulebook.apply_hard_approves(claim_data)
            if hard_approve:
                hard_approve_count += 1
                rule_id = hard_approve.get('rule_id', 'unknown')
                rule_trigger_counts[rule_id] = rule_trigger_counts.get(rule_id, 0) + 1
                continue  # Don't train on these

            # Apply soft features (including LLM composites)
            enhanced_features = self.rulebook.apply_soft_features(claim_data)

            # Track soft feature generation
            for key, value in enhanced_features.items():
                if not key.startswith('rule_'):  # Skip metadata
                    soft_feature_counts[key] = soft_feature_counts.get(key, 0) + 1

                    # Track LLM composite features specially
                    if key.startswith('llm_'):
                        claim_data[f'rulebook_{key}'] = value  # Prefix to avoid conflicts

            # Add all enhanced features to claim
            for feature_name, feature_value in enhanced_features.items():
                if not feature_name.startswith('rule_'):  # Skip metadata
                    claim_data[f'rulebook_{feature_name}'] = feature_value

            enhanced_data.append(claim_data)

        # Enhanced reporting
        logger.info(f"\nEnhanced Rule Filtering Results:")
        logger.info(f"  Original Claims: {len(processed_data):,}")
        logger.info(f"  Hard Rejects: {hard_reject_count:,} ({hard_reject_count / len(processed_data) * 100:.1f}%)")
        logger.info(f"    - LLM-Enhanced Rejects: {llm_enhanced_decisions:,}")
        logger.info(f"  Hard Approves: {hard_approve_count:,} ({hard_approve_count / len(processed_data) * 100:.1f}%)")
        logger.info(
            f"  ML Training Cases: {len(enhanced_data):,} ({len(enhanced_data) / len(processed_data) * 100:.1f}%)")

        # Log rule effectiveness
        if rule_trigger_counts:
            logger.info(f"\nHard Rules Triggered (Top 10):")
            for rule_id, count in sorted(rule_trigger_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
                rule = self.rulebook.get_rule(rule_id)
                rule_name = rule.name if rule else "Unknown"
                is_llm_enhanced = ' [LLM-Enhanced]' if rule_id in ['HR005', 'HR006', 'OR004', 'OR005'] else ''
                logger.info(f"  {rule_id} ({rule_name}){is_llm_enhanced}: {count:,} times")

        # Log soft features with LLM indicators
        if soft_feature_counts:
            logger.info(f"\nSoft Features Generated:")
            logger.info(f"  Total Unique Features: {len(soft_feature_counts)}")

            # Separate LLM vs traditional features
            llm_features = {k: v for k, v in soft_feature_counts.items() if k.startswith('llm_')}
            traditional_features = {k: v for k, v in soft_feature_counts.items() if not k.startswith('llm_')}

            if llm_features:
                logger.info(f"  LLM-Derived Features: {len(llm_features)}")
                for feature, count in sorted(llm_features.items(), key=lambda x: x[1], reverse=True)[:5]:
                    logger.info(f"    {feature}: {count:,} claims ({count / len(enhanced_data) * 100:.1f}%)")

            if traditional_features:
                logger.info(f"  Traditional Rule Features: {len(traditional_features)}")
                for feature, count in sorted(traditional_features.items(), key=lambda x: x[1], reverse=True)[:5]:
                    logger.info(f"    {feature}: {count:,} claims ({count / len(enhanced_data) * 100:.1f}%)")

        enhanced_df = pd.DataFrame(enhanced_data)

        # Store enhanced statistics
        self.rule_filtering_stats = {
            'original_count': len(processed_data),
            'hard_rejects': hard_reject_count,
            'hard_approves': hard_approve_count,
            'llm_enhanced_decisions': llm_enhanced_decisions,
            'ml_training_count': len(enhanced_data),
            'rule_trigger_counts': rule_trigger_counts,
            'soft_feature_counts': soft_feature_counts,
            'soft_features_added': len(soft_feature_counts),
            'llm_features_added': len([k for k in soft_feature_counts.keys() if k.startswith('llm_')]),
            'automation_rate': (hard_reject_count + hard_approve_count) / len(processed_data),
            'llm_contribution_rate': llm_enhanced_decisions / max(hard_reject_count + hard_approve_count, 1)
        }

        logger.info("=" * 60)
        return enhanced_df

    def _generate_rulebook_performance_report(self, save_dir: Path):
        """
        ENHANCED: Generate detailed rulebook performance report with LLM insights
        """
        try:
            rulebook_dir = save_dir / "rulebook_reports"
            rulebook_dir.mkdir(parents=True, exist_ok=True)

            stats = self.rule_filtering_stats
            rulebook_stats = self.rulebook.get_statistics()

            # Calculate LLM contribution
            llm_contribution_pct = (stats.get('llm_enhanced_decisions', 0) /
                                    max(stats.get('hard_rejects', 0) + stats.get('hard_approves', 0), 1) * 100)

            html_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <meta charset="UTF-8">
                <title>Enhanced Rulebook Performance Report</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 20px; line-height: 1.6; }}
                    .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                              color: white; padding: 30px; border-radius: 10px; margin-bottom: 30px; }}
                    .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); 
                                   gap: 20px; margin: 20px 0; }}
                    .metric-card {{ background: white; padding: 20px; border-radius: 8px; 
                                   box-shadow: 0 2px 5px rgba(0,0,0,0.1); text-align: center; border-left: 4px solid; }}
                    .metric-card.blue {{ border-left-color: #3b82f6; }}
                    .metric-card.red {{ border-left-color: #ef4444; }}
                    .metric-card.green {{ border-left-color: #10b981; }}
                    .metric-card.purple {{ border-left-color: #8b5cf6; }}
                    .metric-card.orange {{ border-left-color: #f59e0b; }}
                    .metric-value {{ font-size: 2.5em; font-weight: bold; margin: 10px 0; }}
                    .metric-label {{ color: #6b7280; }}
                    table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                    th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
                    th {{ background: #3b82f6; color: white; }}
                    tr:nth-child(even) {{ background: #f9fafb; }}
                    .section {{ background: white; padding: 25px; margin: 20px 0; 
                               border-radius: 10px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }}
                    .insight {{ background: #eff6ff; border-left: 4px solid #3b82f6; 
                               padding: 15px; margin: 15px 0; border-radius: 5px; }}
                    .llm-badge {{ background: #8b5cf6; color: white; padding: 2px 8px; 
                                 border-radius: 12px; font-size: 0.8em; margin-left: 5px; }}
                </style>
            </head>
            <body>
                <div class="header">
                    <h1>Enhanced Rulebook Performance Report</h1>
                    <p>Training Pipeline Integration Analysis with LLM Features</p>
                    <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                </div>

                <div class="metric-grid">
                    <div class="metric-card blue">
                        <div class="metric-label">Original Claims</div>
                        <div class="metric-value" style="color: #3b82f6;">{stats.get('original_count', 0):,}</div>
                    </div>
                    <div class="metric-card red">
                        <div class="metric-label">Hard Rejects</div>
                        <div class="metric-value" style="color: #ef4444;">{stats.get('hard_rejects', 0):,}</div>
                        <div class="metric-label">{stats.get('hard_rejects', 0) / max(stats.get('original_count', 1), 1) * 100:.1f}%</div>
                    </div>
                    <div class="metric-card green">
                        <div class="metric-label">Hard Approves</div>
                        <div class="metric-value" style="color: #10b981;">{stats.get('hard_approves', 0):,}</div>
                        <div class="metric-label">{stats.get('hard_approves', 0) / max(stats.get('original_count', 1), 1) * 100:.1f}%</div>
                    </div>
                    <div class="metric-card purple">
                        <div class="metric-label">ML Training Cases</div>
                        <div class="metric-value" style="color: #8b5cf6;">{stats.get('ml_training_count', 0):,}</div>
                        <div class="metric-label">{stats.get('ml_training_count', 0) / max(stats.get('original_count', 1), 1) * 100:.1f}%</div>
                    </div>
                    <div class="metric-card orange">
                        <div class="metric-label">LLM-Enhanced Decisions</div>
                        <div class="metric-value" style="color: #f59e0b;">{stats.get('llm_enhanced_decisions', 0):,}</div>
                        <div class="metric-label">{llm_contribution_pct:.1f}% of rule decisions</div>
                    </div>
                </div>

                <div class="insight">
                    <h3>🤖 LLM Integration Impact</h3>
                    <p><strong>{llm_contribution_pct:.1f}%</strong> of automated rule decisions were enhanced by LLM analysis.</p>
                    <p><strong>LLM Features Added:</strong> {stats.get('llm_features_added', 0)} specialized features for ML training</p>
                    <p><strong>Overall Automation:</strong> {stats.get('automation_rate', 0) * 100:.1f}% of claims handled by rules</p>
                </div>

                <div class="section">
                    <h2>Hard Rules Performance</h2>
                    <table>
                        <tr>
                            <th>Rule ID</th>
                            <th>Rule Name</th>
                            <th>Times Triggered</th>
                            <th>% of Total</th>
                            <th>Type</th>
                        </tr>
            """

            rule_triggers = stats.get('rule_trigger_counts', {})
            for rule_id, count in sorted(rule_triggers.items(), key=lambda x: x[1], reverse=True):
                rule = self.rulebook.get_rule(rule_id)
                rule_name = rule.name if rule else "Unknown"
                percentage = count / stats.get('original_count', 1) * 100

                # Identify LLM-enhanced rules
                is_llm_enhanced = rule_id in ['HR005', 'HR006', 'OR004', 'OR005']
                llm_badge = '<span class="llm-badge">LLM</span>' if is_llm_enhanced else ''

                html_content += f"""
                        <tr>
                            <td><strong>{rule_id}</strong></td>
                            <td>{rule_name} {llm_badge}</td>
                            <td>{count:,}</td>
                            <td>{percentage:.2f}%</td>
                            <td>{'LLM-Enhanced' if is_llm_enhanced else 'Traditional'}</td>
                        </tr>
                """

            html_content += """
                    </table>
                </div>

                <div class="section">
                    <h2>Soft Features Generated</h2>
            """

            soft_features = stats.get('soft_feature_counts', {})
            llm_features = {k: v for k, v in soft_features.items() if k.startswith('llm_')}
            traditional_features = {k: v for k, v in soft_features.items() if not k.startswith('llm_')}

            html_content += f"""
                    <p><strong>Total Soft Features:</strong> {stats.get('soft_features_added', 0)}</p>
                    <p><strong>LLM-Derived Features:</strong> {len(llm_features)}</p>
                    <p><strong>Traditional Rule Features:</strong> {len(traditional_features)}</p>

                    <h3>LLM Features (Top 10)</h3>
                    <table>
                        <tr>
                            <th>Feature Name</th>
                            <th>Claims Enhanced</th>
                            <th>Coverage %</th>
                        </tr>
            """

            ml_training_count = stats.get('ml_training_count', 1)
            for feature, count in sorted(llm_features.items(), key=lambda x: x[1], reverse=True)[:10]:
                coverage = count / ml_training_count * 100
                html_content += f"""
                        <tr>
                            <td><code>{feature}</code> <span class="llm-badge">LLM</span></td>
                            <td>{count:,}</td>
                            <td>{coverage:.1f}%</td>
                        </tr>
                """

            html_content += """
                    </table>

                    <h3>Traditional Rule Features (Top 10)</h3>
                    <table>
                        <tr>
                            <th>Feature Name</th>
                        <th>Claims Enhanced</th>
                        <th>Coverage %</th>
                    </tr>
            """

            for feature, count in sorted(traditional_features.items(), key=lambda x: x[1], reverse=True)[:10]:
                coverage = count / ml_training_count * 100
                html_content += f"""
                        <tr>
                            <td><code>{feature}</code></td>
                            <td>{count:,}</td>
                            <td>{coverage:.1f}%</td>
                        </tr>
                """

            html_content += f"""
                    </table>
                </div>
    
                <div class="section">
                    <h2>Rulebook Statistics</h2>
                    <table>
                        <tr>
                            <th>Category</th>
                            <th>Count</th>
                        </tr>
                        <tr>
                            <td>Total Rules</td>
                            <td><strong>{rulebook_stats['total_rules']}</strong></td>
                        </tr>
            """

            for rule_type, count in rulebook_stats['rules_by_type'].items():
                html_content += f"""
                        <tr>
                            <td>{rule_type.replace('_', ' ').title()}</td>
                            <td>{count}</td>
                        </tr>
                """

            html_content += """
                    </table>
                </div>
    
                <div class="insight">
                    <h3>Integration Quality Assessment</h3>
                    <ul>
            """

            # Quality checks with LLM consideration
            automation_rate = stats.get('automation_rate', 0)
            llm_features_count = stats.get('llm_features_added', 0)

            if automation_rate > 0.3:
                html_content += '<li style="color: #10b981;">✓ Excellent automation rate (>30%)</li>'
            elif automation_rate > 0.15:
                html_content += '<li style="color: #f59e0b;">⚠ Moderate automation rate (15-30%)</li>'
            else:
                html_content += '<li style="color: #ef4444;">✗ Low automation rate (<15%) - consider adding more rules</li>'

            if llm_contribution_pct > 20:
                html_content += f'<li style="color: #10b981;">✓ Strong LLM contribution ({llm_contribution_pct:.1f}% of rule decisions)</li>'
            elif llm_contribution_pct > 10:
                html_content += f'<li style="color: #f59e0b;">⚠ Moderate LLM contribution ({llm_contribution_pct:.1f}%)</li>'
            else:
                html_content += f'<li style="color: #ef4444;">✗ Low LLM contribution ({llm_contribution_pct:.1f}%) - LLM features may not be triggering effectively</li>'

            if llm_features_count >= 5:
                html_content += f'<li style="color: #10b981;">✓ Good LLM feature enhancement ({llm_features_count} features added)</li>'
            elif llm_features_count > 0:
                html_content += f'<li style="color: #f59e0b;">⚠ Limited LLM features ({llm_features_count}) - consider enabling more LLM analysis</li>'
            else:
                html_content += '<li style="color: #ef4444;">✗ No LLM features generated - check LLM feature extractor configuration</li>'

            if stats.get('soft_features_added', 0) > 8:
                html_content += f'<li style="color: #10b981;">✓ Rich feature enhancement ({stats.get("soft_features_added", 0)} total features)</li>'
            elif stats.get('soft_features_added', 0) > 3:
                html_content += f'<li style="color: #f59e0b;">⚠ Moderate feature enhancement ({stats.get("soft_features_added", 0)} features)</li>'
            else:
                html_content += '<li style="color: #ef4444;">✗ Limited feature enhancement - consider more soft feature rules</li>'

            if ml_training_count / stats.get('original_count', 1) > 0.5:
                html_content += '<li style="color: #10b981;">✓ Sufficient ML training data retained (>50%)</li>'
            else:
                html_content += '<li style="color: #ef4444;">✗ Too much data filtered - rules may be too aggressive</li>'

            html_content += """
                    </ul>
                </div>
    
                <div class="section">
                    <h2>LLM Feature Effectiveness Analysis</h2>
                    <p>This analysis shows how LLM-derived features are being used in the training pipeline:</p>
                    <table>
                        <tr>
                            <th>LLM Feature Category</th>
                            <th>Features in Category</th>
                            <th>Average Coverage</th>
                        </tr>
            """

            # Categorize LLM features
            llm_categories = {
                'Risk Scoring': [k for k in llm_features.keys() if 'risk' in k or 'score' in k],
                'Exclusions': [k for k in llm_features.keys() if 'exclusion' in k],
                'Pre-existing': [k for k in llm_features.keys() if 'pre_existing' in k or 'preexisting' in k],
                'Occupational': [k for k in llm_features.keys() if 'occupation' in k or 'work' in k],
                'Fraud Detection': [k for k in llm_features.keys() if 'fraud' in k or 'inconsistency' in k],
                'Temporal': [k for k in llm_features.keys() if 'temporal' in k],
                'Other': [k for k in llm_features.keys() if not any(
                    cat_word in k for cat_word in ['risk', 'score', 'exclusion', 'pre_existing',
                                                    'occupation', 'work', 'fraud', 'inconsistency', 'temporal']
                )]
            }

            for category, features_in_cat in llm_categories.items():
                if features_in_cat:
                    avg_coverage = sum(llm_features[f] for f in features_in_cat) / len(features_in_cat) / ml_training_count * 100
                    html_content += f"""
                        <tr>
                            <td><strong>{category}</strong></td>
                            <td>{len(features_in_cat)}</td>
                            <td>{avg_coverage:.1f}%</td>
                        </tr>
                    """

            html_content += """
                    </table>
                </div>
    
                <div class="section">
                    <h2>Next Steps & Recommendations</h2>
                    <ol>
                        <li><strong>Monitor LLM Feature Impact:</strong> Track how LLM-derived features perform in the trained model using feature importance analysis</li>
                        <li><strong>Validate Rule Triggers:</strong> Review the top-triggered rules to ensure they align with business expectations</li>
                        <li><strong>A/B Test Dynamic Thresholds:</strong> Consider testing the context-aware threshold rules (OR005) against fixed thresholds</li>
                        <li><strong>Review Edge Cases:</strong> Examine claims that were close to triggering LLM-enhanced rules (HR005, HR006, OR004)</li>
                        <li><strong>Optimize Soft Features:</strong> Analyze which soft features provide most value to the ML model</li>
                        <li><strong>Production Monitoring:</strong> Use RuleMonitor to track rule performance in production with actual outcomes</li>
                        <li><strong>Threshold Tuning:</strong> Adjust LLM feature thresholds in rules based on validation results</li>
                        <li><strong>Business Review:</strong> Present automation rates and LLM contributions to stakeholders for feedback</li>
                    </ol>
                </div>
    
                <div class="section">
                    <h2>Technical Configuration</h2>
                    <p><strong>Rulebook Configuration:</strong></p>
                    <ul>
                        <li>Total Rules Defined: {rulebook_stats['total_rules']}</li>
                        <li>Active Rules: {sum(1 for r in self.rulebook.rule_index.values() if r.status.value == 'active')}</li>
                        <li>LLM-Enhanced Rules: 5 (HR005, HR006, OR004, OR005, SF005, SF006)</li>
                        <li>Feature Pipeline: {'LLM features enabled' if self.config.features.use_llm_features else 'LLM features disabled'}</li>
                    </ul>
                </div>
    
                <div style="text-align: center; padding: 20px; color: #6b7280; border-top: 1px solid #e5e7eb; margin-top: 30px;">
                    <p><strong>Related Reports:</strong></p>
                    <p><a href="rulebook_documentation.html">📚 Full Rule Documentation</a> | 
                       <a href="../explainability_reports/index.html">📊 Model Explainability</a> | 
                       <a href="../business_reports/index.html">💼 Business Impact Analysis</a></p>
                    <p style="margin-top: 20px; font-size: 0.9em;">
                        This enhanced rulebook integrates traditional business rules with advanced LLM analysis<br>
                        to provide comprehensive automated decision-making for Australian insurance claims.
                    </p>
                </div>
            </body>
            </html>
            """

            report_path = rulebook_dir / "rulebook_performance.html"
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(html_content)

            logger.info(f"Enhanced rulebook performance report generated: {report_path}")

            # Also generate a JSON summary for programmatic access
            json_summary = {
                'generation_timestamp': datetime.now().isoformat(),
                'statistics': stats,
                'llm_contribution': {
                    'llm_enhanced_decisions': stats.get('llm_enhanced_decisions', 0),
                    'llm_features_added': stats.get('llm_features_added', 0),
                    'llm_contribution_percentage': llm_contribution_pct,
                    'llm_feature_categories': {
                        category: len(features)
                        for category, features in llm_categories.items()
                        if features
                    }
                },
                'automation_metrics': {
                    'automation_rate': automation_rate,
                    'claims_automated': stats.get('hard_rejects', 0) + stats.get('hard_approves', 0),
                    'claims_to_ml': stats.get('ml_training_count', 0),
                    'estimated_time_saved_hours': (stats.get('hard_rejects', 0) + stats.get('hard_approves', 0)) * 15 / 60
                },
                'quality_assessment': {
                    'automation_quality': 'excellent' if automation_rate > 0.3 else 'moderate' if automation_rate > 0.15 else 'needs_improvement',
                    'llm_integration_quality': 'strong' if llm_contribution_pct > 20 else 'moderate' if llm_contribution_pct > 10 else 'weak',
                    'feature_enhancement_quality': 'good' if stats.get('soft_features_added', 0) > 8 else 'moderate' if stats.get('soft_features_added', 0) > 3 else 'limited',
                    'training_data_retention': 'adequate' if ml_training_count / stats.get('original_count', 1) > 0.5 else 'insufficient'
                }
            }

            json_path = rulebook_dir / "rulebook_performance_summary.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(json_summary, f, indent=2, ensure_ascii=False)

            logger.info(f"Rulebook performance summary JSON saved: {json_path}")

        except Exception as e:
            logger.warning(f"Failed to generate enhanced rulebook performance report: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")

    def validate_rulebook_integration(self) -> Dict[str, Any]:
        """
        Validate that rulebook is properly integrated with LLM features

        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'timestamp': datetime.now().isoformat(),
            'overall_status': 'passed',
            'checks': {},
            'warnings': [],
            'errors': []
        }

        try:
            # Check 1: Rulebook initialization
            if not self.rulebook:
                validation_results['errors'].append("Rulebook not initialized")
                validation_results['overall_status'] = 'failed'
            else:
                total_rules = sum(len(rules) for rules in self.rulebook.rules.values())
                validation_results['checks']['rulebook_initialized'] = {
                    'status': 'passed',
                    'total_rules': total_rules
                }

            # Check 2: LLM-enhanced rules present
            llm_enhanced_rules = ['HR005', 'HR006', 'OR004', 'OR005', 'SF005', 'SF006']
            present_llm_rules = []
            missing_llm_rules = []

            for rule_id in llm_enhanced_rules:
                if self.rulebook.get_rule(rule_id):
                    present_llm_rules.append(rule_id)
                else:
                    missing_llm_rules.append(rule_id)

            if missing_llm_rules:
                validation_results['warnings'].append(
                    f"Missing LLM-enhanced rules: {missing_llm_rules}"
                )

            validation_results['checks']['llm_enhanced_rules'] = {
                'status': 'passed' if len(present_llm_rules) > 0 else 'warning',
                'present': present_llm_rules,
                'missing': missing_llm_rules,
                'coverage': len(present_llm_rules) / len(llm_enhanced_rules) * 100
            }

            # Check 3: LLM features configuration
            llm_features_enabled = self.config.features.use_llm_features
            validation_results['checks']['llm_features_config'] = {
                'status': 'passed' if llm_features_enabled else 'warning',
                'enabled': llm_features_enabled
            }

            if not llm_features_enabled:
                validation_results['warnings'].append(
                    "LLM features disabled - LLM-enhanced rules may not work effectively"
                )

            # Check 4: Rule monitor initialization
            validation_results['checks']['rule_monitor'] = {
                'status': 'passed' if self.rule_monitor else 'warning',
                'initialized': bool(self.rule_monitor)
            }

            # Check 5: Feature pipeline compatibility
            if hasattr(self.components['feature_pipeline'], 'extractors'):
                has_llm_extractor = 'llm' in self.components['feature_pipeline'].extractors
                validation_results['checks']['feature_pipeline'] = {
                    'status': 'passed' if has_llm_extractor else 'warning',
                    'has_llm_extractor': has_llm_extractor
                }

                if not has_llm_extractor and llm_features_enabled:
                    validation_results['warnings'].append(
                        "LLM features enabled but LLM extractor not found in pipeline"
                    )

            # Determine overall status
            if validation_results['errors']:
                validation_results['overall_status'] = 'failed'
            elif validation_results['warnings']:
                validation_results['overall_status'] = 'warning'
            else:
                validation_results['overall_status'] = 'passed'

            # Log results
            logger.info("=" * 60)
            logger.info("RULEBOOK INTEGRATION VALIDATION")
            logger.info("=" * 60)
            logger.info(f"Overall Status: {validation_results['overall_status'].upper()}")

            for check_name, check_result in validation_results['checks'].items():
                status_symbol = 'SUCCEED' if check_result['status'] == 'passed' else 'WARNING'
                logger.info(f"{status_symbol} {check_name}: {check_result['status']}")

            if validation_results['warnings']:
                logger.warning("Warnings detected:")
                for warning in validation_results['warnings']:
                    logger.warning(f"  - {warning}")

            if validation_results['errors']:
                logger.error("Errors detected:")
                for error in validation_results['errors']:
                    logger.error(f"  - {error}")

            logger.info("=" * 60)

            return validation_results

        except Exception as e:
            logger.error(f"Rulebook validation failed: {e}")
            validation_results['overall_status'] = 'failed'
            validation_results['errors'].append(f"Validation exception: {str(e)}")
            return validation_results

    def finalize_training_with_mlflow(self, results: Dict[str, Any],
                                      trained_models: Dict[str, Any]) -> Dict[str, Any]:
        """Finalize training with MLflow logging"""

        if self.mlflow_manager is None:
            logger.warning("MLflow manager not initialized - skipping MLflow logging")
            return results

        try:
            from ..utils.mlflow_manager import log_training_run

            training_metadata = results.get('training_metadata', {})
            training_type = training_metadata.get('training_type', 'unknown')
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            run_name = f"{training_type}_{timestamp}"

            logger.info("Logging training results to MLflow...")
            success = log_training_run(
                mlflow_manager=self.mlflow_manager,
                config=self.config,
                results=results,
                models=trained_models,
                run_name=run_name
            )

            if success:
                # FIX: Check if there's an active run before accessing it
                active_run = mlflow.active_run()
                if active_run is not None:
                    results['mlflow_info'] = {
                        'run_id': active_run.info.run_id,
                        'run_name': run_name,
                        'experiment_id': active_run.info.experiment_id,
                        'artifact_uri': active_run.info.artifact_uri,
                        'tracking_uri': mlflow.get_tracking_uri(),
                        'logged_successfully': True
                    }
                    logger.info(f"Training logged to MLflow successfully")
                    logger.info(f"Run ID: {active_run.info.run_id}")
                else:
                    logger.warning("No active MLflow run found after logging")
                    results['mlflow_info'] = {
                        'logged_successfully': True,
                        'warning': 'Run completed but handle not available'
                    }
            else:
                results['mlflow_info'] = {
                    'logged_successfully': False,
                    'error': 'Failed to log training run'
                }

            return results

        except Exception as e:
            logger.error(f"MLflow finalization failed: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            results['mlflow_info'] = {
                'logged_successfully': False,
                'error': str(e)
            }
            return results

    def log_training_step_to_mlflow(self, step_name: str, metrics: Dict[str, float]):
        """
        Log individual training step metrics to MLflow

        Args:
            step_name: Name of the training step
            metrics: Metrics to log
        """
        if self.mlflow_manager is None:
            return

        try:
            # Add step prefix to metrics
            step_metrics = {f"{step_name}_{k}": v for k, v in metrics.items()}
            self.mlflow_manager.log_metrics(step_metrics)
        except Exception as e:
            logger.warning(f"Failed to log step {step_name} to MLflow: {e}")

    def _create_synthetic_demographics(self, test_df):
        """Create synthetic demographics for bias analysis demonstration"""

        # Use Generator instead of global RNG to avoid future warning
        rng = np.random.default_rng(42)  # Use explicit generator instead of global seed
        n_samples = len(test_df)

        demographics = pd.DataFrame(index=test_df.index)

        # Synthetic age groups
        demographics['age_group'] = np.random.choice(
            ['young', 'middle_aged', 'senior'],
            size=n_samples,
            p=[0.3, 0.4, 0.3]
        )

        # Synthetic gender
        demographics['gender'] = np.random.choice(
            ['male', 'female'],
            size=n_samples,
            p=[0.48, 0.52]
        )

        # Synthetic location
        demographics['location'] = np.random.choice(
            ['urban', 'suburban', 'rural'],
            size=n_samples,
            p=[0.5, 0.35, 0.15]
        )

        # Synthetic policy type (if not already in data)
        if 'policy_type' not in test_df.columns:
            demographics['policy_type'] = np.random.choice(
                ['basic', 'premium', 'comprehensive'],
                size=n_samples,
                p=[0.4, 0.4, 0.2]
            )

        logger.info("Created synthetic demographics for bias analysis")
        return demographics

    # Replace Step 9 (Business Reporting) in run_training method:
    def _generate_enhanced_business_reporting(self, category_models: Dict[str, Any],
                                              category_test_data: Dict[str, Dict[str, Any]],
                                              category_explanations: Dict[str, Any] = None) -> Dict[str, Any]:
        """Fixed business reporting with proper directory handling"""

        step_start = time.time()
        logger.info("Step 10/10: Generating enhanced business reports...")

        try:
            # CRITICAL: Ensure business reports directory exists and is properly configured
            business_reports_dir = Path(self.save_dir) / "business_reports"
            business_reports_dir.mkdir(parents=True, exist_ok=True)

            # Update the business analyzer's output directory
            self.category_business_analyzer.base_output_dir = business_reports_dir

            # Verify directory is writable
            test_file = business_reports_dir / "test_write.tmp"
            try:
                test_file.write_text("test")
                test_file.unlink()
            except Exception as e:
                logger.error(f"Business reports directory not writable: {e}")
                return {'error': f'Cannot write to business reports directory: {e}'}

            logger.info(f"Business reports will be saved to: {business_reports_dir}")

            # Prepare demographics data for each category
            enhanced_test_data = {}
            for category_name, test_data in category_test_data.items():
                # Create synthetic demographics for bias analysis
                if 'test_claims_data' in test_data:
                    test_df = test_data['test_claims_data']
                    demographics = self._create_synthetic_demographics(test_df)

                    enhanced_test_data[category_name] = {
                        **test_data,
                        'demographics': demographics
                    }
                else:
                    enhanced_test_data[category_name] = test_data

            # Generate category business reports with proper error handling
            category_business_reports = self.category_business_analyzer.generate_category_business_reports(
                category_models=category_models,
                category_test_data=enhanced_test_data,
                category_explanations=category_explanations or {}
            )

            # Verify reports were actually generated
            if not category_business_reports or 'error' in category_business_reports:
                logger.warning("Category business reports generation failed or returned empty")
                return {
                    'error': 'Business reports generation failed',
                    'details': category_business_reports.get('error', 'Unknown error')
                }

            # Verify files were actually created
            report_files = list(business_reports_dir.rglob("*.html")) + list(business_reports_dir.rglob("*.json"))
            logger.info(f"Business report files created: {len(report_files)}")
            for report_file in report_files:
                logger.info(f"  - {report_file.relative_to(business_reports_dir)}: {report_file.stat().st_size} bytes")

            self.artifacts['category_business_reports'] = category_business_reports
            self.artifacts['business_reports_directory'] = str(business_reports_dir)

            logger.info(f"Enhanced business reports generated successfully")
            return category_business_reports

        except Exception as e:
            logger.error(f"Enhanced business reporting failed: {e}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            return {'error': str(e)}
        finally:
            self.performance_tracker.log_training_step('business_reporting', time.time() - step_start)

    def _create_dummy_business_reporter(self):
        """Create dummy business reporter for fallback"""

        class DummyBusinessReporter:
            def generate_comprehensive_business_report(self, **kwargs):
                return {
                    'error': 'Business reporting module not available',
                    'business_metrics': {},
                    'roi_analysis': {'roi_metrics': {}},
                    'recommendations': []
                }

        return DummyBusinessReporter()

    def _analyze_category_feasibility(self, processed_data: pd.DataFrame, category_column: str, min_samples: int = 10):
        """Enhanced category feasibility analysis with better validation"""

        logger.info(f"Analyzing category feasibility for: {category_column}")

        if category_column not in processed_data.columns:
            raise ValueError(f"Category column '{category_column}' not found")

        categories = processed_data[category_column].dropna().unique()
        feasible_categories = []
        problematic_categories = []

        for category in categories:
            cat_data = processed_data[processed_data[category_column] == category]

            if 'target' not in cat_data.columns:
                problematic_categories.append({
                    'category': category,
                    'issue': 'no_target_column',
                    'samples': len(cat_data)
                })
                continue

            target_counts = cat_data['target'].value_counts()
            unique_classes = len(target_counts)
            min_class_count = target_counts.min() if len(target_counts) > 0 else 0
            total_samples = len(cat_data)

            # ENHANCED VALIDATION CRITERIA
            min_samples_per_class = max(min_samples, 15)  # Increased minimum
            min_total_samples = min_samples_per_class * 3  # At least 3x minimum per class

            # FIXED: Define min_balance_ratio BEFORE the if statement
            min_balance_ratio = 0.1  # At least 10% minority class

            # Calculate class balance ratio
            if unique_classes >= 2:
                class_balance_ratio = target_counts.min() / target_counts.max()
            else:
                class_balance_ratio = 0

            # Check all criteria
            criteria_passed = []
            if unique_classes >= 2:
                criteria_passed.append("has_both_classes")
            if min_class_count >= min_samples_per_class:
                criteria_passed.append("sufficient_minority_samples")
            if total_samples >= min_total_samples:
                criteria_passed.append("sufficient_total_samples")
            if class_balance_ratio >= min_balance_ratio:
                criteria_passed.append("acceptable_class_balance")

            if len(criteria_passed) == 4:  # All criteria must pass
                feasible_categories.append({
                    'category': category,
                    'total_samples': total_samples,
                    'class_distribution': dict(target_counts),
                    'min_class_size': min_class_count,
                    'class_balance_ratio': class_balance_ratio,
                    'criteria_passed': criteria_passed
                })
            else:
                # Determine primary issue
                if unique_classes < 2:
                    issue = 'single_class_only'
                elif min_class_count < min_samples_per_class:
                    issue = 'insufficient_minority_samples'
                elif total_samples < min_total_samples:
                    issue = 'insufficient_total_samples'
                elif class_balance_ratio < min_balance_ratio:
                    issue = 'severe_class_imbalance'
                else:
                    issue = 'multiple_criteria_failed'

                problematic_categories.append({
                    'category': category,
                    'total_samples': total_samples,
                    'unique_classes': unique_classes,
                    'min_class_size': min_class_count,
                    'class_balance_ratio': class_balance_ratio,
                    'issue': issue,
                    'criteria_passed': criteria_passed
                })

        logger.info(f"Enhanced category analysis results:")
        logger.info(f"  Feasible categories: {len(feasible_categories)}")
        logger.info(f"  Problematic categories: {len(problematic_categories)}")

        for cat in feasible_categories:
            logger.info(f"    {cat['category']}: {cat['total_samples']} samples, "
                        f"balance ratio: {cat['class_balance_ratio']:.3f}")

        for cat in problematic_categories:
            logger.warning(f"    {cat['category']}: {cat.get('total_samples', 0)} samples, "
                           f"issue: {cat['issue']}")

        return feasible_categories, problematic_categories

    def run_training(self, by_category: bool = False, category_column: str = 'primarynatureofclaim') -> Dict[str, Any]:
        """Run comprehensive training pipeline with optional category-based training support"""

        warnings.filterwarnings('ignore',
                                message=' does not have valid feature names, but LGBMClassifier was fitted with feature names')

        pipeline_start = time.time()

        # Validate rulebook integration before starting
        logger.info("Validating rulebook integration...")
        validation_results = self.validate_rulebook_integration()

        if validation_results['overall_status'] == 'failed':
            logger.error("Rulebook validation failed - training may not work correctly")
            logger.error("Please review the validation errors above")

        if by_category:
            logger.info("=== STARTING CATEGORY-BASED TRAINING PIPELINE ===")
            logger.info(f"Training by category: {category_column}")
        else:
            logger.info("=== STARTING WHOLE DATASET TRAINING PIPELINE ===")

        try:
            # Step 1: Data Loading (same as before)
            step_start = time.time()
            logger.info("Step 1/10: Loading raw data...")
            raw_data = self.components['data_loader'].load_all_data()
            total_raw_records = sum(len(df) for df in raw_data.values())
            logger.info(f"Raw data loaded: {total_raw_records:,} total records across {len(raw_data)} datasets")
            self.performance_tracker.log_training_step(
                'data_loading', time.time() - step_start,
                {'datasets': list(raw_data.keys()), 'total_raw_records': total_raw_records}
            )

            # Step 2: Data Processing with enhanced category validation
            step_start = time.time()
            if by_category:
                logger.info("Step 2/10: Processing and validating data by category...")
                processed_data = self.components['data_processor'].process_full_pipeline(raw_data)
                # Apply rules to enhance and filter data
                processed_data = self._apply_rules_before_ml(processed_data)

                # ENHANCED category feasibility analysis
                feasible, problematic = self._analyze_category_feasibility(
                    processed_data, category_column, min_samples=15  # Increased from 10
                )

                if len(feasible) == 0:
                    logger.error("No categories meet the enhanced feasibility criteria!")
                    logger.error("Enhanced criteria require:")
                    logger.error("  - At least 15 samples per class (increased from 10)")
                    logger.error("  - At least 45 total samples per category")
                    logger.error("  - Minority class must be at least 10% of majority class")
                    logger.error("Falling back to whole dataset training...")
                    by_category = False
                    processed_datasets = {'whole_dataset': processed_data}
                else:
                    logger.info(f"Proceeding with {len(feasible)} feasible categories")
                    processed_datasets = {'whole_dataset': processed_data}

                    for cat_info in feasible:
                        category_name = cat_info['category']
                        category_data = processed_data[processed_data[category_column] == category_name].copy()

                        # Final validation with the enhanced criteria
                        if self._validate_category_data(category_data, category_name):
                            processed_datasets[f'category_{category_name}'] = category_data
                            logger.info(f"Added dataset for category '{category_name}': "
                                        f"{len(category_data):,} claims, "
                                        f"balance ratio: {cat_info['class_balance_ratio']:.3f}")
                        else:
                            logger.warning(f" Category '{category_name}' failed enhanced validation")

                    # Log problematic categories with specific reasons
                    if problematic:
                        logger.warning(f"Categories excluded due to insufficient data quality:")
                        for cat in problematic:
                            logger.warning(f"  - {cat['category']}: {cat['issue']} "
                                           f"({cat.get('total_samples', 0)} samples)")
            else:
                logger.info("Step 2/10: Processing whole dataset...")
                processed_data = self.components['data_processor'].process_full_pipeline(raw_data)
                # Apply rules to enhance and filter data
                processed_data = self._apply_rules_before_ml(processed_data)
                processed_datasets = {'whole_dataset': processed_data}

            self.performance_tracker.log_training_step(
                'data_processing_with_enhanced_validation', time.time() - step_start,
                {'datasets_processed': len(processed_datasets), 'by_category': by_category}
            )

            # SINGLE RESULTS TRACKING - no more duplicate processing
            all_results = {}
            trained_models = {}
            skipped_datasets = []
            category_training_data = {}

            # Update all output directories to use the same base
            self.category_explainability_manager.base_output_dir = self.save_dir / "explainability_reports"
            self.category_business_analyzer.base_output_dir = self.save_dir / "business_reports"
            self.category_explainability_manager.base_output_dir.mkdir(parents=True, exist_ok=True)
            self.category_business_analyzer.base_output_dir.mkdir(parents=True, exist_ok=True)

            logger.info(f"All outputs will be saved to: {self.save_dir}")

            # Step 3-7: Train models for each dataset
            for dataset_name, dataset in processed_datasets.items():
                logger.info("=" * 60)
                logger.info(f"TRAINING MODEL FOR: {dataset_name.upper()}")
                logger.info("=" * 60)

                # Validation before training
                if not self._final_pre_training_validation(dataset, dataset_name):
                    skipped_datasets.append({
                        'name': dataset_name,
                        'reason': 'final_validation_failed',
                        'size': len(dataset)
                    })
                    continue

                # Step 3: Data Splitting
                step_start = time.time()
                logger.info(f"Step 3/10: Splitting data for {dataset_name}...")

                try:
                    train_df, val_df, test_df = self.components['data_splitter'].split_data_with_validation(dataset)

                    if not self._validate_splits(train_df, val_df, test_df, dataset_name):
                        skipped_datasets.append({
                            'name': dataset_name,
                            'reason': 'invalid_splits',
                            'train_size': len(train_df),
                            'test_size': len(test_df)
                        })
                        continue

                    # Store test data for later use
                    setattr(self, f'_test_df_{dataset_name}', test_df.copy())
                    if val_df is not None:
                        setattr(self, f'_val_df_{dataset_name}', val_df.copy())

                except Exception as e:
                    logger.error(f"Data splitting failed for {dataset_name}: {e}")
                    skipped_datasets.append({
                        'name': dataset_name,
                        'reason': 'splitting_error',
                        'error': str(e)
                    })
                    continue

                self.performance_tracker.log_training_step(
                    f'claim_level_splitting_{dataset_name}',
                    time.time() - step_start,
                    {
                        'train_claims': len(train_df),
                        'val_claims': len(val_df),
                        'test_claims': len(test_df),
                        'no_claim_leakage': True
                    }
                )

                # Step 4: Feature Engineering
                step_start = time.time()
                logger.info(f"Step 4/10: Feature engineering for {dataset_name}...")

                try:
                    X_train, X_val, X_test = self._extract_features_fixed(train_df, val_df, test_df)

                    if X_train.empty or X_test.empty:
                        logger.error(f"Feature extraction produced empty features for {dataset_name}")
                        skipped_datasets.append({
                            'name': dataset_name,
                            'reason': 'empty_features',
                            'X_train_shape': X_train.shape,
                            'X_test_shape': X_test.shape
                        })
                        continue

                except Exception as e:
                    logger.error(f"Feature extraction failed for {dataset_name}: {e}")
                    skipped_datasets.append({
                        'name': dataset_name,
                        'reason': 'feature_extraction_error',
                        'error': str(e)
                    })
                    continue

                # Log feature extraction results
                feature_names_by_type = self.components['feature_pipeline'].get_feature_names_by_type()
                logger.info(f"Feature extraction for {dataset_name}: {len(X_train.columns)} features")
                for ftype, fnames in feature_names_by_type.items():
                    logger.info(f"  {ftype}: {len(fnames)} features")

                self.performance_tracker.log_training_step(
                    f'feature_engineering_{dataset_name}',
                    time.time() - step_start,
                    {'dataset_name': dataset_name, 'total_features': len(X_train.columns)}
                )

                # Step 5: Class Imbalance Handling
                step_start = time.time()
                logger.info(f"Step 5/10: Handling class imbalance for {dataset_name}...")

                try:
                    X_train_balanced, y_train_balanced = self._handle_imbalance_comprehensive(X_train,
                                                                                              train_df['target'])

                    # Store balanced training data for explainability
                    category_training_data[dataset_name] = {
                        'X_train_balanced': X_train_balanced,
                        'y_train_balanced': y_train_balanced,
                        'X_test': X_test,
                        'y_test': test_df['target']
                    }

                    # Final validation
                    final_class_check = pd.Series(y_train_balanced).value_counts()
                    if len(final_class_check) < 2:
                        logger.error(f"After imbalance handling, {dataset_name} has only one class")
                        skipped_datasets.append({
                            'name': dataset_name,
                            'reason': 'single_class_after_balancing',
                            'classes': list(final_class_check.index)
                        })
                        continue

                except Exception as e:
                    logger.error(f"Imbalance handling failed for {dataset_name}: {e}")
                    skipped_datasets.append({
                        'name': dataset_name,
                        'reason': 'imbalance_handling_error',
                        'error': str(e)
                    })
                    continue

                self.performance_tracker.log_training_step(
                    f'imbalance_handling_{dataset_name}',
                    time.time() - step_start,
                    {
                        'dataset_name': dataset_name,
                        'original_size': len(X_train),
                        'balanced_size': len(X_train_balanced)
                    }
                )

                # Step 6: Model Training
                step_start = time.time()
                logger.info(f"Step 6/10: Training models for {dataset_name}...")

                try:
                    model_results = self._train_models(
                        X_train_balanced, y_train_balanced, X_val, val_df['target'], dataset_name
                    )
                    trained_models[dataset_name] = model_results['final_model']

                except Exception as e:
                    logger.error(f"Model training failed for {dataset_name}: {e}")
                    skipped_datasets.append({
                        'name': dataset_name,
                        'reason': 'model_training_error',
                        'error': str(e)
                    })
                    continue

                self.performance_tracker.log_training_step(
                    f'model_training_{dataset_name}',
                    time.time() - step_start,
                    {'dataset_name': dataset_name}
                )

                # Step 7: Final Evaluation
                step_start = time.time()
                logger.info(f"Step 7/10: Final evaluation for {dataset_name}...")
                final_metrics = self._evaluate_comprehensive(X_test, test_df['target'])
                self.performance_tracker.log_training_step(
                    f'final_evaluation_{dataset_name}',
                    time.time() - step_start
                )

                # Step 8: Individual Explainability Analysis
                step_start = time.time()
                logger.info(f"Step 8/10: Generating explainability analysis for {dataset_name}...")

                try:
                    # Create category-specific explainability directory
                    explainability_dir = self.save_dir / "explainability_reports" / dataset_name
                    explainability_dir.mkdir(parents=True, exist_ok=True)

                    # Initialize explainability module for this category
                    from ..modules.explainability_module import ExplainabilityModule
                    explainer = ExplainabilityModule(self.config, explainability_dir)

                    # Inject rule filtering stats if available
                    if hasattr(self, 'rule_filtering_stats'):
                        explainer.rule_filtering_stats = self.rule_filtering_stats

                    # Generate explanations using stored training data
                    explanations = explainer.generate_comprehensive_explanations(
                        model=trained_models[dataset_name],
                        X_train=X_train_balanced,
                        X_test=X_test,
                        y_test=test_df['target'],
                        feature_names_by_type=feature_names_by_type
                    )

                    # Store explanations with dataset-specific key
                    self.artifacts[f'explanations_{dataset_name}'] = explanations

                    logger.info(f"Explainability analysis completed for {dataset_name}")

                except Exception as e:
                    logger.warning(f"Explainability analysis failed for {dataset_name}: {e}")
                    self.artifacts[f'explanations_{dataset_name}'] = {'error': str(e)}

                self.performance_tracker.log_training_step(
                    f'explainability_{dataset_name}',
                    time.time() - step_start
                )

                # Store results for this dataset
                all_results[dataset_name] = {
                    'model_results': model_results if isinstance(model_results, dict) else {
                        'error': 'Invalid model results'},
                    'final_evaluation': final_metrics if isinstance(final_metrics, dict) else {
                        'error': 'Invalid final metrics'},
                    'data_summary': {
                        'train_size': len(train_df),
                        'val_size': len(val_df) if val_df is not None else 0,
                        'test_size': len(test_df),
                        'feature_count': len(X_train.columns),
                        'train_class_distribution': train_df['target'].value_counts().to_dict(),
                        'test_class_distribution': test_df['target'].value_counts().to_dict(),
                    },
                    'feature_analysis': {
                        'total_features': len(X_train.columns),
                        'feature_names_by_type': feature_names_by_type if isinstance(feature_names_by_type,
                                                                                     dict) else {}
                    },
                    'imbalance_handling': {
                        'original_analysis': self.artifacts.get('imbalance_analysis', {}) if isinstance(
                            self.artifacts.get('imbalance_analysis', {}), dict) else {},
                        'post_resampling_analysis': self.artifacts.get('post_resampling_analysis', {}) if isinstance(
                            self.artifacts.get('post_resampling_analysis', {}), dict) else {}
                    }
                }

                logger.info(
                    f"Training completed for {dataset_name}: Accuracy = {final_metrics.get('accuracy', 0) if isinstance(final_metrics, dict) else 'N/A'}")

            # Check if any models were trained
            if not trained_models:
                raise RuntimeError("No models were successfully trained. All datasets failed validation.")

            # Log skipped datasets
            if skipped_datasets:
                logger.warning(f"Training summary: {len(skipped_datasets)} datasets were skipped")
                for skipped in skipped_datasets:
                    logger.warning(f"  - {skipped['name']}: {skipped['reason']}")
                all_results['skipped_datasets'] = skipped_datasets

            # Step 9: Category-wide Explainability Analysis
            if len(trained_models) > 1:
                step_start = time.time()
                logger.info("Step 9/10: Generating comprehensive explainability analysis...")

                try:
                    category_datasets = {}
                    for dataset_name in trained_models.keys():
                        if dataset_name in category_training_data:
                            training_data = category_training_data[dataset_name]
                            test_df = getattr(self, f'_test_df_{dataset_name}', None)

                            if test_df is not None:
                                category_datasets[dataset_name] = {
                                    'X_train': training_data['X_train_balanced'],
                                    'X_test': training_data['X_test'],
                                    'y_test': training_data['y_test'],
                                    'test_claims_data': test_df
                                }

                    if category_datasets:
                        category_explanations = self.category_explainability_manager.generate_category_explanations(
                            category_models=trained_models,
                            category_datasets=category_datasets,
                            feature_names_by_type=self.components['feature_pipeline'].get_feature_names_by_type(),
                            rule_filtering_stats=self.rule_filtering_stats
                        )

                        all_results['category_explanations'] = category_explanations
                        logger.info(f"Comprehensive explanations generated for {len(category_explanations)} categories")

                except Exception as e:
                    logger.warning(f"Comprehensive explainability analysis failed: {e}")
                    all_results['category_explanations'] = {'error': str(e)}

                self.performance_tracker.log_training_step('comprehensive_explainability', time.time() - step_start)

            # Step 10: SINGLE Enhanced Business Reporting
            step_start = time.time()
            logger.info("Step 10/10: Generating comprehensive business reports...")

            try:
                # Prepare test data for business analysis
                category_test_data = {}
                for dataset_name in trained_models.keys():
                    if dataset_name in category_training_data:
                        training_data = category_training_data[dataset_name]
                        test_df = getattr(self, f'_test_df_{dataset_name}', None)

                        if test_df is not None:
                            category_test_data[dataset_name] = {
                                'X_test': training_data['X_test'],
                                'y_test': training_data['y_test'],
                                'test_claims_data': test_df
                            }

                # Generate business reports using the fixed method
                business_reports = self._generate_enhanced_business_reporting(
                    category_models=trained_models,
                    category_test_data=category_test_data,
                    category_explanations=all_results.get('category_explanations', {})
                )

                all_results['business_reports'] = business_reports

            except Exception as e:
                logger.warning(f"Business reporting failed: {e}")
                all_results['business_reports'] = {'error': str(e)}

            self.performance_tracker.log_training_step('business_reporting', time.time() - step_start)

            # Save artifacts ONCE using the established directory
            self._save_artifacts(trained_models, by_category, category_column, self.save_dir)

            # Compile SINGLE final results
            total_time = time.time() - pipeline_start

            all_results.update({
                'training_metadata': {
                    'training_type': 'category_based' if by_category else 'whole_dataset',
                    'category_column': category_column if by_category else None,
                    'categories_trained': list(trained_models.keys()),
                    'categories_skipped': len(skipped_datasets),
                    'total_training_time': total_time,
                    'models_created': len(trained_models)
                },
                'performance_tracking': self.performance_tracker.get_performance_summary(),
                'artifacts': {
                    **self.artifacts,
                    'save_directory': str(self.save_dir),
                    'single_output_location': True  # Flag to indicate consolidated output
                }
            })

            # Add individual model results
            for dataset_name, model in trained_models.items():
                if hasattr(self, f'_test_df_{dataset_name}'):
                    test_df = getattr(self, f'_test_df_{dataset_name}')
                    training_data = category_training_data.get(dataset_name, {})

                    if training_data:
                        # Get final evaluation for this model
                        try:
                            original_model = getattr(self, 'model', None)
                            self.model = model  # Temporarily set for evaluation
                            final_metrics = self._evaluate_comprehensive(
                                training_data['X_test'],
                                training_data['y_test']
                            )
                            if original_model:
                                self.model = original_model

                            all_results[dataset_name] = {
                                'final_evaluation': final_metrics,
                                'data_summary': {
                                    'test_size': len(test_df),
                                    'test_class_distribution': test_df[
                                        'target'].value_counts().to_dict() if 'target' in test_df.columns else {}
                                }
                            }
                        except Exception as e:
                            logger.warning(f"Final evaluation failed for {dataset_name}: {e}")
                            all_results[dataset_name] = {'error': f'Evaluation failed: {e}'}

            # Step 11: Generate Rulebook Report
            self._generate_rulebook_report(self.save_dir)
            self._generate_rulebook_performance_report(self.save_dir)

            # === MLflow Finalization Section (ADD THIS BEFORE FINAL RETURN) ===
            try:
                # Finalize with MLflow integration
                logger.info("Finalizing training with MLflow logging...")
                enhanced_results = self.finalize_training_with_mlflow(all_results, trained_models)

                # Create model comparison if multiple models
                if self.mlflow_manager and len(trained_models) > 1:
                    model_comparison_metrics = {}
                    for dataset_name, results in enhanced_results.items():
                        if isinstance(results, dict) and 'final_evaluation' in results:
                            model_comparison_metrics[dataset_name] = results['final_evaluation']

                    if model_comparison_metrics:
                        self.mlflow_manager.create_model_comparison_chart(model_comparison_metrics)

                # Log category summary for category-based training
                if self.mlflow_manager and by_category and len(enhanced_results) > 1:
                    self.mlflow_manager.log_category_summary(enhanced_results)

                logger.info("MLflow logging completed successfully")

            except Exception as e:
                logger.warning(f"MLflow finalization failed: {e}")
                # Continue without MLflow enhancements
                enhanced_results = all_results

            logger.info(f"=== TRAINING PIPELINE COMPLETED IN {total_time:.1f}s ===")
            logger.info(f"All outputs saved to: {self.save_dir}")

            return enhanced_results

        except Exception as e:
            logger.error(f"Training pipeline failed: {e}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise

    def _validate_category_data(self, category_data: pd.DataFrame, category_name: str) -> bool:
        """Enhanced category data validation with stricter criteria"""
        if len(category_data) == 0:
            logger.warning(f"Category {category_name} has no data")
            return False

        if 'target' not in category_data.columns:
            logger.warning(f"Category {category_name} missing target column")
            return False

        target_counts = category_data['target'].value_counts()
        if len(target_counts) < 2:
            logger.warning(f"Category {category_name} has only one class: {list(target_counts.index)}")
            return False

        min_class_count = target_counts.min()
        if min_class_count < 15:  # Increased from 5
            logger.warning(f"Category {category_name} has insufficient minority class samples: {min_class_count}")
            return False

        # Check class balance
        class_balance_ratio = min_class_count / target_counts.max()
        if class_balance_ratio < 0.1:  # At least 10% minority class
            logger.warning(f"Category {category_name} has severe class imbalance: {class_balance_ratio:.3f}")
            return False

        # Check total sample size
        if len(category_data) < 45:  # At least 45 total samples (15 * 3)
            logger.warning(f"Category {category_name} has insufficient total samples: {len(category_data)}")
            return False

        return True

    def _final_pre_training_validation(self, dataset: pd.DataFrame, dataset_name: str) -> bool:
        """Final validation before training starts"""
        if len(dataset) < 10:
            logger.error(f"Dataset {dataset_name} too small ({len(dataset)} samples)")
            return False

        if 'target' not in dataset.columns:
            logger.error(f"Dataset {dataset_name} missing target column")
            return False

        target_check = dataset['target'].value_counts()
        if len(target_check) < 2:
            logger.error(f"Dataset {dataset_name} has only one class ({list(target_check.index)})")
            return False

        min_class_count = target_check.min()
        if min_class_count < 3:
            logger.error(f"Dataset {dataset_name} insufficient minority class ({min_class_count})")
            return False

        return True

    def _validate_splits(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame,
                         dataset_name: str) -> bool:
        """Validate data splits"""
        if len(train_df) == 0 or len(test_df) == 0:
            logger.error(f"Empty splits for {dataset_name}: train={len(train_df)}, test={len(test_df)}")
            return False

        # Check training set has both classes
        train_target_check = train_df['target'].value_counts()
        if len(train_target_check) < 2:
            logger.error(f"Training split for {dataset_name} has only one class: {list(train_target_check.index)}")
            return False

        # Validate no claim leakage
        if 'claimnumber' in train_df.columns:
            train_claims = set(train_df['claimnumber'])
            test_claims = set(test_df['claimnumber'])
            val_claims = set(val_df['claimnumber']) if val_df is not None and 'claimnumber' in val_df.columns else set()

            overlap = len(train_claims & test_claims) + len(train_claims & val_claims) + len(test_claims & val_claims)
            if overlap > 0:
                logger.error(f"Claim leakage detected in {dataset_name}: {overlap} overlapping claims")
                return False

        return True

    def _save_artifacts(self, trained_models: Dict[str, Any], by_category: bool,
                                 category_column: str = None, save_dir: Path = None):
        """Enhanced artifact saving for category-based training with consistent directory management"""

        # Use the provided save_dir or get it from the explainability manager
        if save_dir is None:
            save_dir = self.category_explainability_manager.base_output_dir.parent

        # Ensure we're working with a Path object
        save_dir = Path(save_dir)

        logger.info("=" * 60)
        logger.info("STARTING ENHANCED ARTIFACT SAVING")
        if by_category:
            logger.info(f"Saving {len(trained_models)} models (whole dataset + categories)")
        logger.info(f"Using directory: {save_dir}")
        logger.info("=" * 60)

        # Ensure directory exists
        try:
            save_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Confirmed save directory exists: {save_dir}")
        except Exception as e:
            logger.error(f"Cannot create save directory: {e}")
            return

        # Initialize save status tracking
        save_status = {
            'feature_tracking_saved': False,
            'feature_pipeline_saved': False,
            'models_saved': {},
            'test_data_saved': {},
            'training_metadata_saved': False,
            'explainability_reports_saved': False,
            'business_reports_saved': False,
            'errors': []
        }

        # Step 1: Save shared feature tracking (most critical for all models)
        logger.info("Step 1: Saving shared feature tracking...")
        try:
            self.components['feature_pipeline'].save_feature_tracking(save_dir)
            save_status['feature_tracking_saved'] = True
            logger.info("Feature tracking saved successfully")
        except Exception as e:
            save_status['errors'].append(f"Feature tracking error: {e}")
            logger.error(f"Feature tracking save error: {e}")

        # Step 2: Save shared feature pipeline
        logger.info("Step 2: Saving shared feature pipeline...")
        try:
            pipeline_success = self._save_feature_pipeline_with_fallback(save_dir)
            save_status['feature_pipeline_saved'] = pipeline_success
            if pipeline_success:
                logger.info("Feature pipeline saved successfully")
            else:
                logger.warning("Feature pipeline save had issues")
        except Exception as e:
            save_status['errors'].append(f"Feature pipeline error: {e}")
            logger.error(f"Feature pipeline save error: {e}")

        # Step 3: Save all trained models
        logger.info(f"Step 3: Saving {len(trained_models)} trained models...")
        for dataset_name, model in trained_models.items():
            try:
                # Determine model-specific directory structure
                if by_category and len(trained_models) > 1:
                    # For category training, create subdirectories for each model
                    if dataset_name == 'whole_dataset':
                        model_dir = save_dir / "whole_dataset_model"
                    else:
                        category_name = dataset_name.replace('category_', '')
                        model_dir = save_dir / f"category_models" / category_name
                    model_dir.mkdir(parents=True, exist_ok=True)
                else:
                    # Single model - use main directory
                    model_dir = save_dir

                # Temporarily set the model for saving compatibility
                original_model = getattr(self, 'model', None)
                self.model = model

                # Save the model
                model_success = self._save_model_with_fallback(model_dir)
                save_status['models_saved'][dataset_name] = {
                    'success': model_success,
                    'directory': str(model_dir),
                    'size_bytes': self._get_model_file_size(model_dir) if model_success else 0
                }

                if model_success:
                    logger.info(f"Model saved for {dataset_name} in {model_dir}")
                else:
                    logger.warning(f"Model save failed for {dataset_name}")

                # Restore original model reference
                if original_model:
                    self.model = original_model

            except Exception as e:
                save_status['errors'].append(f"Model save error for {dataset_name}: {e}")
                save_status['models_saved'][dataset_name] = {
                    'success': False,
                    'error': str(e)
                }
                logger.error(f"Failed to save model for {dataset_name}: {e}")

        # Step 4: Save test data for each dataset
        logger.info("Step 4: Saving test data for reproducible testing...")
        for dataset_name in trained_models.keys():
            try:
                # Get test data if available
                test_df_attr = f'_test_df_{dataset_name}'
                if hasattr(self, test_df_attr):
                    test_df = getattr(self, test_df_attr)

                    # Determine test data directory
                    if by_category and len(trained_models) > 1:
                        if dataset_name == 'whole_dataset':
                            test_data_dir = save_dir / "whole_dataset_model"
                        else:
                            category_name = dataset_name.replace('category_', '')
                            test_data_dir = save_dir / f"category_models" / category_name
                    else:
                        test_data_dir = save_dir

                    test_data_success = self._save_test_data_for_dataset(test_df, test_data_dir, dataset_name)
                    save_status['test_data_saved'][dataset_name] = {
                        'success': test_data_success,
                        'directory': str(test_data_dir),
                        'sample_count': len(test_df) if test_data_success else 0
                    }

                    if test_data_success:
                        logger.info(f"Test data saved for {dataset_name}")
                else:
                    logger.warning(f"No test data found for {dataset_name}")
                    save_status['test_data_saved'][dataset_name] = {
                        'success': False,
                        'reason': 'test_data_not_found'
                    }

            except Exception as e:
                save_status['errors'].append(f"Test data save error for {dataset_name}: {e}")
                save_status['test_data_saved'][dataset_name] = {
                    'success': False,
                    'error': str(e)
                }
                logger.error(f"Failed to save test data for {dataset_name}: {e}")

        # Step 5: Verify and consolidate explainability reports
        logger.info("Step 5: Consolidating explainability reports...")
        try:
            explainability_dir = save_dir / "explainability_reports"
            if explainability_dir.exists():
                report_files = list(explainability_dir.rglob("*.html")) + list(explainability_dir.rglob("*.png"))
                save_status['explainability_reports_saved'] = len(report_files) > 0

                if save_status['explainability_reports_saved']:
                    logger.info(
                        f"Explainability reports consolidated: {len(report_files)} files in {explainability_dir}")

                    # Generate master index for explainability reports
                    self._generate_explainability_index(explainability_dir, trained_models.keys())
                else:
                    logger.warning("No explainability report files found")
            else:
                save_status['explainability_reports_saved'] = False
                logger.warning("Explainability reports directory not found")

        except Exception as e:
            save_status['errors'].append(f"Explainability reports consolidation error: {e}")
            logger.error(f"Explainability reports consolidation failed: {e}")

        # Step 6: Verify and consolidate business reports
        logger.info("Step 6: Consolidating business reports...")
        try:
            business_dir = save_dir / "business_reports"
            if business_dir.exists():
                report_files = list(business_dir.rglob("*.html")) + list(business_dir.rglob("*.json"))
                save_status['business_reports_saved'] = len(report_files) > 0

                if save_status['business_reports_saved']:
                    logger.info(f"Business reports consolidated: {len(report_files)} files in {business_dir}")

                    # Generate master index for business reports
                    self._generate_business_reports_index(business_dir, trained_models.keys())
                else:
                    logger.warning("No business report files found")
            else:
                save_status['business_reports_saved'] = False
                logger.warning("Business reports directory not found")

        except Exception as e:
            save_status['errors'].append(f"Business reports consolidation error: {e}")
            logger.error(f"Business reports consolidation failed: {e}")

        # Step 7: Save comprehensive training metadata
        logger.info("Step 7: Saving comprehensive training metadata...")
        try:
            metadata_success = self._save_comprehensive_training_metadata(
                save_dir, save_status, by_category, category_column, trained_models
            )
            save_status['training_metadata_saved'] = metadata_success

            if metadata_success:
                logger.info("Comprehensive training metadata saved")
            else:
                logger.warning("Training metadata save had issues")

        except Exception as e:
            save_status['errors'].append(f"Training metadata error: {e}")
            logger.error(f"Training metadata save failed: {e}")

        # Step 8: Generate master navigation index
        logger.info("Step 8: Generating master navigation index...")
        try:
            self._generate_master_index(save_dir, trained_models.keys(), by_category, save_status)
            logger.info("Master navigation index generated")
        except Exception as e:
            save_status['errors'].append(f"Master index generation error: {e}")
            logger.error(f"Master index generation failed: {e}")

        # Final assessment and reporting
        models_saved_count = sum(1 for status in save_status['models_saved'].values()
                                 if status.get('success', False))
        test_data_saved_count = sum(1 for status in save_status['test_data_saved'].values()
                                    if status.get('success', False))

        critical_success = (
                save_status['feature_tracking_saved'] and
                models_saved_count > 0 and
                save_status['training_metadata_saved']
        )

        # Log comprehensive summary
        logger.info("=" * 60)
        logger.info("ARTIFACT SAVING SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Directory: {save_dir}")
        logger.info(f"Models saved: {models_saved_count}/{len(trained_models)}")
        logger.info(f"Test data saved: {test_data_saved_count}/{len(trained_models)}")
        logger.info(f"Feature tracking: {'SUCCESS' if save_status['feature_tracking_saved'] else 'FAILED'}")
        logger.info(f"Feature pipeline: {'SUCCESS' if save_status['feature_pipeline_saved'] else 'FAILED'}")
        logger.info(f"Explainability reports: {'SUCCESS' if save_status['explainability_reports_saved'] else 'FAILED'}")
        logger.info(f"Business reports: {'SUCCESS' if save_status['business_reports_saved'] else 'FAILED'}")
        logger.info(f"Training metadata: {'SUCCESS' if save_status['training_metadata_saved'] else 'FAILED'}")
        logger.info(f"Critical artifacts: {'SUCCESS' if critical_success else 'FAILED'}")

        if save_status['errors']:
            logger.warning(f"Errors encountered: {len(save_status['errors'])}")
            for error in save_status['errors'][:5]:  # Show first 5 errors
                logger.warning(f"  - {error}")

        logger.info("=" * 60)

        # Update artifacts with comprehensive information
        self.artifacts.update({
            'save_directory': str(save_dir),
            'save_status': save_status,
            'single_output_location': True,
            'directory_structure': self._generate_directory_structure_summary(save_dir),
            'critical_success': critical_success
        })

    def _generate_rulebook_report(self, save_dir: Path):
        """
        Generate comprehensive rulebook usage report

        Args:
            save_dir: Directory to save report
        """
        try:
            rulebook_dir = save_dir / "rulebook_reports"
            rulebook_dir.mkdir(parents=True, exist_ok=True)

            # Export rules documentation
            self.rulebook.generate_documentation(
                str(rulebook_dir / "rulebook_documentation.html")
            )

            # Export rule statistics
            stats = self.rulebook.get_statistics()

            # Create summary report
            html_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <meta charset="UTF-8">
                <title>Rulebook Training Report</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 20px; }}
                    .summary {{ background: #f0f9ff; padding: 20px; border-radius: 8px; margin: 20px 0; }}
                    .metric {{ display: inline-block; margin: 15px; text-align: center; }}
                    .metric-value {{ font-size: 2em; font-weight: bold; color: #007bff; }}
                    table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                    th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
                    th {{ background: #007bff; color: white; }}
                </style>
            </head>
            <body>
                <h1>Rulebook Integration Report</h1>
                <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

                <div class="summary">
                    <h2>Rule Filtering Statistics</h2>
                    <div class="metric">
                        <div class="metric-value">{self.rule_filtering_stats.get('original_count', 0):,}</div>
                        <div>Original Claims</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">{self.rule_filtering_stats.get('hard_rejects', 0):,}</div>
                        <div>Hard Rejects</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">{self.rule_filtering_stats.get('hard_approves', 0):,}</div>
                        <div>Hard Approves</div>
                    </div>
                    <div class="metric">
                        <div class="metric-value">{self.rule_filtering_stats.get('ml_training_count', 0):,}</div>
                        <div>ML Training Cases</div>
                    </div>
                </div>

                <h2>Rule Statistics</h2>
                <table>
                    <tr>
                        <th>Rule Type</th>
                        <th>Count</th>
                        <th>Impact</th>
                    </tr>
                    <tr>
                        <td>Hard Reject Rules</td>
                        <td>{stats['rules_by_type'].get('hard_reject', 0)}</td>
                        <td>{self.rule_filtering_stats.get('hard_rejects', 0):,} claims removed</td>
                    </tr>
                    <tr>
                        <td>Hard Approve Rules</td>
                        <td>{stats['rules_by_type'].get('hard_approve', 0)}</td>
                        <td>{self.rule_filtering_stats.get('hard_approves', 0):,} claims removed</td>
                    </tr>
                    <tr>
                        <td>Soft Feature Rules</td>
                        <td>{stats['rules_by_type'].get('soft_feature', 0)}</td>
                        <td>Enhanced {self.rule_filtering_stats.get('ml_training_count', 0):,} claims</td>
                    </tr>
                    <tr>
                        <td>Override Rules</td>
                        <td>{stats['rules_by_type'].get('override', 0)}</td>
                        <td>Available for inference</td>
                    </tr>
                </table>

                <h2>Key Insights</h2>
                <ul>
                    <li>ML model trained on {self.rule_filtering_stats.get('ml_training_count', 0):,} uncertain cases</li>
                    <li>Rules handled {self.rule_filtering_stats.get('hard_rejects', 0) + self.rule_filtering_stats.get('hard_approves', 0):,} clear-cut decisions</li>
                    <li>Automation rate: {(self.rule_filtering_stats.get('hard_rejects', 0) + self.rule_filtering_stats.get('hard_approves', 0)) / max(self.rule_filtering_stats.get('original_count', 1), 1) * 100:.1f}%</li>
                </ul>

                <p><a href="rulebook_documentation.html">View Complete Rule Documentation</a></p>
            </body>
            </html>
            """

            report_path = rulebook_dir / "rulebook_summary.html"
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(html_content)

            logger.info(f"Rulebook report generated: {report_path}")

        except Exception as e:
            logger.warning(f"Failed to generate rulebook report: {e}")

    def _generate_explainability_index(self, explainability_dir: Path, dataset_names: list):
        """Generate master index for explainability reports"""
        try:
            index_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <meta charset="UTF-8">
                <title>Explainability Reports Index</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 20px; }}
                    .dataset {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
                    a {{ text-decoration: none; color: #007bff; margin-right: 15px; }}
                    a:hover {{ text-decoration: underline; }}
                </style>
            </head>
            <body>
                <h1>Model Explainability Reports</h1>
                <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            """

            for dataset_name in dataset_names:
                dataset_dir = explainability_dir / dataset_name
                display_name = dataset_name.replace('category_', '').replace('whole_dataset', 'Whole Dataset')

                index_content += f'<div class="dataset"><h2>{display_name}</h2>'

                if dataset_dir.exists():
                    # List available reports
                    reports = {
                        'compliance_report.html': 'Compliance Report',
                        'claims_handler_guide.html': 'Claims Handler Guide',
                        'executive_summary_report.html': 'Executive Summary',
                        'explainability_report.html': 'Full Explainability Report'
                    }

                    for filename, title in reports.items():
                        report_path = dataset_dir / filename
                        if report_path.exists():
                            rel_path = report_path.relative_to(explainability_dir)
                            index_content += f'<a href="{rel_path}">{title}</a>'

                    # List visualizations
                    viz_files = list(dataset_dir.glob("*.png"))
                    if viz_files:
                        index_content += '<br><strong>Visualizations:</strong> '
                        for viz_file in viz_files:
                            rel_path = viz_file.relative_to(explainability_dir)
                            viz_name = viz_file.stem.replace('_', ' ').title()
                            index_content += f'<a href="{rel_path}">{viz_name}</a>'
                else:
                    index_content += '<p><em>No reports available for this dataset</em></p>'

                index_content += '</div>'

            index_content += '</body></html>'

            index_path = explainability_dir / 'index.html'
            with open(index_path, 'w', encoding='utf-8') as f:
                f.write(index_content)

            logger.info(f"Explainability index generated: {index_path}")

        except Exception as e:
            logger.warning(f"Failed to generate explainability index: {e}")

    def _generate_business_reports_index(self, business_dir: Path, dataset_names: list):
        """Generate master index for business reports"""
        try:
            index_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <meta charset="UTF-8">
                <title>Business Reports Index</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 20px; }}
                    .dataset {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
                    a {{ text-decoration: none; color: #007bff; margin-right: 15px; }}
                    a:hover {{ text-decoration: underline; }}
                </style>
            </head>
            <body>
                <h1>Business Analysis Reports</h1>
                <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            """

            for dataset_name in dataset_names:
                dataset_dir = business_dir / dataset_name
                display_name = dataset_name.replace('category_', '').replace('whole_dataset', 'Whole Dataset')

                index_content += f'<div class="dataset"><h2>{display_name}</h2>'

                if dataset_dir.exists():
                    # List available reports
                    html_files = list(dataset_dir.glob("*.html"))
                    json_files = list(dataset_dir.glob("*.json"))

                    if html_files:
                        for html_file in html_files:
                            rel_path = html_file.relative_to(business_dir)
                            report_name = html_file.stem.replace('_', ' ').title()
                            index_content += f'<a href="{rel_path}">{report_name}</a>'

                    if json_files:
                        index_content += '<br><strong>Data Files:</strong> '
                        for json_file in json_files:
                            rel_path = json_file.relative_to(business_dir)
                            file_name = json_file.stem.replace('_', ' ').title()
                            index_content += f'<a href="{rel_path}">{file_name} (JSON)</a>'
                else:
                    index_content += '<p><em>No reports available for this dataset</em></p>'

                index_content += '</div>'

            index_content += '</body></html>'

            index_path = business_dir / 'index.html'
            with open(index_path, 'w', encoding='utf-8') as f:
                f.write(index_content)

            logger.info(f"Business reports index generated: {index_path}")

        except Exception as e:
            logger.warning(f"Failed to generate business reports index: {e}")

    def _generate_master_index(self, save_dir: Path, dataset_names: list, by_category: bool, save_status: dict):
        """Generate master navigation index for all artifacts"""
        try:
            models_saved_count = sum(1 for status in save_status['models_saved'].values()
                                     if status.get('success', False))

            index_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <meta charset="UTF-8">
                <meta charset=\"UTF-8\">
                <title>Model Training Results - Master Index</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 20px; line-height: 1.6; }}
                    .header {{ background: #f8f9fa; padding: 20px; border-radius: 8px; margin-bottom: 20px; }}
                    .section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
                    .success {{ color: #28a745; }}
                    .warning {{ color: #ffc107; }}
                    .error {{ color: #dc3545; }}
                    a {{ text-decoration: none; color: #007bff; margin-right: 15px; }}
                    a:hover {{ text-decoration: underline; }}
                    .status-indicator {{ font-weight: bold; }}
                </style>
            </head>
            <body>
                <div class="header">
                    <h1>Insurance Claims Model Training Results</h1>
                    <p><strong>Training Type:</strong> {'Category-based' if by_category else 'Whole Dataset'}</p>
                    <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                    <p><strong>Models Trained:</strong> {models_saved_count}</p>
                    <p><strong>Overall Status:</strong> 
                        <span class="status-indicator {'success' if save_status.get('critical_success', False) else 'error'}">
                            {'SUCCESS' if save_status.get('critical_success', False) else 'ISSUES DETECTED'}
                        </span>
                    </p>
                </div>

                <div class="section">
                    <h2>Quick Navigation</h2>
                    <p><strong>Primary Resources:</strong></p>
                    <a href="explainability_reports/index.html">📊 Explainability Reports</a>
                    <a href="business_reports/index.html">💼 Business Reports</a>
                    <a href="training_metadata.json">⚙️ Training Metadata</a>
                    <a href="model_summary.txt">📋 Quick Summary</a>
                </div>

                <div class="section">
                    <h2>Artifact Status</h2>
                    <p>Feature Tracking: <span class="status-indicator {'success' if save_status['feature_tracking_saved'] else 'error'}">{'✓ Saved' if save_status['feature_tracking_saved'] else '✗ Failed'}</span></p>
                    <p>Models: <span class="status-indicator {'success' if models_saved_count > 0 else 'error'}">{models_saved_count} Saved</span></p>
                    <p>Explainability Reports: <span class="status-indicator {'success' if save_status['explainability_reports_saved'] else 'warning'}">{'✓ Available' if save_status['explainability_reports_saved'] else '⚠ Limited'}</span></p>
                    <p>Business Reports: <span class="status-indicator {'success' if save_status['business_reports_saved'] else 'warning'}">{'✓ Available' if save_status['business_reports_saved'] else '⚠ Limited'}</span></p>
                </div>
            """

            # Add dataset-specific sections
            if by_category and len(dataset_names) > 1:
                index_content += '<div class="section"><h2>Individual Dataset Results</h2>'

                for dataset_name in dataset_names:
                    display_name = dataset_name.replace('category_', '').replace('whole_dataset', 'Whole Dataset')
                    model_status = save_status['models_saved'].get(dataset_name, {})

                    index_content += f'<h3>{display_name}</h3>'
                    index_content += f'<p>Model Status: <span class="status-indicator {"success" if model_status.get("success", False) else "error"}">{"✓ Saved" if model_status.get("success", False) else "✗ Failed"}</span></p>'

                    if model_status.get('success', False):
                        model_dir = Path(model_status['directory']).relative_to(save_dir)
                        index_content += f'<p>Model Directory: <code>{model_dir}</code></p>'

                        # Links to specific reports
                        index_content += f'<a href="explainability_reports/{dataset_name}/compliance_report.html">Compliance Report</a>'
                        index_content += f'<a href="explainability_reports/{dataset_name}/claims_handler_guide.html">Claims Handler Guide</a>'
                        index_content += f'<a href="business_reports/{dataset_name}/">Business Analysis</a>'

                    index_content += '<br><br>'

                index_content += '</div>'

            # Add troubleshooting section if there were errors
            if save_status['errors']:
                index_content += f"""
                <div class="section">
                    <h2>Issues Encountered</h2>
                    <p class="error">The following issues were encountered during artifact saving:</p>
                    <ul>
                        {''.join([f'<li>{error}</li>' for error in save_status['errors'][:10]])}
                    </ul>
                </div>
                """

            index_content += """
                <div class="section">
                    <h2>Next Steps</h2>
                    <ol>
                        <li>Review the explainability reports for model insights</li>
                        <li>Examine business reports for ROI and operational impact</li>
                        <li>Test the model using the saved test data</li>
                        <li>Consider deployment based on validation results</li>
                    </ol>
                </div>
            </body>
            </html>
            """

            index_path = save_dir / 'index.html'
            with open(index_path, 'w', encoding='utf-8') as f:
                f.write(index_content)

            logger.info(f"Master index generated: {index_path}")

        except Exception as e:
            logger.warning(f"Failed to generate master index: {e}")

    def _get_model_file_size(self, model_dir: Path) -> int:
        """Get total size of model files in bytes"""
        try:
            total_size = 0
            model_files = ['final_model.pkl', 'final_model_clean.pkl']

            for filename in model_files:
                file_path = model_dir / filename
                if file_path.exists():
                    total_size += file_path.stat().st_size

            return total_size
        except Exception:
            return 0

    def _generate_directory_structure_summary(self, save_dir: Path) -> dict:
        """Generate a summary of the directory structure created"""
        try:
            structure = {
                'base_directory': str(save_dir),
                'subdirectories': [],
                'key_files': [],
                'total_files': 0,
                'total_size_mb': 0
            }

            if save_dir.exists():
                for item in save_dir.rglob('*'):
                    if item.is_file():
                        structure['total_files'] += 1
                        structure['total_size_mb'] += item.stat().st_size / (1024 * 1024)

                        # Track key files
                        if item.name in ['final_model.pkl', 'feature_registry.pkl', 'training_metadata.json',
                                         'index.html']:
                            structure['key_files'].append({
                                'name': item.name,
                                'path': str(item.relative_to(save_dir)),
                                'size_mb': item.stat().st_size / (1024 * 1024)
                            })
                    elif item.is_dir() and item != save_dir:
                        rel_path = str(item.relative_to(save_dir))
                        if '/' not in rel_path:  # Only top-level subdirectories
                            structure['subdirectories'].append(rel_path)

            structure['total_size_mb'] = round(structure['total_size_mb'], 2)
            return structure

        except Exception as e:
            logger.warning(f"Failed to generate directory structure summary: {e}")
            return {'error': str(e)}

    def _save_comprehensive_training_metadata(self, save_dir: Path, save_status: Dict,
                                              by_category: bool, category_column: str,
                                              trained_models: Dict) -> bool:
        """Save comprehensive training metadata with enhanced details"""
        try:
            pipeline = self.components['feature_pipeline']
            feature_registry = pipeline.feature_registry

            # Build comprehensive metadata
            metadata = {
                'training_summary': {
                    'completed_at': datetime.now().isoformat(),
                    'training_type': 'category_based' if by_category else 'whole_dataset',
                    'category_column': category_column if by_category else None,
                    'models_trained': list(trained_models.keys()),
                    'total_training_time': getattr(self.performance_tracker, 'total_training_time', 0)
                },
                'feature_engineering': {
                    'feature_tracking_enabled': True,
                    'total_features': len(feature_registry.final_feature_order),
                    'features_by_type': {k: len(v) for k, v in feature_registry.feature_names_by_type.items()},
                    'feature_order_sample': feature_registry.final_feature_order[:20],
                    'feature_extraction_methods': list(pipeline.extractors.keys()) if hasattr(pipeline,
                                                                                              'extractors') else []
                },
                'model_details': {},
                'data_processing': {
                    'claim_level_aggregation': True,
                    'imbalance_handling_applied': True,
                    'validation_splitting_strategy': getattr(self.config.data, 'split_strategy', 'random')
                },
                'configuration_snapshot': {
                    'features': {
                        'use_llm_features': self.config.features.use_llm_features,
                        'use_text_features': getattr(self.config.features, 'use_text_features', True)
                    },
                    'model': {
                        'ensemble_enabled': True,
                        'imbalance_strategy': getattr(self.config.model, 'imbalance_strategy', 'auto')
                    }
                },
                'artifacts_status': save_status,
                'directory_structure': self._generate_directory_structure_summary(save_dir),
                'save_method': 'enhanced_comprehensive_v2'
            }

            # Add model-specific details
            for dataset_name, model in trained_models.items():
                try:
                    model_info = {
                        'model_type': type(model).__name__,
                        'saved_successfully': save_status['models_saved'].get(dataset_name, {}).get('success', False)
                    }

                    # Add performance metrics if available
                    if hasattr(model, 'model_performance'):
                        model_info['performance_summary'] = model.model_performance

                    # Add feature importance if available
                    if hasattr(model, 'get_feature_importance'):
                        try:
                            importance = model.get_feature_importance()
                            if isinstance(importance, dict):
                                # Get top 10 features for metadata
                                sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
                                model_info['top_features'] = sorted_importance[:10]
                        except Exception as e:
                            logger.warning(f"Could not extract feature importance for {dataset_name}: {e}")

                    metadata['model_details'][dataset_name] = model_info

                except Exception as e:
                    logger.warning(f"Could not extract model details for {dataset_name}: {e}")

            # Save main metadata file
            metadata_path = save_dir / "training_metadata.json"
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False, default=str)

            # Create human-readable summary
            summary_path = save_dir / "model_summary.txt"
            with open(summary_path, 'w') as f:
                f.write("=" * 60 + "\n")
                f.write("INSURANCE CLAIMS MODEL TRAINING SUMMARY\n")
                f.write("=" * 60 + "\n")
                f.write(f"Training Completed: {metadata['training_summary']['completed_at']}\n")
                f.write(f"Training Type: {'Category-based' if by_category else 'Whole dataset'}\n")
                f.write(f"Models Created: {len(trained_models)}\n")

                if by_category:
                    f.write(f"Category Column: {category_column}\n")
                    f.write("Categories:\n")
                    for model_name in trained_models.keys():
                        if model_name == 'whole_dataset':
                            f.write("  - Whole Dataset Model\n")
                        else:
                            category_name = model_name.replace('category_', '')
                            f.write(f"  - {category_name}\n")

                f.write(f"\nFeature Engineering:\n")
                f.write(f"  Total Features: {metadata['feature_engineering']['total_features']}\n")
                f.write(f"  Feature Types: {len(metadata['feature_engineering']['features_by_type'])}\n")

                for ftype, count in metadata['feature_engineering']['features_by_type'].items():
                    f.write(f"    {ftype}: {count} features\n")

                f.write(f"\nArtifacts Status:\n")
                f.write(
                    f"  Models Saved: {sum(1 for s in save_status['models_saved'].values() if s.get('success', False))}/{len(trained_models)}\n")
                f.write(f"  Feature Tracking: {'SUCCESS' if save_status['feature_tracking_saved'] else 'Failure'}\n")
                f.write(
                    f"  Test Data: {'SUCCESS' if any(s.get('success', False) for s in save_status['test_data_saved'].values()) else 'Failure'}\n")
                f.write(
                    f"  Reports: {'SUCCESS' if save_status['explainability_reports_saved'] and save_status['business_reports_saved'] else 'WARNING'}\n")

                f.write(f"\nDirectory Structure:\n")
                f.write(f"  Base Directory: {save_dir}\n")
                f.write(f"  Total Files: {metadata['directory_structure'].get('total_files', 0)}\n")
                f.write(f"  Total Size: {metadata['directory_structure'].get('total_size_mb', 0):.1f} MB\n")

                if save_status['errors']:
                    f.write(f"\nIssues Encountered: {len(save_status['errors'])}\n")
                    for i, error in enumerate(save_status['errors'][:5], 1):
                        f.write(f"  {i}. {error}\n")

                f.write("\nNext Steps:\n")
                if save_status.get('critical_success', False):
                    f.write("  1. Critical artifacts saved successfully\n")
                    f.write("  2. Review explainability and business reports\n")
                    f.write("  3. Test model using saved test data\n")
                    f.write("  4. Consider model deployment\n")
                else:
                    f.write("  1. Critical issues detected - review error log\n")
                    f.write("  2. Address artifact saving problems\n")
                    f.write("  3. Consider re-running training if necessary\n")

                f.write("=" * 60 + "\n")

            # Create quick reference card
            reference_path = save_dir / "quick_reference.json"
            quick_ref = {
                'model_directory': str(save_dir),
                'primary_model_file': 'final_model.pkl',
                'feature_registry_file': 'feature_registry.pkl',
                'test_data_location': 'test_processed_data.pkl',
                'main_reports': {
                    'explainability_index': 'explainability_reports/index.html',
                    'business_index': 'business_reports/index.html',
                    'master_navigation': 'index.html'
                },
                'model_count': len(trained_models),
                'feature_count': metadata['feature_engineering']['total_features'],
                'training_type': 'category_based' if by_category else 'whole_dataset',
                'ready_for_testing': save_status.get('critical_success', False)
            }

            with open(reference_path, 'w', encoding='utf-8') as f:
                json.dump(quick_ref, f, indent=2)

            return metadata_path.exists() and summary_path.exists()

        except Exception as e:
            logger.error(f"Comprehensive training metadata save failed: {e}")
            return False

    def _save_test_data_for_dataset(self, test_df: pd.DataFrame, save_dir: Path, dataset_name: str) -> bool:
        """Save test data for a specific dataset"""

        try:
            # Save processed test DataFrame
            test_processed_path = save_dir / f"test_processed_data_{dataset_name}.pkl"
            with open(test_processed_path, 'wb') as f:
                import pickle
                pickle.dump(test_df, f)

            # Save test labels
            if 'target' in test_df.columns:
                y_test_path = save_dir / f"y_test_{dataset_name}.pkl"
                with open(y_test_path, 'wb') as f:
                    pickle.dump(test_df['target'].values, f)

            # Create test raw data simulation
            try:
                test_raw_data = simulate_raw_data_from_processed(test_df)
                test_raw_path = save_dir / f"test_raw_data_{dataset_name}.pkl"
                with open(test_raw_path, 'wb') as f:
                    pickle.dump(test_raw_data, f)
            except Exception as e:
                logger.warning(f"Failed to create raw data simulation for {dataset_name}: {e}")

            logger.info(f"Test data saved for {dataset_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to save test data for {dataset_name}: {e}")
            return False

    def _extract_features_fixed(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[
        pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """FIXED: Feature extraction with comprehensive column validation"""

        logger.info("Starting feature extraction with enhanced validation...")

        # CRITICAL: Validate required columns before fitting
        required_columns = ['notetext_clean']
        missing_columns = []

        for col in required_columns:
            if col not in train_df.columns:
                missing_columns.append(col)

        if missing_columns:
            logger.error(f"Missing required columns in training data: {missing_columns}")
            logger.error(f"Available columns: {list(train_df.columns)}")

            # Try to fix by checking for alternative column names
            if 'notetext_clean' not in train_df.columns:
                if 'notetext' in train_df.columns:
                    logger.info("Found 'notetext' column, creating 'notetext_clean'...")
                    train_df['notetext_clean'] = train_df['notetext']
                    val_df['notetext_clean'] = val_df['notetext']
                    test_df['notetext_clean'] = test_df['notetext']
                else:
                    logger.error("Cannot find any text column to use")
                    raise ValueError(f"Required column 'notetext_clean' not found and cannot be created")

        try:
            # Fit pipeline on training data
            logger.info("Fitting feature pipeline on training data...")
            self.components['feature_pipeline'].fit(train_df)

            # CRITICAL: Verify pipeline is fitted
            if not hasattr(self.components['feature_pipeline'], 'fitted'):
                raise RuntimeError("Feature pipeline missing 'fitted' attribute after fit()")

            if not self.components['feature_pipeline'].fitted:
                raise RuntimeError("Feature pipeline failed to set fitted=True")

            logger.info("Feature pipeline fitted successfully")

            # Transform datasets with validation
            logger.info("Transforming datasets...")

            X_train = self.components['feature_pipeline'].transform(train_df)
            if X_train.empty:
                raise ValueError("Training feature extraction returned empty DataFrame")

            X_val = self.components['feature_pipeline'].transform(val_df)
            if X_val.empty:
                raise ValueError("Validation feature extraction returned empty DataFrame")

            X_test = self.components['feature_pipeline'].transform(test_df)
            if X_test.empty:
                raise ValueError("Test feature extraction returned empty DataFrame")

            # Validate feature consistency
            if X_train.shape[1] != X_val.shape[1] or X_train.shape[1] != X_test.shape[1]:
                raise ValueError(
                    f"Feature count mismatch: train={X_train.shape[1]}, val={X_val.shape[1]}, test={X_test.shape[1]}")

            # Validate column names match
            if not X_train.columns.equals(X_val.columns) or not X_train.columns.equals(X_test.columns):
                raise ValueError("Feature column names don't match between datasets")

            # Store expected columns for later use
            self._expected_feature_columns = X_train.columns.copy()

            logger.info(f"Feature extraction completed: {len(X_train.columns)} features")
            logger.info(f"Training samples: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")

            # Log feature breakdown
            feature_names_by_type = self.components['feature_pipeline'].get_feature_names_by_type()
            for ftype, fnames in feature_names_by_type.items():
                logger.info(f"  {ftype}: {len(fnames)} features")

            return X_train, X_val, X_test

        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise

    def _train_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                            X_val: pd.DataFrame, y_val: pd.Series, dataset_name: str = "unknown") -> Dict[str, Any]:
        """FIXED: Model training with comprehensive validation"""

        logger.info(f"Starting model training with enhanced validation for {dataset_name}...")

        # Enhanced validation checks with dataset name
        self._validate_training_data(X_train, y_train, X_val, y_val, dataset_name)

        try:
            # Train ensemble model
            model = EnsembleModel(self.config)

            logger.info(f"Training ensemble model for {dataset_name}...")
            model.fit(X_train, y_train, X_val, y_val)

            # Store model reference
            self.model = model

            # CRITICAL: Validate model was trained successfully
            if not hasattr(model, 'predict') or not callable(model.predict):
                raise RuntimeError(f"Model training failed for {dataset_name} - predict method not available")

            if not hasattr(model, 'predict_proba') or not callable(model.predict_proba):
                raise RuntimeError(f"Model training failed for {dataset_name} - predict_proba method not available")

            # Test prediction on small sample
            test_sample = X_train.iloc[:1].copy()

            # Ensure proper column order and names
            if hasattr(self, '_expected_feature_columns'):
                test_sample = test_sample.reindex(columns=self._expected_feature_columns, fill_value=0.0)

            try:
                test_pred = model.predict(test_sample)
                test_proba = model.predict_proba(test_sample)

                logger.info(
                    f"Model validation successful for {dataset_name} - prediction: {test_pred}, probability shape: {test_proba.shape}")
            except Exception as e:
                logger.error(f"Model validation failed for {dataset_name}: {e}")
                raise RuntimeError(f"Trained model for {dataset_name} cannot make predictions: {e}")

            # Store feature column order in model for later validation
            if hasattr(model, 'feature_names_in_'):
                stored_features = model.feature_names_in_
            else:
                # Store in model for later use
                model._expected_feature_names = list(X_train.columns)
                stored_features = model._expected_feature_names

            logger.info(f"Model expects {len(stored_features)} features for {dataset_name}")

            # Log model performance if available
            if hasattr(model, 'model_performance'):
                for model_name, performance in model.model_performance.items():
                    self.performance_tracker.log_model_performance(
                        f"{model_name}_{dataset_name}", performance, "validation"
                    )

            results = {
                'final_model': model,
                'base_models': getattr(model, 'base_models', {}),
                'model_performance': getattr(model, 'model_performance', {}),
                'ensemble_weights': getattr(model, 'weights', {}),
                'expected_features': stored_features,
                'dataset_name': dataset_name,
                'training_validation': {
                    'classes': np.unique(y_train).tolist(),
                    'class_counts': pd.Series(y_train).value_counts().to_dict(),
                    'min_samples_per_class': int(pd.Series(y_train).value_counts().min()),
                    'training_successful': True,
                    'feature_count': len(X_train.columns),
                    'validation_passed': True
                }
            }

            logger.info(f"Model training completed successfully for {dataset_name}")
            return results

        except Exception as e:
            logger.error(f"Model training failed for {dataset_name}: {e}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise

    def _validate_training_data(self, X_train: pd.DataFrame, y_train: pd.Series,
                                X_val: Optional[pd.DataFrame], y_val: Optional[pd.Series],
                                dataset_name: str = "unknown"):
        """Enhanced training data validation with detailed error reporting"""

        logger.info(f"Validating training data for {dataset_name}...")

        # Basic checks
        if len(X_train) == 0:
            raise ValueError(f"No training data available for {dataset_name}")

        if len(X_train) != len(y_train):
            raise ValueError(f"Feature/target length mismatch for {dataset_name}: {len(X_train)} vs {len(y_train)}")

        # Target validation with detailed analysis
        unique_classes = np.unique(y_train)
        n_classes = len(unique_classes)
        class_counts = pd.Series(y_train).value_counts()

        logger.info(f"Training data validation for {dataset_name}:")
        logger.info(f"  Training samples: {len(X_train)}")
        logger.info(f"  Features: {len(X_train.columns)}")
        logger.info(f"  Classes found: {unique_classes}")
        logger.info(f"  Class distribution: {class_counts.to_dict()}")

        if n_classes < 2:
            # Provide detailed error information
            error_msg = f"Insufficient classes for training in {dataset_name}: {unique_classes}\n"
            error_msg += f"Dataset has {len(X_train)} samples but only {n_classes} class(es).\n"
            error_msg += f"Class distribution: {class_counts.to_dict()}\n"

            if dataset_name.startswith('category_'):
                category_name = dataset_name.replace('category_', '')
                error_msg += f"\nThis suggests that category '{category_name}' has only one type of outcome "
                error_msg += f"({'all rejected' if unique_classes[0] == 0 else 'all accepted'} claims).\n"
                error_msg += f"Solutions:\n"
                error_msg += f"1. This category should have been filtered out during validation\n"
                error_msg += f"2. Check the process_by_category method validation logic\n"
                error_msg += f"3. Consider combining this category with similar ones\n"
                error_msg += f"4. Collect more diverse training data for this category\n"
            else:
                error_msg += f"This shouldn't happen for whole dataset training.\n"

            raise ValueError(error_msg)

        # Check for minimum samples per class
        min_samples = class_counts.min()
        if min_samples < 5:
            logger.warning(f"Very few samples in minority class for {dataset_name}: {min_samples}")
            if min_samples < 2:
                error_msg = f"Insufficient samples in minority class for {dataset_name}: {min_samples}\n"
                error_msg += f"Each class needs at least 2 samples for proper model training.\n"
                error_msg += f"Current class distribution: {class_counts.to_dict()}\n"
                raise ValueError(error_msg)

        # Validation set checks
        if X_val is not None and y_val is not None:
            val_unique_classes = np.unique(y_val)
            val_class_counts = pd.Series(y_val).value_counts()

            logger.info(f"  Validation samples: {len(X_val)}")
            logger.info(f"  Validation classes: {val_unique_classes}")
            logger.info(f"  Validation distribution: {val_class_counts.to_dict()}")

            if len(val_unique_classes) < 2:
                logger.warning(f"Validation set for {dataset_name} has only {len(val_unique_classes)} class(es)")
                # Don't fail here, just warn - validation set can be more limited

        # Feature validation
        if X_train.isnull().all().any():
            null_features = X_train.columns[X_train.isnull().all()].tolist()
            logger.warning(f"Features with all null values in {dataset_name}: {null_features}")

        # Check for zero variance features
        try:
            numeric_cols = X_train.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                zero_var = X_train[numeric_cols].var() == 0
                if zero_var.any():
                    zero_var_features = numeric_cols[zero_var].tolist()
                    logger.warning(f"Zero variance features in {dataset_name}: {len(zero_var_features)}")
        except Exception as e:
            logger.warning(f"Could not check feature variance for {dataset_name}: {e}")

        logger.info(f"Training data validation passed for {dataset_name}")

    def _save_feature_pipeline_with_fallback(self, save_dir: Path) -> bool:
        """Save feature pipeline with multiple fallback strategies"""

        pipeline = self.components['feature_pipeline']

        # Strategy 1: Try saving with custom serialization
        try:
            # Force cleanup of problematic objects
            self._cleanup_pipeline_for_serialization(pipeline)

            pipeline_path = save_dir / "feature_pipeline.pkl"
            joblib.dump(pipeline, pipeline_path, compress=3)

            if pipeline_path.exists() and pipeline_path.stat().st_size > 1000:
                logger.info("Feature pipeline saved with cleanup")
                return True

        except Exception as e:
            logger.warning(f"Full pipeline save failed: {e}")

        # Strategy 2: Save components individually
        try:
            success = self._save_pipeline_components_individually(save_dir, pipeline)
            if success:
                logger.info("Pipeline saved as individual components")
                return True
        except Exception as e:
            logger.warning(f"Component save failed: {e}")

        # Strategy 3: Save minimal essential data
        try:
            success = self._save_minimal_pipeline_data(save_dir, pipeline)
            if success:
                logger.info("Minimal pipeline data saved")
                return True
        except Exception as e:
            logger.warning(f"Minimal save failed: {e}")

        return False

    def _cleanup_pipeline_for_serialization(self, pipeline):
        """Clean up pipeline to make it serializable"""

        # Remove Azure authenticator
        pipeline.azure_authenticator = None

        # Clean each extractor
        for name, extractor in pipeline.extractors.items():
            if hasattr(extractor, 'azure_authenticator'):
                extractor.azure_authenticator = None
            if hasattr(extractor, 'llm_client'):
                extractor.llm_client = None
            if hasattr(extractor, 'cache'):
                # Remove cache temporarily
                extractor._cache_backup = extractor.cache
                extractor.cache = None

    def _save_model_with_fallback(self, save_dir: Path) -> bool:
        """Save model with fallback strategies"""

        if not self.model:
            logger.error("No model to save")
            return False

        # Strategy 1: Direct save
        try:
            model_path = save_dir / "final_model.pkl"
            joblib.dump(self.model, model_path, compress=3)

            if model_path.exists() and model_path.stat().st_size > 0:
                logger.info("Model saved directly")
                return True

        except Exception as e:
            logger.warning(f"Direct model save failed: {e}")

        # Strategy 2: Clean model copy
        try:
            clean_model = self._create_clean_model_copy(self.model)
            if clean_model:
                model_path = save_dir / "final_model_clean.pkl"
                joblib.dump(clean_model, model_path, compress=3)

                if model_path.exists() and model_path.stat().st_size > 0:
                    logger.info("Clean model copy saved")
                    return True

        except Exception as e:
            logger.warning(f"Clean model save failed: {e}")

        # Strategy 3: Save model components
        try:
            success = self._save_model_components(save_dir, self.model)
            if success:
                logger.info("Model components saved")
                return True
        except Exception as e:
            logger.warning(f"Model components save failed: {e}")

        return False

    def _create_clean_model_copy(self, model):
        """Create a clean copy of the model for serialization"""
        import copy

        try:
            # Create a copy without locks
            clean_model = copy.copy(model)

            # Remove known problematic attributes from ensemble models
            if hasattr(clean_model, 'base_models'):
                clean_base_models = {}
                for name, base_model in clean_model.base_models.items():
                    try:
                        # Test if base model is serializable
                        import pickle
                        pickle.dumps(base_model)
                        clean_base_models[name] = base_model
                    except Exception:
                        logger.warning(f"Skipping non-serializable model: {name}")
                        continue

                clean_model.base_models = clean_base_models

            return clean_model

        except Exception as e:
            logger.error(f"Could not create clean model copy: {e}")
            return None

    def _save_pipeline_components_individually(self, save_dir: Path, pipeline) -> bool:
        """Save each pipeline component individually"""

        components_dir = save_dir / "pipeline_components"
        components_dir.mkdir(exist_ok=True)

        saved_count = 0

        # Save individual extractors
        for name, extractor in pipeline.extractors.items():
            try:
                # Skip LLM extractor if problematic
                if name == 'llm':
                    # Try to save without client
                    temp_client = getattr(extractor, 'llm_client', None)
                    temp_auth = getattr(extractor, 'azure_authenticator', None)
                    temp_cache = getattr(extractor, 'cache', None)

                    extractor.llm_client = None
                    extractor.azure_authenticator = None
                    extractor.cache = None

                    try:
                        extractor_path = components_dir / f"{name}_extractor.pkl"
                        joblib.dump(extractor, extractor_path)
                        saved_count += 1
                        logger.info(f"Saved {name} extractor")
                    finally:
                        # Restore original values
                        extractor.llm_client = temp_client
                        extractor.azure_authenticator = temp_auth
                        extractor.cache = temp_cache
                else:
                    extractor_path = components_dir / f"{name}_extractor.pkl"
                    joblib.dump(extractor, extractor_path)
                    saved_count += 1
                    logger.info(f"Saved {name} extractor")

            except Exception as e:
                logger.warning(f"Could not save {name} extractor: {e}")
                continue

        # Save pipeline metadata
        try:
            metadata = {
                'fitted': pipeline.fitted,
                'feature_names_by_type': pipeline.get_feature_names_by_type(),
                'extractors_saved': saved_count,
                'timestamp': datetime.now().isoformat()
            }

            with open(components_dir / "pipeline_metadata.json", 'w') as f:
                json.dump(metadata, f, indent=2)

        except Exception as e:
            logger.warning(f"Pipeline metadata save failed: {e}")

        return saved_count > 0

    def _save_model_components(self, save_dir: Path, model) -> bool:
        """Save model components individually when full model serialization fails"""

        components_dir = save_dir / "model_components"
        components_dir.mkdir(exist_ok=True)

        saved_components = 0

        try:
            # Save model metadata
            model_metadata = {
                'model_type': type(model).__name__,
                'timestamp': datetime.now().isoformat(),
                'components': []
            }

            # For ensemble models, save individual base models
            if hasattr(model, 'base_models') and model.base_models:
                for name, base_model in model.base_models.items():
                    try:
                        base_model_path = components_dir / f"{name}_model.pkl"
                        joblib.dump(base_model, base_model_path, compress=3)

                        if base_model_path.exists() and base_model_path.stat().st_size > 0:
                            saved_components += 1
                            model_metadata['components'].append({
                                'name': name,
                                'type': type(base_model).__name__,
                                'file': f"{name}_model.pkl",
                                'size_bytes': base_model_path.stat().st_size
                            })
                            logger.info(f"Saved base model: {name}")

                    except Exception as e:
                        logger.warning(f"Could not save base model {name}: {e}")
                        continue

            # Save ensemble weights if available
            if hasattr(model, 'weights') and model.weights:
                try:
                    weights_path = components_dir / "ensemble_weights.json"
                    with open(weights_path, 'w') as f:
                        json.dump(model.weights, f, indent=2)
                    model_metadata['weights_file'] = "ensemble_weights.json"
                    logger.info("Saved ensemble weights")
                except Exception as e:
                    logger.warning(f"Could not save ensemble weights: {e}")

            # Save model performance metrics if available
            if hasattr(model, 'model_performance') and model.model_performance:
                try:
                    performance_path = components_dir / "model_performance.json"
                    with open(performance_path, 'w') as f:
                        json.dump(model.model_performance, f, indent=2, default=str)
                    model_metadata['performance_file'] = "model_performance.json"
                    logger.info("Saved model performance metrics")
                except Exception as e:
                    logger.warning(f"Could not save model performance: {e}")

            # Save feature importance if available
            if hasattr(model, 'get_feature_importance'):
                try:
                    feature_importance = model.get_feature_importance()
                    if feature_importance:
                        importance_path = components_dir / "feature_importance.json"
                        with open(importance_path, 'w') as f:
                            json.dump(feature_importance, f, indent=2)
                        model_metadata['feature_importance_file'] = "feature_importance.json"
                        logger.info("Saved feature importance")
                except Exception as e:
                    logger.warning(f"Could not save feature importance: {e}")

            # Save the metadata
            metadata_path = components_dir / "model_metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(model_metadata, f, indent=2)

            logger.info(f"Model components saved: {saved_components} components")
            return saved_components > 0

        except Exception as e:
            logger.error(f"Model components save failed: {e}")
            return False

    def _save_minimal_pipeline_data(self, save_dir: Path, pipeline) -> bool:
        """Save only the essential pipeline data needed for inference"""

        try:
            essential_data = {
                'fitted': pipeline.fitted,
                'feature_names_by_type': pipeline.get_feature_names_by_type(),
                'config': {
                    'use_llm_features': self.config.features.use_llm_features,
                    'use_text_features': getattr(self.config.features, 'use_text_features', True)
                },
                'timestamp': datetime.now().isoformat()
            }

            essential_path = save_dir / "essential_pipeline_data.json"
            with open(essential_path, 'w', encoding='utf-8') as f:
                json.dump(essential_data, f, indent=2, ensure_ascii=False)

            if essential_path.exists() and essential_path.stat().st_size > 0:
                return True

        except Exception as e:
            logger.error(f"Essential data save failed: {e}")

        return False

    def _handle_imbalance_comprehensive(self, X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[
        pd.DataFrame, pd.Series]:
        """Comprehensive imbalance handling"""

        # Analyze imbalance
        imbalance_analysis = self.components['imbalance_handler'].analyze_imbalance(y_train, "training")

        # Store analysis
        self.artifacts['imbalance_analysis'] = imbalance_analysis

        # Apply appropriate strategy
        X_balanced, y_balanced = self.components['imbalance_handler'].handle_imbalance(X_train, y_train)

        # Validate post-processing
        if len(X_balanced) != len(y_balanced):
            raise ValueError("Feature and target lengths don't match after resampling")

        # Log final distribution
        post_analysis = self.components['imbalance_handler'].analyze_imbalance(y_balanced, "post-resampling")
        self.artifacts['post_resampling_analysis'] = post_analysis

        return X_balanced, y_balanced

    def _evaluate_comprehensive(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """Comprehensive final evaluation"""

        if not self.model:
            raise ValueError("No model available for evaluation")

        logger.info("=== COMPREHENSIVE FINAL EVALUATION ===")

        # Basic metrics
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)

        from sklearn.metrics import (
            accuracy_score, roc_auc_score, classification_report, confusion_matrix
        )

        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }

        # ROC-AUC for binary classification
        if len(np.unique(y_test)) == 2 and y_pred_proba.shape[1] == 2:
            metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba[:, 1])

        # Business metrics at different thresholds
        if y_pred_proba.shape[1] == 2:
            threshold_metrics = {}
            thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

            for threshold in thresholds:
                y_pred_thresh = (y_pred_proba[:, 1] >= threshold).astype(int)

                # Calculate business metrics
                tn, fp, fn, tp = confusion_matrix(y_test, y_pred_thresh).ravel()

                threshold_metrics[threshold] = {
                    'accuracy': accuracy_score(y_test, y_pred_thresh),
                    'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
                    'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
                    'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
                    'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
                    'acceptance_rate': y_pred_thresh.mean(),
                    'cost_metrics': self._calculate_business_costs(tn, fp, fn, tp)
                }

            metrics['threshold_analysis'] = threshold_metrics

        # Log key results
        logger.info(f"Final Test Results:")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        if 'roc_auc' in metrics:
            logger.info(f"  ROC-AUC: {metrics['roc_auc']:.4f}")

        return metrics

    def _calculate_business_costs(self, tn: int, fp: int, fn: int, tp: int) -> Dict[str, float]:
        """Calculate business-relevant cost metrics"""

        # Assume costs (these should be configured based on business requirements)
        cost_false_positive = 1000  # Cost of incorrectly approving a claim
        cost_false_negative = 5000  # Cost of incorrectly rejecting a valid claim
        cost_true_positive = 100  # Processing cost for correctly approved claim
        cost_true_negative = 50  # Processing cost for correctly rejected claim

        total_cost = (
                tn * cost_true_negative +
                fp * cost_false_positive +
                fn * cost_false_negative +
                tp * cost_true_positive
        )

        total_cases = tn + fp + fn + tp
        avg_cost_per_case = total_cost / total_cases if total_cases > 0 else 0

        return {
            'total_cost': total_cost,
            'avg_cost_per_case': avg_cost_per_case,
            'false_positive_cost': fp * cost_false_positive,
            'false_negative_cost': fn * cost_false_negative
        }
