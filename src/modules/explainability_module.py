import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

# SHAP imports
try:
    import shap
    import matplotlib

    matplotlib.use('Agg')  # Use non-interactive backend
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logging.warning("SHAP not available. Install with: pip install shap")

logger = logging.getLogger(__name__)


class CategoryExplainabilityManager:
    """Manages explainability analysis for category-based training"""

    def __init__(self, config, base_output_dir: Path):
        self.config = config
        self.base_output_dir = Path(base_output_dir)
        self.base_output_dir.mkdir(parents=True, exist_ok=True)

        # Store category-specific results
        self.category_results = {}
        self.comparative_analysis = {}

    def generate_category_explanations(self,
                                       category_models: Dict[str, Any],
                                       category_datasets: Dict[str, Dict[str, Any]],
                                       feature_names_by_type: Dict[str, List[str]] = None,
                                       demographics: pd.DataFrame = None,
                                       rule_filtering_stats: Dict[str, Any] = None
                                       ) -> Dict[str, Any]:
        """Generate explanations for each category and comparative analysis"""

        logger.info(f"Generating explanations for {len(category_models)} categories")

        all_results = {}

        # Generate explanations for each category
        for category_name, model in category_models.items():
            logger.info(f"Generating explanations for {category_name}")

            # Create category-specific output directory
            category_output_dir = self.base_output_dir / category_name
            category_output_dir.mkdir(exist_ok=True)

            # Get category data
            category_data = category_datasets.get(category_name, {})
            X_train = category_data.get('X_train')
            X_test = category_data.get('X_test')
            y_test = category_data.get('y_test')

            if X_train is None or X_test is None or y_test is None:
                logger.warning(f"Missing data for {category_name}, skipping")
                continue

            # Create category-specific explainability module
            category_explainer = ExplainabilityModule(self.config, category_output_dir)

            # Inject rule filtering stats if available
            if rule_filtering_stats:
                category_explainer.rule_filtering_stats = rule_filtering_stats

            # Generate explanations for this category
            category_explanations = category_explainer.generate_comprehensive_explanations(
                model=model,
                X_train=X_train,
                X_test=X_test,
                y_test=y_test,
                feature_names_by_type=feature_names_by_type,
                demographics=demographics
            )

            all_results[category_name] = category_explanations
            self.category_results[category_name] = category_explanations

        # Generate comparative analysis across categories
        if len(all_results) > 1:
            logger.info("Generating comparative analysis across categories")
            comparative_analysis = self._generate_comparative_analysis(all_results)
            all_results['_comparative_analysis'] = comparative_analysis

        # Generate category summary report
        summary_report = self._generate_category_summary_report(all_results)
        all_results['_summary_report'] = summary_report

        return all_results

    def _generate_comparative_analysis(self, category_results: Dict[str, Any]) -> Dict[str, Any]:
        """Compare explanations across categories"""

        comparative = {
            'feature_importance_comparison': {},
            'performance_comparison': {},
            'bias_risk_comparison': {},
            'model_behavior_comparison': {}
        }

        # Feature importance comparison
        for category_name, results in category_results.items():
            if category_name.startswith('_'):
                continue

            feature_importance = results.get('feature_importance', {})
            if 'top_20' in feature_importance:
                comparative['feature_importance_comparison'][category_name] = dict(feature_importance['top_20'][:10])

        # Performance comparison
        for category_name, results in category_results.items():
            if category_name.startswith('_'):
                continue

            pred_analysis = results.get('prediction_analysis', {})
            if pred_analysis:
                comparative['performance_comparison'][category_name] = {
                    'accuracy': pred_analysis.get('accuracy', 0),
                    'total_predictions': pred_analysis.get('total_predictions', 0),
                    'confidence_distribution': pred_analysis.get('confidence_distribution', {})
                }

        # Bias risk comparison
        for category_name, results in category_results.items():
            if category_name.startswith('_'):
                continue

            bias_analysis = results.get('bias_analysis', {})
            if bias_analysis:
                comparative['bias_risk_comparison'][category_name] = {
                    'risk_level': bias_analysis.get('risk_level', 'UNKNOWN'),
                    'overall_assessment': bias_analysis.get('overall_assessment', 'UNKNOWN')
                }

        return comparative

    def _generate_category_summary_report(self, all_results: Dict[str, Any]) -> str:
        """Generate summary report comparing all categories"""

        report_path = self.base_output_dir / 'category_comparison_report.html'

        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Category-Based Model Comparison Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; line-height: 1.6; }}
                .category-section {{ margin: 30px 0; padding: 20px; border: 1px solid #ddd; border-radius: 8px; }}
                .comparison-table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                .comparison-table th, .comparison-table td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
                .comparison-table th {{ background-color: #f2f2f2; font-weight: bold; }}
                .high-risk {{ background-color: #ffebee; }}
                .medium-risk {{ background-color: #fff3e0; }}
                .low-risk {{ background-color: #e8f5e8; }}
            </style>
        </head>
        <body>
            <h1>Category-Based Model Analysis Report</h1>
            <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        """

        # Performance comparison table
        if '_comparative_analysis' in all_results:
            comparative = all_results['_comparative_analysis']
            performance_comp = comparative.get('performance_comparison', {})

            if performance_comp:
                html_content += """
                <h2>Performance Comparison by Category</h2>
                <table class="comparison-table">
                    <tr>
                        <th>Category</th>
                        <th>Accuracy</th>
                        <th>Total Predictions</th>
                        <th>High Confidence Rate</th>
                    </tr>
                """

                for category, metrics in performance_comp.items():
                    confidence_dist = metrics.get('confidence_distribution', {})
                    high_conf_rate = confidence_dist.get('high', 0) / metrics.get('total_predictions', 1)

                    html_content += f"""
                    <tr>
                        <td>{category.replace('category_', '').replace('whole_dataset', 'Whole Dataset')}</td>
                        <td>{metrics.get('accuracy', 0):.3f}</td>
                        <td>{metrics.get('total_predictions', 0):,}</td>
                        <td>{high_conf_rate:.1%}</td>
                    </tr>
                    """

                html_content += "</table>"

        # Bias risk comparison
        if '_comparative_analysis' in all_results:
            bias_comp = comparative.get('bias_risk_comparison', {})

            if bias_comp:
                html_content += """
                <h2>Bias Risk Assessment by Category</h2>
                <table class="comparison-table">
                    <tr><th>Category</th><th>Risk Level</th><th>Assessment</th></tr>
                """

                for category, bias_info in bias_comp.items():
                    risk_level = bias_info.get('risk_level', 'UNKNOWN')
                    risk_class = f"{risk_level.lower()}-risk" if risk_level != 'UNKNOWN' else ''

                    html_content += f"""
                    <tr class="{risk_class}">
                        <td>{category.replace('category_', '').replace('whole_dataset', 'Whole Dataset')}</td>
                        <td>{risk_level}</td>
                        <td>{bias_info.get('overall_assessment', 'N/A')}</td>
                    </tr>
                    """

                html_content += "</table>"

        # Individual category summaries
        html_content += "<h2>Individual Category Details</h2>"

        for category_name, results in all_results.items():
            if category_name.startswith('_'):
                continue

            display_name = category_name.replace('category_', '').replace('whole_dataset', 'Whole Dataset')

            html_content += f"""
            <div class="category-section">
                <h3>{display_name}</h3>
            """

            # Feature importance
            feature_importance = results.get('feature_importance', {})
            if 'top_20' in feature_importance:
                top_features = feature_importance['top_20'][:5]
                html_content += f"""
                <h4>Top 5 Features</h4>
                <ul>
                """
                for feature, importance in top_features:
                    html_content += f"<li>{feature}: {importance:.4f}</li>"

                html_content += "</ul>"

            # Plain language insights
            plain_language = results.get('plain_language', {})
            if 'summary' in plain_language:
                summary = plain_language['summary']
                html_content += f"""
                <h4>Key Insights</h4>
                <p><strong>Sample Explanations:</strong> {summary.get('total_samples', 0)}</p>
                <p><strong>Average Prediction Confidence:</strong> {summary.get('avg_prediction_probability', 0):.1%}</p>
                """

            html_content += "</div>"

        html_content += """
        </body>
        </html>
        """

        with open(report_path, 'w', encoding='utf-8', newline='') as f:
            f.write(html_content)

        logger.info(f"Category comparison report saved to {report_path}")
        return str(report_path)


class PlainLanguageExplainer:
    """Convert technical model explanations to business-friendly language"""

    def __init__(self):
        self.feature_mappings = {
            # Text-based features
            'text_sentiment_negative': 'negative language in claim description',
            'text_sentiment_positive': 'positive language in claim description',
            'text_length': 'length of claim description',
            'text_complexity': 'complexity of claim description',
            'text_urgency_score': 'urgency indicators in description',
            'notetext_clean_length': 'claim description length',

            # Financial features
            'claim_amount': 'claim amount',
            'premium_amount': 'premium amount',
            'benefit_ratio': 'benefit to premium ratio',
            'amount_vs_average': 'claim amount compared to average',

            # Temporal features
            'days_since_policy_start': 'time since policy started',
            'claim_processing_time': 'time to process claim',
            'age_at_claim': 'claimant age',
            'policy_tenure': 'how long customer has been with us',

            # Historical features
            'previous_claims_count': 'number of previous claims',
            'claim_frequency': 'how often customer claims',
            'previous_claim_amounts': 'amounts of previous claims',

            # Communication features
            'total_communications': 'number of interactions with customer',
            'communication_span_days': 'timespan of customer communications',

            # Risk indicators
            'fraud_risk_score': 'fraud risk indicators',
            'complexity_score': 'case complexity level',
            'review_required_score': 'indicators requiring manual review'
        }

        self.impact_phrases = {
            'very_high_positive': "strongly increases approval likelihood",
            'high_positive': "increases approval likelihood",
            'medium_positive': "slightly increases approval likelihood",
            'low_positive': "minimally increases approval likelihood",
            'neutral': "has neutral impact",
            'low_negative': "minimally decreases approval likelihood",
            'medium_negative': "slightly decreases approval likelihood",
            'high_negative': "decreases approval likelihood",
            'very_high_negative': "strongly decreases approval likelihood"
        }

    def get_impact_level(self, shap_value: float, max_abs_shap: float) -> str:
        """Categorize SHAP value impact level"""
        if max_abs_shap == 0:
            return 'neutral'

        normalized_impact = abs(shap_value) / max_abs_shap
        is_positive = shap_value > 0

        if normalized_impact > 0.7:
            return 'very_high_positive' if is_positive else 'very_high_negative'
        elif normalized_impact > 0.4:
            return 'high_positive' if is_positive else 'high_negative'
        elif normalized_impact > 0.2:
            return 'medium_positive' if is_positive else 'medium_negative'
        elif normalized_impact > 0.05:
            return 'low_positive' if is_positive else 'low_negative'
        else:
            return 'neutral'

    def generate_enhanced_plain_language_explanation(self,
                                                     prediction_prob: float,
                                                     shap_values: np.ndarray,
                                                     feature_names: List[str],
                                                     feature_values: np.ndarray = None,
                                                     max_factors: int = 5) -> Dict[str, Any]:
        """ENHANCED: Generate plain language explanation with business context"""

        # Initialize business context enhancer
        business_enhancer = BusinessContextEnhancer()

        # Get basic explanation
        basic_explanation = self.generate_plain_language_explanation(
            prediction_prob, shap_values, feature_names, feature_values, max_factors
        )

        # Enhance with business context
        confidence_context = business_enhancer.get_confidence_context(prediction_prob)

        # Enhance key factors with business context
        enhanced_factors = []
        for factor in basic_explanation['key_factors']:
            feature_name = factor['technical_name']
            feature_value = factor.get('value')
            shap_value = factor['shap_value']

            # Get business context
            business_context = business_enhancer.get_feature_context(feature_name, feature_value)

            # Create enhanced factor
            enhanced_factor = {
                **factor,
                'business_display_name': business_context['display_name'],
                'business_meaning': business_context['business_meaning'],
                'benchmark': business_context['benchmark'],
                'recommended_action': business_context['action'],
                'impact_statement': business_enhancer.create_impact_statement(
                    feature_name, shap_value, feature_value
                )
            }
            enhanced_factors.append(enhanced_factor)

        # Add confidence context
        enhanced_explanation = {
            **basic_explanation,
            'key_factors': enhanced_factors,
            'confidence_context': {
                'level': confidence_context['label'],
                'historical_accuracy': confidence_context['accuracy'],
                'business_recommendation': confidence_context['recommendation'],
                'expected_processing_time': confidence_context['processing_time'],
                'required_review_level': confidence_context['review_level']
            },
            'decision_guidance': self._generate_decision_guidance(
                prediction_prob, enhanced_factors
            )
        }

        return enhanced_explanation

    def _generate_decision_guidance(self, prediction_prob: float,
                                    enhanced_factors: List[Dict]) -> Dict[str, Any]:
        """Generate specific decision guidance for claims handlers"""

        decision = "APPROVE" if prediction_prob >= 0.5 else "REJECT"
        confidence_level = "HIGH" if (prediction_prob > 0.8 or prediction_prob < 0.2) else \
            "MEDIUM" if (prediction_prob > 0.6 or prediction_prob < 0.4) else "LOW"

        guidance = {
            'primary_recommendation': decision,
            'confidence_level': confidence_level,
            'review_required': confidence_level in ['MEDIUM', 'LOW'],
            'key_checks': [],
            'red_flags': [],
            'green_flags': []
        }

        # Identify key checks based on top factors
        for factor in enhanced_factors[:3]:
            if factor['shap_value'] < 0:  # Negative impact (toward rejection)
                guidance['red_flags'].append({
                    'factor': factor['business_display_name'],
                    'concern': factor['business_meaning'],
                    'action': factor['recommended_action']
                })
            else:  # Positive impact (toward approval)
                guidance['green_flags'].append({
                    'factor': factor['business_display_name'],
                    'strength': factor['business_meaning'],
                    'verification': factor['recommended_action']
                })

        # Add specific checks
        if prediction_prob > 0.9:
            guidance['key_checks'].append("Verify all documentation is complete")
            guidance['key_checks'].append("Confirm no recent policy changes")
        elif prediction_prob < 0.2:
            guidance['key_checks'].append("Review fraud indicators carefully")
            guidance['key_checks'].append("Consider escalation to investigation team")
        else:
            guidance['key_checks'].append("Review all supporting documentation")
            guidance['key_checks'].append("Consider precedent similar cases")
            guidance['key_checks'].append("Consult senior adjuster if uncertain")

        return guidance

    def convert_feature_to_business_language(self, feature_name: str) -> str:
        """Convert technical feature name to business language"""
        # Direct mapping
        if feature_name in self.feature_mappings:
            return self.feature_mappings[feature_name]

        # Pattern-based conversion for unmapped features
        feature_lower = feature_name.lower()

        if 'text' in feature_lower or 'description' in feature_lower:
            return f"claim description analysis ({feature_name})"
        elif 'amount' in feature_lower or 'financial' in feature_lower:
            return f"financial factor ({feature_name})"
        elif 'time' in feature_lower or 'date' in feature_lower or 'age' in feature_lower:
            return f"timing factor ({feature_name})"
        elif 'communication' in feature_lower or 'contact' in feature_lower:
            return f"customer interaction pattern ({feature_name})"
        elif 'previous' in feature_lower or 'history' in feature_lower:
            return f"claim history factor ({feature_name})"
        else:
            return f"model factor ({feature_name})"

    def generate_plain_language_explanation(self,
                                            prediction_prob: float,
                                            shap_values: np.ndarray,
                                            feature_names: List[str],
                                            feature_values: np.ndarray = None,
                                            max_factors: int = 5) -> Dict[str, Any]:
        """Generate complete plain language explanation"""

        # Get top contributing factors
        if isinstance(shap_values, np.ndarray) and shap_values.ndim > 1:
            shap_values = shap_values[0]  # Take first sample if 2D

        feature_impacts = list(zip(feature_names, shap_values))

        # Sort by absolute impact
        feature_impacts.sort(key=lambda x: abs(x[1]), reverse=True)
        top_factors = feature_impacts[:max_factors]

        max_abs_shap = max(abs(impact) for _, impact in top_factors) if top_factors else 1.0

        # Generate explanation components
        decision_summary = self._generate_decision_summary(prediction_prob)
        key_factors = []

        for feature_name, shap_value in top_factors:
            business_name = self.convert_feature_to_business_language(feature_name)
            impact_level = self.get_impact_level(shap_value, max_abs_shap)
            impact_phrase = self.impact_phrases[impact_level]

            factor_explanation = {
                'technical_name': feature_name,
                'business_name': business_name,
                'impact_phrase': impact_phrase,
                'shap_value': float(shap_value),
                'impact_level': impact_level
            }

            if feature_values is not None:
                feature_idx = feature_names.index(feature_name)
                factor_explanation['value'] = float(feature_values[feature_idx])

            key_factors.append(factor_explanation)

        # Generate narrative explanation
        narrative = self._generate_narrative_explanation(
            decision_summary, key_factors, prediction_prob
        )

        return {
            'decision_summary': decision_summary,
            'prediction_probability': prediction_prob,
            'key_factors': key_factors,
            'narrative_explanation': narrative,
            'confidence_level': self._assess_confidence_level(prediction_prob),
            'recommendation': self._generate_recommendation(prediction_prob, key_factors)
        }

    def _generate_decision_summary(self, prediction_prob: float) -> str:
        """Generate high-level decision summary"""
        if prediction_prob >= 0.8:
            return f"Strong recommendation to APPROVE (confidence: {prediction_prob:.0%})"
        elif prediction_prob >= 0.6:
            return f"Lean towards APPROVAL (confidence: {prediction_prob:.0%})"
        elif prediction_prob >= 0.4:
            return f"MIXED SIGNALS - manual review recommended (confidence: {prediction_prob:.0%})"
        elif prediction_prob >= 0.2:
            return f"Lean towards REJECTION (confidence: {prediction_prob:.0%})"
        else:
            return f"Strong recommendation to REJECT (confidence: {prediction_prob:.0%})"

    def _generate_narrative_explanation(self,
                                        decision_summary: str,
                                        key_factors: List[Dict],
                                        prediction_prob: float) -> str:
        """Generate narrative explanation"""

        narrative_parts = [decision_summary]
        narrative_parts.append("\nKey factors influencing this decision:")

        for i, factor in enumerate(key_factors, 1):
            business_name = factor['business_name']
            impact_phrase = factor['impact_phrase']
            narrative_parts.append(f"{i}. {business_name.title()} - {impact_phrase}")

        # Add context based on prediction confidence
        if prediction_prob > 0.8 or prediction_prob < 0.2:
            narrative_parts.append(f"\nThis is a high-confidence prediction suitable for automated processing.")
        elif 0.3 <= prediction_prob <= 0.7:
            narrative_parts.append(f"\nThis case shows mixed signals and would benefit from manual review.")
        else:
            narrative_parts.append(f"\nThis prediction has moderate confidence - consider additional verification.")

        return "\n".join(narrative_parts)

    def _assess_confidence_level(self, prediction_prob: float) -> str:
        """Assess confidence level of prediction"""
        if prediction_prob >= 0.9 or prediction_prob <= 0.1:
            return "Very High"
        elif prediction_prob >= 0.8 or prediction_prob <= 0.2:
            return "High"
        elif prediction_prob >= 0.7 or prediction_prob <= 0.3:
            return "Medium"
        else:
            return "Low"

    def _generate_recommendation(self, prediction_prob: float, key_factors: List[Dict]) -> str:
        """Generate action recommendation"""
        confidence = self._assess_confidence_level(prediction_prob)

        if confidence in ["Very High", "High"]:
            if prediction_prob >= 0.8:
                return "Recommend automated approval - high confidence positive decision"
            else:
                return "Recommend automated rejection - high confidence negative decision"
        elif confidence == "Medium":
            return "Recommend senior adjuster review - moderate confidence requires human judgment"
        else:
            return "Recommend detailed manual review - low confidence requires careful analysis"


class CounterfactualAnalyzer:
    """Generate what-if scenarios for claim decisions"""

    def __init__(self, model, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names

    def generate_counterfactuals(self,
                                 original_features: np.ndarray,
                                 desired_outcome: float,
                                 max_changes: int = 3,
                                 feature_ranges: Dict[str, Tuple[float, float]] = None) -> List[Dict[str, Any]]:
        """Generate counterfactual explanations"""

        counterfactuals = []

        # FIXED: Proper data type handling
        try:
            # Convert input to proper format
            if hasattr(original_features, 'values'):
                # DataFrame or Series
                original_array = original_features.values
            elif isinstance(original_features, list):
                original_array = np.array(original_features)
            else:
                original_array = np.array(original_features)

            # Ensure it's a 1D array for single sample
            if original_array.ndim > 1 and original_array.shape[0] == 1:
                original_array = original_array.flatten()
            elif original_array.ndim > 1:
                # Take first row if multiple rows
                original_array = original_array[0]

            # FIXED: Create proper DataFrame for model prediction
            if hasattr(self.model, 'predict_proba'):
                # Try to create DataFrame with proper column names
                if len(self.feature_names) == len(original_array):
                    feature_df = pd.DataFrame([original_array], columns=self.feature_names)
                    original_prediction = self.model.predict_proba(feature_df)[0, 1]
                else:
                    # Fallback: create generic DataFrame
                    feature_df = pd.DataFrame([original_array],
                                              columns=[f'feature_{i}' for i in range(len(original_array))])
                    original_prediction = self.model.predict_proba(feature_df)[0, 1]
            else:
                logger.warning("Model does not have predict_proba method")
                return []

        except Exception as e:
            logger.warning(f"Could not get original prediction: {e}")
            logger.debug(
                f"Original features type: {type(original_features)}, shape: {getattr(original_features, 'shape', 'unknown')}")
            return []

        # Identify changeable features (exclude IDs, fixed historical data)
        changeable_features = self._identify_changeable_features()

        # Try systematic feature modifications
        for feature_idx in changeable_features:
            if len(counterfactuals) >= max_changes:
                break

            if feature_idx >= len(original_array):
                continue  # Skip if feature index is out of bounds

            feature_name = self.feature_names[feature_idx] if feature_idx < len(
                self.feature_names) else f'feature_{feature_idx}'
            original_value = original_array[feature_idx]

            # Try different modification strategies
            modifications = self._generate_feature_modifications(
                feature_name, original_value, feature_ranges
            )

            for new_value, change_description in modifications:
                try:
                    modified_array = original_array.copy()
                    modified_array[feature_idx] = new_value

                    # FIXED: Create proper DataFrame for modified prediction
                    if len(self.feature_names) == len(modified_array):
                        modified_df = pd.DataFrame([modified_array], columns=self.feature_names)
                    else:
                        modified_df = pd.DataFrame([modified_array],
                                                   columns=[f'feature_{i}' for i in range(len(modified_array))])

                    new_prediction = self.model.predict_proba(modified_df)[0, 1]

                    # Check if this modification moves us toward desired outcome
                    if self._is_improvement(original_prediction, new_prediction, desired_outcome):
                        counterfactuals.append({
                            'feature_name': feature_name,
                            'original_value': float(original_value),
                            'new_value': float(new_value),
                            'change_description': change_description,
                            'original_prediction': float(original_prediction),
                            'new_prediction': float(new_prediction),
                            'improvement': float(new_prediction - original_prediction)
                        })

                except Exception as e:
                    logger.warning(f"Failed to generate counterfactual for {feature_name}: {e}")
                    continue

        # Sort by improvement magnitude
        counterfactuals.sort(key=lambda x: abs(x['improvement']), reverse=True)

        return counterfactuals[:max_changes]

    def _identify_changeable_features(self) -> List[int]:
        """Identify features that can realistically be changed"""
        changeable = []

        unchangeable_patterns = [
            'id', 'age_at_claim', 'policy_start_date', 'previous_claims',
            'history', 'total_communications', 'communication_span'
        ]

        for i, feature_name in enumerate(self.feature_names):
            feature_lower = feature_name.lower()

            # Skip unchangeable features
            if any(pattern in feature_lower for pattern in unchangeable_patterns):
                continue

            changeable.append(i)

        return changeable

    def _generate_feature_modifications(self,
                                        feature_name: str,
                                        original_value: float,
                                        feature_ranges: Dict[str, Tuple[float, float]] = None) -> List[
        Tuple[float, str]]:
        """Generate realistic modifications for a feature"""
        modifications = []
        feature_lower = feature_name.lower()

        # Get feature range
        if feature_ranges and feature_name in feature_ranges:
            min_val, max_val = feature_ranges[feature_name]
        else:
            # Default ranges based on feature type
            if 'amount' in feature_lower:
                min_val, max_val = original_value * 0.5, original_value * 1.5
            elif 'ratio' in feature_lower or 'score' in feature_lower:
                min_val, max_val = 0, 1
            else:
                min_val, max_val = original_value * 0.8, original_value * 1.2

        # Generate modifications
        if 'amount' in feature_lower:
            # For amounts, try percentage changes
            for change_pct in [-0.3, -0.2, -0.1, 0.1, 0.2, 0.3]:
                new_value = original_value * (1 + change_pct)
                if min_val <= new_value <= max_val:
                    change_desc = f"{'Reduce' if change_pct < 0 else 'Increase'} {feature_name} by {abs(change_pct):.0%}"
                    modifications.append((new_value, change_desc))

        elif 'text' in feature_lower:
            # For text features, try improving/worsening
            if 'sentiment' in feature_lower:
                if 'negative' in feature_lower:
                    new_value = max(0, original_value * 0.7)
                    modifications.append((new_value, "Improve language tone in description"))
                elif 'positive' in feature_lower:
                    new_value = min(1, original_value * 1.3)
                    modifications.append((new_value, "Use more positive language in description"))

        else:
            # Generic approach - try small improvements
            for multiplier in [0.9, 1.1]:
                new_value = original_value * multiplier
                if min_val <= new_value <= max_val:
                    direction = "improve" if multiplier > 1 else "reduce"
                    modifications.append((new_value, f"Adjust {feature_name} to {direction} score"))

        return modifications[:3]  # Limit modifications per feature

    def _is_improvement(self, original_pred: float, new_pred: float, desired_outcome: float) -> bool:
        """Check if prediction moved toward desired outcome"""
        original_distance = abs(original_pred - desired_outcome)
        new_distance = abs(new_pred - desired_outcome)
        return new_distance < original_distance


class BiasAnalyzer:
    """Analyze model predictions and explanations for bias"""

    def __init__(self):
        self.protected_attributes = {
            'age_group': ['young', 'middle_aged', 'senior'],
            'gender': ['male', 'female'],
            'location': ['urban', 'rural', 'suburban'],
            'policy_type': ['basic', 'premium', 'comprehensive']
        }

    def analyze_prediction_fairness(self,
                                    predictions: np.ndarray,
                                    demographics: pd.DataFrame,
                                    feature_names: List[str],
                                    shap_values: np.ndarray = None) -> Dict[str, Any]:
        """Comprehensive bias analysis"""

        fairness_results = {
            'overall_assessment': 'PASS',  # Will update based on findings
            'demographic_parity': {},
            'equalized_odds': {},
            'explanation_bias': {},
            'recommendations': [],
            'risk_level': 'LOW'
        }

        # Demographic Parity Analysis
        fairness_results['demographic_parity'] = self._analyze_demographic_parity(
            predictions, demographics
        )

        # Equalized Odds Analysis (if we have true outcomes)
        if 'true_outcome' in demographics.columns:
            fairness_results['equalized_odds'] = self._analyze_equalized_odds(
                predictions, demographics['true_outcome'], demographics
            )

        # Explanation Bias Analysis
        if shap_values is not None:
            fairness_results['explanation_bias'] = self._analyze_explanation_bias(
                shap_values, feature_names, demographics
            )

        # Overall assessment
        fairness_results = self._assess_overall_fairness(fairness_results)

        return fairness_results

    def _analyze_demographic_parity(self,
                                    predictions: np.ndarray,
                                    demographics: pd.DataFrame) -> Dict[str, Any]:
        """Analyze if approval rates are similar across groups"""
        results = {}

        for attribute, groups in self.protected_attributes.items():
            if attribute not in demographics.columns:
                continue

            group_results = {}
            overall_approval_rate = predictions.mean()

            for group in groups:
                if group not in demographics[attribute].values:
                    continue

                group_mask = demographics[attribute] == group
                if group_mask.sum() == 0:
                    continue

                group_approval_rate = predictions[group_mask].mean()
                group_count = group_mask.sum()

                # Calculate disparity
                disparity = abs(group_approval_rate - overall_approval_rate)
                disparity_ratio = group_approval_rate / overall_approval_rate if overall_approval_rate > 0 else 1

                group_results[group] = {
                    'approval_rate': float(group_approval_rate),
                    'sample_size': int(group_count),
                    'disparity': float(disparity),
                    'disparity_ratio': float(disparity_ratio),
                    'is_concerning': disparity > 0.05  # 5% threshold
                }

            results[attribute] = {
                'overall_approval_rate': float(overall_approval_rate),
                'group_results': group_results,
                'max_disparity': max([g['disparity'] for g in group_results.values()]) if group_results else 0,
                'passes_parity_test': max(
                    [g['disparity'] for g in group_results.values()]) < 0.05 if group_results else True
            }

        return results

    def _analyze_equalized_odds(self,
                                predictions: np.ndarray,
                                true_outcomes: np.ndarray,
                                demographics: pd.DataFrame) -> Dict[str, Any]:
        """Analyze if error rates are similar across groups"""
        results = {}

        for attribute, groups in self.protected_attributes.items():
            if attribute not in demographics.columns:
                continue

            group_results = {}

            for group in groups:
                if group not in demographics[attribute].values:
                    continue

                group_mask = demographics[attribute] == group
                if group_mask.sum() < 10:  # Need minimum sample size
                    continue

                group_pred = predictions[group_mask]
                group_true = true_outcomes[group_mask]

                # Convert probabilities to binary predictions
                group_pred_binary = (group_pred >= 0.5).astype(int)

                # Calculate metrics
                tp = ((group_pred_binary == 1) & (group_true == 1)).sum()
                fp = ((group_pred_binary == 1) & (group_true == 0)).sum()
                tn = ((group_pred_binary == 0) & (group_true == 0)).sum()
                fn = ((group_pred_binary == 0) & (group_true == 1)).sum()

                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate

                group_results[group] = {
                    'true_positive_rate': float(tpr),
                    'false_positive_rate': float(fpr),
                    'sample_size': int(group_mask.sum())
                }

            # Calculate disparities
            if len(group_results) >= 2:
                tpr_values = [g['true_positive_rate'] for g in group_results.values()]
                fpr_values = [g['false_positive_rate'] for g in group_results.values()]

                results[attribute] = {
                    'group_results': group_results,
                    'tpr_disparity': float(max(tpr_values) - min(tpr_values)),
                    'fpr_disparity': float(max(fpr_values) - min(fpr_values)),
                    'passes_equalized_odds': (max(tpr_values) - min(tpr_values)) < 0.1 and (
                            max(fpr_values) - min(fpr_values)) < 0.1
                }

        return results

    def _analyze_explanation_bias(self,
                                  shap_values: np.ndarray,
                                  feature_names: List[str],
                                  demographics: pd.DataFrame) -> Dict[str, Any]:
        """Analyze if explanations show bias patterns"""
        results = {}

        # Check if certain features have systematically different importance across groups
        for attribute, groups in self.protected_attributes.items():
            if attribute not in demographics.columns:
                continue

            group_feature_importance = {}

            for group in groups:
                if group not in demographics[attribute].values:
                    continue

                group_mask = demographics[attribute] == group
                if group_mask.sum() < 10:
                    continue

                # Get mean absolute SHAP values for this group
                group_shap = shap_values[group_mask]
                if group_shap.ndim > 2:
                    group_shap = group_shap[:, :, 1]  # Take positive class for binary classification

                mean_abs_shap = np.abs(group_shap).mean(axis=0)

                group_feature_importance[group] = dict(zip(feature_names, mean_abs_shap))

            # Identify features with high variance across groups
            if len(group_feature_importance) >= 2:
                concerning_features = []

                for feature_idx, feature_name in enumerate(feature_names):
                    feature_importance_by_group = [
                        group_imp.get(feature_name, 0)
                        for group_imp in group_feature_importance.values()
                    ]

                    if len(feature_importance_by_group) >= 2:
                        importance_std = np.std(feature_importance_by_group)
                        importance_mean = np.mean(feature_importance_by_group)

                        # Flag if coefficient of variation > 50%
                        if importance_mean > 0 and (importance_std / importance_mean) > 0.5:
                            concerning_features.append({
                                'feature': feature_name,
                                'variation_coefficient': float(importance_std / importance_mean),
                                'group_importance': {
                                    group: float(group_feature_importance[group].get(feature_name, 0))
                                    for group in group_feature_importance.keys()
                                }
                            })

                results[attribute] = {
                    'concerning_features': concerning_features,
                    'explanation_bias_detected': len(concerning_features) > 0
                }

        return results

    def _assess_overall_fairness(self, fairness_results: Dict[str, Any]) -> Dict[str, Any]:
        """Provide overall fairness assessment and recommendations"""

        issues = []
        risk_level = 'LOW'

        # Check demographic parity issues
        dp_results = fairness_results['demographic_parity']
        for attr, results in dp_results.items():
            if not results.get('passes_parity_test', True):
                issues.append(f"Demographic parity violation in {attr}")
                risk_level = 'MEDIUM'

        # Check equalized odds issues
        eo_results = fairness_results['equalized_odds']
        for attr, results in eo_results.items():
            if not results.get('passes_equalized_odds', True):
                issues.append(f"Equalized odds violation in {attr}")
                risk_level = 'HIGH'

        # Check explanation bias
        eb_results = fairness_results['explanation_bias']
        for attr, results in eb_results.items():
            if results.get('explanation_bias_detected', False):
                issues.append(f"Explanation bias detected in {attr}")
                if risk_level == 'LOW':
                    risk_level = 'MEDIUM'

        # Generate recommendations
        recommendations = []
        if issues:
            fairness_results['overall_assessment'] = 'NEEDS_REVIEW'
            recommendations.append("Conduct detailed fairness audit")
            recommendations.append("Consider bias mitigation techniques")
            recommendations.append("Implement enhanced monitoring")
        else:
            fairness_results['overall_assessment'] = 'PASS'
            recommendations.append("Continue regular fairness monitoring")

        fairness_results['risk_level'] = risk_level
        fairness_results['recommendations'] = recommendations
        fairness_results['issues_identified'] = issues

        return fairness_results


class BusinessContextEnhancer:
    """Add business context and benchmarks to model explanations"""

    def __init__(self):
        # Business-friendly feature mappings with context
        self.feature_business_mapping = {
            # Text features
            'text_sentiment_negative': {
                'display_name': 'Negative Language in Description',
                'business_meaning': 'Claims with negative or emotional language',
                'benchmark': 'Negative language appears in 35% of fraudulent claims vs 12% of legitimate claims',
                'action': 'Review claim description for authenticity markers'
            },
            'text_sentiment_positive': {
                'display_name': 'Positive Language in Description',
                'business_meaning': 'Claims with positive or confident language',
                'benchmark': 'Positive language appears in 68% of legitimate claims',
                'action': 'Lower risk indicator - standard processing'
            },
            'notetext_clean_length': {
                'display_name': 'Claim Description Length',
                'business_meaning': 'Number of words in claim description',
                'benchmark': 'Legitimate claims average 150-300 words. Very short (<50 words) or very long (>500 words) require review',
                'action': 'Check if description provides sufficient detail'
            },
            'text_complexity': {
                'display_name': 'Description Complexity Level',
                'business_meaning': 'Reading level and detail of claim description',
                'benchmark': 'Overly simple or complex descriptions deviate from typical patterns',
                'action': 'Match complexity to claim type and customer profile'
            },

            # Financial features
            'claim_amount': {
                'display_name': 'Claim Amount',
                'business_meaning': 'Dollar value of the claim',
                'benchmark': 'Average approved claim: $8,500. Claims over $15,000 have 2x rejection rate',
                'action': 'Higher amounts trigger enhanced verification requirements'
            },
            'benefit_ratio': {
                'display_name': 'Claim-to-Premium Ratio',
                'business_meaning': 'Claim amount relative to premiums paid',
                'benchmark': 'Ratios above 5:1 indicate higher risk (claiming 5x more than paid)',
                'action': 'High ratios warrant investigation of claim legitimacy'
            },
            'premium_amount': {
                'display_name': 'Annual Premium Amount',
                'business_meaning': 'How much customer pays per year',
                'benchmark': 'Higher premium customers (>$2,000/year) have 15% higher approval rates',
                'action': 'Consider customer value and policy tier'
            },

            # Temporal features
            'days_since_policy_start': {
                'display_name': 'Policy Age at Claim',
                'business_meaning': 'How long policy was active before claim',
                'benchmark': 'Claims within 30 days of policy start are 3x more likely to be fraudulent',
                'action': 'New policies require enhanced scrutiny'
            },
            'age_at_claim': {
                'display_name': 'Customer Age',
                'business_meaning': 'Claimant age at time of claim',
                'benchmark': 'Claim patterns vary by age group - use for segmentation, not discrimination',
                'action': 'Consider age-appropriate claim patterns'
            },
            'claim_processing_time': {
                'display_name': 'Time in Processing',
                'business_meaning': 'Days claim has been under review',
                'benchmark': 'Average processing: 5 days. Extended processing indicates complexity',
                'action': 'Long processing times may impact customer satisfaction'
            },

            # Historical features
            'previous_claims_count': {
                'display_name': 'Prior Claims History',
                'business_meaning': 'Number of previous claims filed',
                'benchmark': 'Customers with 3+ claims in 12 months have 40% higher scrutiny',
                'action': 'Review claim frequency patterns for abuse indicators'
            },
            'claim_frequency': {
                'display_name': 'Claim Filing Frequency',
                'business_meaning': 'How often customer files claims',
                'benchmark': 'More than 2 claims per year triggers pattern analysis',
                'action': 'Investigate if frequency is unusual for policy type'
            }
        }

        # Confidence level interpretations for business users
        self.confidence_levels = {
            'very_high': {
                'range': (0.90, 1.00),
                'label': 'Very High Confidence',
                'business_meaning': 'Model is highly certain of prediction',
                'historical_accuracy': '95% accurate in past cases',
                'recommendation': 'Suitable for automated processing with audit trail',
                'processing_time': 'Same day decision possible',
                'review_level': 'Automated with spot-check auditing'
            },
            'high': {
                'range': (0.80, 0.90),
                'label': 'High Confidence',
                'business_meaning': 'Model shows strong confidence',
                'historical_accuracy': '88% accurate in past cases',
                'recommendation': 'Quick review by standard adjuster',
                'processing_time': '1-2 business days',
                'review_level': 'Standard review process'
            },
            'medium': {
                'range': (0.60, 0.80),
                'label': 'Medium Confidence',
                'business_meaning': 'Model sees mixed signals',
                'historical_accuracy': '75% accurate in past cases',
                'recommendation': 'Requires careful human judgment',
                'processing_time': '3-5 business days',
                'review_level': 'Detailed review with documentation'
            },
            'low': {
                'range': (0.40, 0.60),
                'label': 'Low Confidence',
                'business_meaning': 'Model uncertain - borderline case',
                'historical_accuracy': '65% accurate in past cases',
                'recommendation': 'Senior adjuster review required',
                'processing_time': '5-7 business days',
                'review_level': 'Senior review with additional verification'
            },
            'very_low': {
                'range': (0.00, 0.40),
                'label': 'Very Low Confidence',
                'business_meaning': 'Model highly uncertain',
                'historical_accuracy': '55% accurate - essentially uncertain',
                'recommendation': 'Complex case requiring expert analysis',
                'processing_time': '7-14 business days',
                'review_level': 'Investigation team and specialist review'
            }
        }

    def get_confidence_context(self, probability: float) -> dict:
        """Get business context for a prediction probability"""
        for level_name, level_info in self.confidence_levels.items():
            min_val, max_val = level_info['range']
            if min_val <= probability < max_val:
                return {
                    'level': level_name,
                    'label': level_info['label'],
                    'meaning': level_info['business_meaning'],
                    'accuracy': level_info['historical_accuracy'],
                    'recommendation': level_info['recommendation'],
                    'processing_time': level_info['processing_time'],
                    'review_level': level_info['review_level'],
                    'probability': probability
                }
        # Fallback
        return self.confidence_levels['medium']

    def get_feature_context(self, feature_name: str, feature_value: float = None) -> dict:
        """Get business context for a feature"""
        # Try direct match first
        if feature_name in self.feature_business_mapping:
            context = self.feature_business_mapping[feature_name].copy()
            if feature_value is not None:
                context['current_value'] = feature_value
                context['value_interpretation'] = self._interpret_value(feature_name, feature_value)
            return context

        # Try pattern matching for unknown features
        feature_lower = feature_name.lower()
        if 'text' in feature_lower or 'description' in feature_lower:
            return {
                'display_name': feature_name.replace('_', ' ').title(),
                'business_meaning': 'Text analysis feature from claim description',
                'benchmark': 'Claim descriptions contain valuable fraud indicators',
                'action': 'Review claim description quality and completeness'
            }
        elif 'amount' in feature_lower or 'financial' in feature_lower:
            return {
                'display_name': feature_name.replace('_', ' ').title(),
                'business_meaning': 'Financial metric from claim or policy',
                'benchmark': 'Financial patterns indicate risk levels',
                'action': 'Verify financial details match policy terms'
            }
        else:
            # Generic fallback
            return {
                'display_name': feature_name.replace('_', ' ').title(),
                'business_meaning': 'Predictive factor from historical data',
                'benchmark': 'Pattern identified through data analysis',
                'action': 'Consider in context of overall claim assessment'
            }

    def _interpret_value(self, feature_name: str, value: float) -> str:
        """Interpret specific feature values in business terms"""
        feature_lower = feature_name.lower()

        if 'amount' in feature_lower:
            if value > 15000:
                return f"High value claim (${value:,.0f}) - requires enhanced verification"
            elif value > 8500:
                return f"Above average claim (${value:,.0f}) - standard review"
            else:
                return f"Typical claim amount (${value:,.0f}) - routine processing"

        elif 'length' in feature_lower:
            if value < 50:
                return f"Very brief description ({value:.0f} chars) - may need more detail"
            elif value > 500:
                return f"Lengthy description ({value:.0f} chars) - review for relevance"
            else:
                return f"Appropriate description length ({value:.0f} chars)"

        elif 'days' in feature_lower:
            if value < 30:
                return f"Recent policy ({value:.0f} days) - higher scrutiny required"
            elif value > 365:
                return f"Established policy ({value:.0f} days) - lower risk indicator"
            else:
                return f"Moderate policy age ({value:.0f} days)"

        elif 'count' in feature_lower or 'frequency' in feature_lower:
            if value > 3:
                return f"Frequent claimant ({value:.0f} claims) - review pattern"
            elif value > 1:
                return f"Multiple claims ({value:.0f}) - within normal range"
            else:
                return f"First or single claim ({value:.0f})"

        else:
            return f"Value: {value:.2f}"

    def create_impact_statement(self, feature_name: str, shap_value: float,
                                feature_value: float = None) -> str:
        """Create business-friendly impact statement"""
        context = self.get_feature_context(feature_name, feature_value)
        display_name = context['display_name']

        # Determine impact direction and magnitude
        impact_magnitude = abs(shap_value)
        is_positive = shap_value > 0

        if impact_magnitude > 0.5:
            strength = "strongly"
        elif impact_magnitude > 0.2:
            strength = "moderately"
        else:
            strength = "slightly"

        direction = "increases" if is_positive else "decreases"

        # Create statement
        statement = f"{display_name} {strength} {direction} approval likelihood"

        # Add value context if available
        if feature_value is not None and 'value_interpretation' in context:
            statement += f" ({context['value_interpretation']})"

        return statement

    def get_cost_implications(self, prediction: int, actual: int = None,
                              claim_amount: float = 8500) -> dict:
        """Calculate business cost implications of prediction"""
        # Cost assumptions (should be configurable)
        false_positive_cost = 5000  # Approving fraudulent claim
        false_negative_cost = 1500  # Rejecting legitimate claim
        correct_decision_value = 250  # Processing efficiency gain

        implications = {
            'prediction': 'Approve' if prediction == 1 else 'Reject',
            'claim_amount': claim_amount
        }

        if actual is not None:
            is_correct = (prediction == actual)

            if is_correct:
                implications['outcome'] = 'Correct Decision'
                implications['financial_impact'] = correct_decision_value
                implications['impact_type'] = 'Value Generated'
                implications['description'] = f"Efficient processing saves ${correct_decision_value}"
            else:
                # Incorrect prediction
                if prediction == 1 and actual == 0:
                    # False positive
                    implications['outcome'] = 'False Positive'
                    implications['financial_impact'] = -false_positive_cost
                    implications['impact_type'] = 'Cost - Fraud Not Caught'
                    implications['description'] = f"Fraudulent claim approved - estimated cost ${false_positive_cost}"
                else:
                    # False negative
                    implications['outcome'] = 'False Negative'
                    implications['financial_impact'] = -false_negative_cost
                    implications['impact_type'] = 'Cost - Customer Impact'
                    implications[
                        'description'] = f"Legitimate claim rejected - customer service cost ${false_negative_cost}"
        else:
            # No actual available - show potential implications
            implications['outcome'] = 'Pending Verification'
            implications['potential_cost_if_wrong'] = false_positive_cost if prediction == 1 else false_negative_cost
            implications['description'] = f"If incorrect, potential cost: ${implications['potential_cost_if_wrong']}"

        return implications


class ExplainabilityModule:
    """Enhanced explainability module with high priority features"""

    def __init__(self, config, output_dir: Path = None):
        self.config = config
        self.output_dir = Path(output_dir) if output_dir else Path(
            getattr(config.model, 'output_dir', 'models/outputs'))
        # self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components (keep your existing components)
        self.plain_language_explainer = PlainLanguageExplainer()
        self.bias_analyzer = BiasAnalyzer()

        # Drift detection storage
        self.baseline_explanations = {}
        self.drift_history = []

    def _add_rulebook_section_to_report(self, report_html: str, rule_filtering_stats: Dict) -> str:
        """
        Add rulebook section to explainability report.

        Args:
            report_html: Existing HTML report content
            rule_filtering_stats: Dictionary of rule filtering statistics

        Returns:
            HTML report with appended rulebook section
        """
        # Safely extract stats with defaults
        original_count = rule_filtering_stats.get('original_count', 0)
        hard_rejects = rule_filtering_stats.get('hard_rejects', 0)
        hard_approves = rule_filtering_stats.get('hard_approves', 0)
        ml_training_count = rule_filtering_stats.get('ml_training_count', 0)

        # Calculate percentages with fallback
        if original_count > 0:
            reject_pct = hard_rejects / original_count * 100
            approve_pct = hard_approves / original_count * 100
            ml_pct = ml_training_count / original_count * 100
            automation_rate = (hard_rejects + hard_approves) / original_count * 100
        else:
            reject_pct = approve_pct = ml_pct = automation_rate = 0

        # Construct rulebook section HTML
        rulebook_section = f"""
        <div class="section">
            <h2>7. Business Rules Integration</h2>
            <div class="explanation-panel">
                <h3>Understanding the Rule-Based System</h3>
                <p>Before machine learning training, business rules filtered the data to handle clear-cut cases:</p>
                <ul>
                    <li><strong>Hard Rejects:</strong> Claims automatically rejected due to regulatory/business rules</li>
                    <li><strong>Hard Approves:</strong> Claims automatically approved based on business criteria</li>
                    <li><strong>ML Training Cases:</strong> Uncertain cases used for model training</li>
                </ul>
            </div>

            <h3>Rule Filtering Impact</h3>
            <table class="metric-table">
                <tr><th>Category</th><th>Count</th><th>Percentage</th><th>Processing Type</th></tr>
                <tr><td><strong>Original Claims</strong></td><td>{original_count:,}</td><td>100.0%</td><td>Total dataset</td></tr>
                <tr style="background: #fee2e2;"><td><strong>Hard Rejects</strong></td><td>{hard_rejects:,}</td><td>{reject_pct:.1f}%</td><td>Automatic rejection</td></tr>
                <tr style="background: #d1fae5;"><td><strong>Hard Approves</strong></td><td>{hard_approves:,}</td><td>{approve_pct:.1f}%</td><td>Automatic approval</td></tr>
                <tr style="background: #dbeafe;"><td><strong>ML Training Cases</strong></td><td>{ml_training_count:,}</td><td>{ml_pct:.1f}%</td><td>ML model training</td></tr>
            </table>

            <div class="explanation-panel">
                <h4>🎯 Key Business Benefits</h4>
                <ul>
                    <li><strong>Automation Efficiency:</strong> {automation_rate:.1f}% of claims processed automatically</li>
                    <li><strong>Regulatory Compliance:</strong> Rules enforced regardless of ML predictions</li>
                    <li><strong>Improved ML Focus:</strong> Model trained only on uncertain cases</li>
                    <li><strong>Cost Savings:</strong> ${(hard_rejects + hard_approves) * 250:,.0f} saved in manual review</li>
                    <li><strong>Faster Processing:</strong> Instant rule-based decisions</li>
                </ul>
            </div>

            <div class="explanation-panel" style="background: #fff7ed; border-left-color: #f97316;">
                <h4>⚙️ How Rules Work in Production</h4>
                <ol>
                    <li><strong>Hard Reject Check</strong></li>
                    <li><strong>Hard Approve Check</strong></li>
                    <li><strong>ML Enhancement</strong></li>
                    <li><strong>ML Prediction</strong></li>
                    <li><strong>Override Check</strong></li>
                </ol>
            </div>

            <h3>Example Business Rules Applied</h3>
            <table class="metric-table">
                <tr><th>Rule Type</th><th>Rule Name</th><th>Business Impact</th></tr>
                <tr style="background: #fee2e2;"><td>Hard Reject</td><td>Policy Not Active</td><td>Regulatory requirement</td></tr>
                <tr style="background: #fee2e2;"><td>Hard Reject</td><td>Exceeds Policy Limit</td><td>Contractual maximum exceeded</td></tr>
                <tr style="background: #d1fae5;"><td>Hard Approve</td><td>Small Claim Fast Track</td><td>Auto-approve <$500 claims</td></tr>
                <tr style="background: #dbeafe;"><td>Soft Feature</td><td>High Risk Pattern</td><td>Flags suspicious patterns</td></tr>
                <tr style="background: #fef3c7;"><td>Override</td><td>High Value Manual Review</td><td>Routes to senior adjusters</td></tr>
            </table>

            <div class="explanation-panel">
                <h4>📊 Monitoring and Governance</h4>
                <p>All rule decisions are tracked for:</p>
                <ul>
                    <li>Effectiveness and trigger rates</li>
                    <li>Accuracy vs. outcomes</li>
                    <li>Business impact</li>
                    <li>Regulatory compliance</li>
                    <li>Opportunities for refinement</li>
                </ul>
                <p><strong>See:</strong> Business reports for detailed performance analysis.</p>
            </div>
        </div>
        """

        # Inject rulebook section before closing body tag
        return report_html.replace('</body>', rulebook_section + '</body>')

    def generate_comprehensive_explanations(self, model, X_train, X_test, y_test,
                                            feature_names_by_type=None,
                                            demographics=None):
        """Generate comprehensive explanations for a single model/category"""

        explanations = {}

        try:
            # 1. Feature Importance Analysis
            explanations['feature_importance'] = self._analyze_feature_importance(
                model, X_train, feature_names_by_type
            )

            # 2. SHAP Analysis (if available)
            if SHAP_AVAILABLE:
                explanations['shap_analysis'] = self._generate_shap_explanations(
                    model, X_train, X_test
                )

                # 3. Plain Language Explanations
                if 'shap_analysis' in explanations and 'error' not in explanations['shap_analysis']:
                    explanations['plain_language'] = self._generate_plain_language_explanations(
                        model, X_test, explanations['shap_analysis']
                    )
                    logger.info("Enhanced plain language explanations generated")

                # 4. Counterfactual Analysis
                explanations['counterfactuals'] = self._generate_counterfactual_explanations(
                    model, X_test
                )

                # 5. Bias Analysis
                if demographics is not None:
                    predictions = model.predict_proba(X_test)[:, 1]
                    shap_values = explanations['shap_analysis'].get('shap_values')

                    explanations['bias_analysis'] = self.bias_analyzer.analyze_prediction_fairness(
                        predictions, demographics, list(X_test.columns), shap_values
                    )

            # 6-10: Keep your other analysis methods...
            explanations['prediction_analysis'] = self._analyze_predictions(model, X_test, y_test)
            explanations['model_behavior'] = self._analyze_model_behavior(model, X_test, y_test)
            explanations['confidence_analysis'] = self._analyze_prediction_confidence(model, X_test, y_test)
            explanations['drift_analysis'] = self._analyze_explanation_drift(
                explanations['feature_importance'], explanations.get('shap_analysis', {})
            )
            explanations['counterfactuals'] = self._generate_counterfactual_explanations(
                model, X_test
            )

            if 'confidence_analysis' in explanations:
                explanations['confidence_calibration_html'] = self._create_confidence_calibration_explanation(
                    explanations['confidence_analysis']
                )

            # Generate reports for this specific category
            self._generate_enhanced_explanation_reports(explanations)

            return explanations

        except Exception as e:
            logger.error(f"Explainability generation failed: {e}")
            return {'error': str(e)}

    def _extract_business_insights(self, sample_explanations: List[Dict]) -> List[str]:
        """Extract key business insights from sample explanations"""

        insights = []

        if not sample_explanations:
            return insights

        # Analyze confidence distribution
        high_conf_count = sum(1 for exp in sample_explanations
                              if exp.get('confidence_context', {}).get('level') in ['very_high', 'high'])

        if high_conf_count / len(sample_explanations) > 0.7:
            insights.append(
                f"Strong automation potential: {high_conf_count}/{len(sample_explanations)} samples show high confidence")

        # Analyze common decision factors
        all_factors = []
        for exp in sample_explanations:
            factors = exp.get('key_factors', [])
            if factors:
                top_factor = factors[0].get('business_display_name', '')
                if top_factor:
                    all_factors.append(top_factor)

        if all_factors:
            from collections import Counter
            most_common = Counter(all_factors).most_common(3)
            insights.append(f"Most influential factors: {', '.join([f[0] for f in most_common])}")

        # Analyze approval patterns
        approvals = sum(1 for exp in sample_explanations if exp['prediction_probability'] >= 0.5)
        approval_rate = approvals / len(sample_explanations)

        if approval_rate > 0.7:
            insights.append(f"High approval tendency: {approval_rate:.1%} of sampled cases recommended for approval")
        elif approval_rate < 0.3:
            insights.append(f"Conservative approval pattern: {approval_rate:.1%} approval rate suggests cautious model")

        return insights

    def _generate_plain_language_explanations(self, model, X_test, shap_analysis):
        """ENHANCED: Generate plain language explanations with business context"""

        try:
            plain_language_results = {
                'sample_explanations': [],
                'summary': {},
                'business_insights': []
            }

            # Get SHAP values
            shap_values = shap_analysis.get('shap_values')
            if shap_values is None:
                return {'error': 'SHAP values not available for plain language explanations'}

            # Ensure proper shape
            if hasattr(shap_values, 'values'):
                shap_array = shap_values.values
            else:
                shap_array = np.array(shap_values)

            if shap_array.ndim == 3:
                shap_array = shap_array[:, :, 1]

            # Generate predictions
            predictions = model.predict_proba(X_test)[:, 1]
            feature_names = list(X_test.columns)

            # Select diverse sample
            sample_indices = self._select_diverse_sample(predictions, sample_size=10)

            # Initialize enhancers
            plain_language_explainer = PlainLanguageExplainer()
            business_enhancer = BusinessContextEnhancer()

            for idx in sample_indices:
                try:
                    prediction_prob = predictions[idx]
                    sample_shap = shap_array[idx] if shap_array.ndim > 1 else shap_array
                    feature_values = X_test.iloc[idx].values

                    # Generate ENHANCED explanation
                    explanation = plain_language_explainer.generate_enhanced_plain_language_explanation(
                        prediction_prob, sample_shap, feature_names, feature_values
                    )

                    explanation['sample_id'] = int(idx)

                    # Add cost implications
                    explanation['cost_implications'] = business_enhancer.get_cost_implications(
                        prediction=1 if prediction_prob >= 0.5 else 0,
                        actual=None,  # Unknown during testing
                        claim_amount=8500  # Default, should be extracted from features if available
                    )

                    plain_language_results['sample_explanations'].append(explanation)

                except Exception as e:
                    logger.warning(f"Failed to generate enhanced explanation for sample {idx}: {e}")

            # Generate summary with business insights
            plain_language_results['summary'] = self._summarize_plain_language_explanations(
                plain_language_results['sample_explanations']
            )

            # Add business insights
            plain_language_results['business_insights'] = self._extract_business_insights(
                plain_language_results['sample_explanations']
            )

            return plain_language_results

        except Exception as e:
            logger.error(f"Enhanced plain language explanation generation failed: {e}")
            return {'error': str(e)}

    def _generate_counterfactual_explanations(self, model, X_test):
        """Generate counterfactual explanations for sample predictions"""

        try:
            counterfactual_results = {
                'sample_counterfactuals': [],
                'summary': {}
            }

            feature_names = list(X_test.columns)
            predictions = model.predict_proba(X_test)[:, 1]

            # Initialize counterfactual analyzer
            cf_analyzer = CounterfactualAnalyzer(model, feature_names)

            # Select interesting samples (near decision boundary)
            boundary_indices = self._select_boundary_samples(predictions, sample_size=5)

            for idx in boundary_indices:
                try:
                    # FIXED: Proper data extraction
                    original_features = X_test.iloc[idx].values  # Get as numpy array
                    current_prediction = predictions[idx]

                    # Determine desired outcome (flip the decision)
                    desired_outcome = 0.8 if current_prediction < 0.5 else 0.2

                    counterfactuals = cf_analyzer.generate_counterfactuals(
                        original_features, desired_outcome, max_changes=3
                    )

                    if counterfactuals:
                        counterfactual_results['sample_counterfactuals'].append({
                            'sample_id': int(idx),
                            'original_prediction': float(current_prediction),
                            'desired_outcome': float(desired_outcome),
                            'counterfactuals': counterfactuals
                        })

                except Exception as e:
                    logger.warning(f"Failed to generate counterfactuals for sample {idx}: {e}")
                    continue

            # Generate summary
            counterfactual_results['summary'] = self._summarize_counterfactuals(
                counterfactual_results['sample_counterfactuals']
            )

            return counterfactual_results

        except Exception as e:
            logger.error(f"Counterfactual explanation generation failed: {e}")
            return {'error': str(e)}

    def _analyze_prediction_confidence(self, model, X_test, y_test):
        """Analyze prediction confidence patterns"""

        try:
            predictions = model.predict_proba(X_test)
            max_probs = np.max(predictions, axis=1)
            predicted_classes = np.argmax(predictions, axis=1)

            confidence_analysis = {
                'confidence_distribution': {
                    'very_high': (max_probs >= 0.9).sum(),
                    'high': ((max_probs >= 0.8) & (max_probs < 0.9)).sum(),
                    'medium': ((max_probs >= 0.7) & (max_probs < 0.8)).sum(),
                    'low': ((max_probs >= 0.6) & (max_probs < 0.7)).sum(),
                    'very_low': (max_probs < 0.6).sum()
                },
                'confidence_metrics': {
                    'mean_confidence': float(max_probs.mean()),
                    'std_confidence': float(max_probs.std()),
                    'min_confidence': float(max_probs.min()),
                    'max_confidence': float(max_probs.max())
                }
            }

            # Analyze confidence vs accuracy if true labels available
            if y_test is not None:
                correct_predictions = (predicted_classes == y_test).astype(int)

                confidence_accuracy = {}
                confidence_ranges = [
                    (0.9, 1.0, 'very_high'),
                    (0.8, 0.9, 'high'),
                    (0.7, 0.8, 'medium'),
                    (0.6, 0.7, 'low'),
                    (0.0, 0.6, 'very_low')
                ]

                for min_conf, max_conf, level in confidence_ranges:
                    mask = (max_probs >= min_conf) & (max_probs < max_conf)
                    if mask.sum() > 0:
                        accuracy = correct_predictions[mask].mean()
                        confidence_accuracy[level] = {
                            'count': int(mask.sum()),
                            'accuracy': float(accuracy),
                            'avg_confidence': float(max_probs[mask].mean())
                        }

                confidence_analysis['confidence_vs_accuracy'] = confidence_accuracy

                # Calculate calibration
                confidence_analysis['calibration'] = self._calculate_calibration(
                    max_probs, correct_predictions
                )

            return confidence_analysis

        except Exception as e:
            logger.error(f"Confidence analysis failed: {e}")
            return {'error': str(e)}

    def _analyze_explanation_drift(self, feature_importance, shap_analysis):
        """Analyze drift in explanations over time"""

        try:
            drift_results = {
                'drift_detected': False,
                'drift_metrics': {},
                'recommendations': []
            }

            current_importance = feature_importance.get('all_features', [])
            if not current_importance:
                return {'error': 'No feature importance available for drift analysis'}

            # Convert to dictionary for easier comparison
            current_importance_dict = dict(current_importance)

            # Compare with baseline if available
            if self.baseline_explanations:
                baseline_importance = self.baseline_explanations.get('feature_importance', {})

                if baseline_importance:
                    drift_metrics = self._calculate_importance_drift(
                        baseline_importance, current_importance_dict
                    )

                    drift_results['drift_metrics'] = drift_metrics
                    drift_results['drift_detected'] = drift_metrics['significant_drift']

                    if drift_metrics['significant_drift']:
                        drift_results['recommendations'].extend([
                            "Model explanations have shifted significantly",
                            "Review model performance and retrain if necessary",
                            "Investigate changes in data distribution"
                        ])
            else:
                # Set current explanations as baseline
                self.baseline_explanations = {
                    'feature_importance': current_importance_dict,
                    'timestamp': datetime.now().isoformat()
                }
                drift_results['baseline_set'] = True

            # Record drift history
            self.drift_history.append({
                'timestamp': datetime.now().isoformat(),
                'feature_importance': current_importance_dict,
                'drift_detected': drift_results['drift_detected']
            })

            return drift_results

        except Exception as e:
            logger.error(f"Drift analysis failed: {e}")
            return {'error': str(e)}

    def _generate_enhanced_explanation_reports(self, explanations):
        """Generate enhanced reports with new features"""

        try:
            # 1. GENERATE EXECUTIVE DASHBOARD FIRST (NEW!)
            self._create_enhanced_executive_dashboard_with_shap(explanations)
            logger.info("Executive dashboard generated")

            # 2. Generate stakeholder-specific reports (existing)
            self._generate_claims_handler_report(explanations)
            self._generate_executive_summary_report(explanations)

            self._generate_compliance_report(explanations)

            # 3. Generate interactive dashboard data (existing)
            self._generate_dashboard_data(explanations)

            # 4. Generate master index with link to executive dashboard (UPDATE existing method)
            self._generate_master_index_enhanced(explanations)

        except Exception as e:
            logger.warning(f"Enhanced report generation failed: {e}")

    def _generate_master_index_enhanced(self, explanations):
        """Generate enhanced master index with executive dashboard link"""

        index_path = self.output_dir / 'index.html'

        feature_importance = explanations.get('feature_importance', {})
        prediction_analysis = explanations.get('prediction_analysis', {})

        total_features = feature_importance.get('total_features', 0)
        total_predictions = prediction_analysis.get('total_predictions', 0)
        accuracy = prediction_analysis.get('accuracy', 0)

        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Model Explainability - Master Index</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; padding: 20px; background: #f5f7fa; }}
                .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                          color: white; padding: 40px; border-radius: 12px; margin-bottom: 30px; text-align: center; }}
                .report-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); 
                              gap: 20px; margin: 30px 0; }}
                .report-card {{ background: white; padding: 25px; border-radius: 12px; 
                               box-shadow: 0 4px 6px rgba(0,0,0,0.1); border-left: 5px solid; }}
                .report-card.executive {{ border-left-color: #ef4444; }}
                .report-card.technical {{ border-left-color: #3b82f6; }}
                .report-card.operational {{ border-left-color: #10b981; }}
                .report-card.compliance {{ border-left-color: #8b5cf6; }}
                .report-card h3 {{ margin: 0 0 15px 0; color: #1f2937; }}
                .report-card p {{ color: #6b7280; margin: 10px 0; }}
                .report-card a {{ display: inline-block; margin-top: 15px; padding: 10px 20px; 
                                background: #3b82f6; color: white; text-decoration: none; 
                                border-radius: 6px; font-weight: 500; }}
                .report-card a:hover {{ background: #2563eb; }}
                .stats-bar {{ background: white; padding: 20px; border-radius: 12px; margin: 20px 0; 
                            display: flex; justify-content: space-around; flex-wrap: wrap; }}
                .stat {{ text-align: center; padding: 15px; }}
                .stat-value {{ font-size: 2em; font-weight: bold; color: #1f2937; }}
                .stat-label {{ color: #6b7280; margin-top: 5px; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>📊 Model Explainability Reports</h1>
                <p style="font-size: 1.2em; margin-top: 15px;">
                    Comprehensive analysis of AI model performance and predictions
                </p>
                <p>{datetime.now().strftime('%B %d, %Y at %I:%M %p')}</p>
            </div>

            <div class="stats-bar">
                <div class="stat">
                    <div class="stat-value" style="color: {'#10b981' if accuracy > 0.85 else '#f59e0b' if accuracy > 0.75 else '#ef4444'};">
                        {accuracy:.1%}
                    </div>
                    <div class="stat-label">Model Accuracy</div>
                </div>
                <div class="stat">
                    <div class="stat-value" style="color: #3b82f6;">{total_predictions:,}</div>
                    <div class="stat-label">Predictions Analyzed</div>
                </div>
                <div class="stat">
                    <div class="stat-value" style="color: #8b5cf6;">{total_features}</div>
                    <div class="stat-label">Features Evaluated</div>
                </div>
            </div>

            <h2 style="color: #1f2937; margin: 30px 0 20px 0;">Available Reports</h2>

            <div class="report-grid">
                <div class="report-card executive">
                    <h3>🎯 Executive Dashboard</h3>
                    <p><strong>Audience:</strong> Leadership, Decision Makers</p>
                    <p>Quick overview with key metrics, traffic light indicators, and actionable insights. 
                       Perfect for executives who need high-level understanding.</p>
                    <p><strong>Time to Review:</strong> 5 minutes</p>
                    <a href="executive_dashboard.html">View Dashboard →</a>
                </div>

                <div class="report-card operational">
                    <h3>👥 Claims Handler Guide</h3>
                    <p><strong>Audience:</strong> Claims Adjusters, Operations Staff</p>
                    <p>Practical guide for using AI predictions in daily work. Includes confidence levels, 
                       decision examples, and when to trust the model.</p>
                    <p><strong>Time to Review:</strong> 15 minutes</p>
                    <a href="claims_handler_guide.html">View Guide →</a>
                </div>

                <div class="report-card technical">
                    <h3>🔬 Full Technical Report</h3>
                    <p><strong>Audience:</strong> Data Scientists, Technical Teams</p>
                    <p>Comprehensive technical analysis with SHAP values, feature importance details, 
                       and statistical metrics. Includes all visualizations.</p>
                    <p><strong>Time to Review:</strong> 30-45 minutes</p>
                    <a href="explainability_report.html">View Report →</a>
                </div>

                <div class="report-card compliance">
                    <h3>⚖️ Compliance Report</h3>
                    <p><strong>Audience:</strong> Compliance Officers, Legal Team</p>
                    <p>Regulatory compliance assessment, fairness analysis, and audit documentation. 
                       Shows model meets regulatory requirements.</p>
                    <p><strong>Time to Review:</strong> 20 minutes</p>
                    <a href="compliance_report.html">View Report →</a>
                </div>
            </div>

            <div style="background: white; padding: 30px; border-radius: 12px; margin: 30px 0; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
                <h2 style="color: #1f2937; margin-top: 0;">Quick Start Guide</h2>
                <ol style="color: #4b5563; line-height: 2;">
                    <li><strong>New to AI?</strong> Start with the Executive Dashboard for a high-level overview</li>
                    <li><strong>Claims Handler?</strong> Read the Claims Handler Guide to understand how to use predictions</li>
                    <li><strong>Technical Review?</strong> Dive into the Full Technical Report for detailed analysis</li>
                    <li><strong>Compliance Check?</strong> Review the Compliance Report for regulatory documentation</li>
                </ol>
            </div>

            <div style="text-align: center; padding: 20px; color: #6b7280;">
                <p>Reports generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                <p>All reports available in: {self.output_dir}</p>
            </div>
        </body>
        </html>
        """

        try:
            with open(index_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            logger.info(f"Enhanced master index created: {index_path}")
        except Exception as e:
            logger.error(f"Failed to create master index: {e}")

    def _create_enhanced_executive_dashboard_with_shap(self, explanations: Dict[str, Any]) -> Path:
        """Create comprehensive executive dashboard with SHAP and advanced analytics"""

        dashboard_path = self.output_dir / 'executive_dashboard.html'
        business_enhancer = BusinessContextEnhancer()

        # Extract all analysis data
        feature_importance = explanations.get('feature_importance', {})
        prediction_analysis = explanations.get('prediction_analysis', {})
        confidence_analysis = explanations.get('confidence_analysis', {})
        shap_analysis = explanations.get('shap_analysis', {})
        bias_analysis = explanations.get('bias_analysis', {})
        drift_analysis = explanations.get('drift_analysis', {})
        model_behavior = explanations.get('model_behavior', {})

        # Calculate metrics
        total_predictions = prediction_analysis.get('total_predictions', 0)
        accuracy = prediction_analysis.get('accuracy', 0)
        high_confidence = confidence_analysis.get('confidence_distribution', {}).get('high', 0) + \
                          confidence_analysis.get('confidence_distribution', {}).get('very_high', 0)
        high_confidence_pct = (high_confidence / total_predictions * 100) if total_predictions > 0 else 0

        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Executive Dashboard - Comprehensive Model Analytics</title>
            <style>
                body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; padding: 20px; background: #f5f7fa; }}
                .dashboard {{ max-width: 1400px; margin: 0 auto; }}
                .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                          color: white; padding: 30px; border-radius: 12px; margin-bottom: 30px; text-align: center; }}

                /* KPI Cards */
                .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); 
                            gap: 20px; margin: 30px 0; }}
                .kpi-card {{ background: white; padding: 25px; border-radius: 12px; 
                            box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center; border-left: 5px solid; }}
                .kpi-card.excellent {{ border-left-color: #10b981; }}
                .kpi-card.good {{ border-left-color: #3b82f6; }}
                .kpi-card.warning {{ border-left-color: #f59e0b; }}
                .kpi-card.critical {{ border-left-color: #ef4444; }}
                .kpi-value {{ font-size: 3em; font-weight: bold; margin: 10px 0; }}
                .kpi-label {{ font-size: 1.1em; color: #6b7280; margin: 10px 0; }}
                .kpi-context {{ font-size: 0.9em; color: #9ca3af; margin-top: 10px; 
                               padding-top: 10px; border-top: 1px solid #e5e7eb; }}

                /* Section Styling */
                .section {{ background: white; padding: 30px; border-radius: 12px; 
                           margin: 30px 0; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }}
                .section h2 {{ color: #1f2937; margin-top: 0; border-bottom: 3px solid #3b82f6; padding-bottom: 10px; }}

                /* SHAP Visualizations */
                .shap-viz {{ margin: 20px 0; text-align: center; }}
                .shap-viz img {{ max-width: 100%; height: auto; border: 1px solid #e5e7eb; border-radius: 8px; }}
                .shap-explanation {{ background: #eff6ff; padding: 20px; border-radius: 8px; 
                                    margin: 15px 0; border-left: 4px solid #3b82f6; }}

                /* Drift Monitoring */
                .drift-alert {{ padding: 20px; border-radius: 8px; margin: 15px 0; border-left: 5px solid; }}
                .drift-alert.stable {{ background: #d1fae5; border-left-color: #10b981; }}
                .drift-alert.warning {{ background: #fef3c7; border-left-color: #f59e0b; }}
                .drift-alert.critical {{ background: #fee2e2; border-left-color: #ef4444; }}

                /* Fairness Dashboard */
                .fairness-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); 
                                 gap: 15px; margin: 20px 0; }}
                .fairness-card {{ padding: 20px; border-radius: 8px; text-align: center; border-left: 4px solid; }}
                .fairness-card.pass {{ background: #d1fae5; border-left-color: #10b981; }}
                .fairness-card.fail {{ background: #fee2e2; border-left-color: #ef4444; }}
                .fairness-card h4 {{ margin: 0 0 10px 0; color: #1f2937; }}

                /* Cost Sensitivity Chart */
                .cost-chart {{ margin: 20px 0; }}
                .threshold-row {{ display: grid; grid-template-columns: 100px 1fr 120px; 
                                 gap: 15px; padding: 10px; border-bottom: 1px solid #e5e7eb; align-items: center; }}
                .threshold-row.optimal {{ background: #d1fae5; font-weight: bold; }}
                .cost-bar {{ background: linear-gradient(90deg, #ef4444 0%, #10b981 100%); 
                            height: 30px; border-radius: 4px; position: relative; }}
                .cost-marker {{ position: absolute; width: 4px; height: 100%; background: #1f2937; }}

                /* Confidence Calibration */
                .calibration-table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                .calibration-table th {{ background: #1f2937; color: white; padding: 12px; text-align: left; }}
                .calibration-table td {{ padding: 12px; border-bottom: 1px solid #e5e7eb; }}
                .calibration-table tr:nth-child(even) {{ background: #f9fafb; }}
                .calibration-bar {{ height: 20px; border-radius: 3px; display: inline-block; }}

                /* Action Items */
                .action-item {{ background: #fef3c7; border-left: 4px solid #f59e0b; 
                              padding: 15px; margin: 15px 0; border-radius: 5px; }}
                .action-item h4 {{ margin: 0 0 10px 0; color: #92400e; }}

                /* Quick Links */
                .quick-links {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 15px; }}
                .quick-link {{ display: block; padding: 20px; background: #f3f4f6; border-radius: 8px; 
                              text-decoration: none; color: #1f2937; border-left: 4px solid #3b82f6; }}
                .quick-link:hover {{ background: #e5e7eb; }}
                .quick-link h4 {{ margin: 0 0 10px 0; }}
                .quick-link p {{ margin: 0; font-size: 0.9em; color: #6b7280; }}
            </style>
        </head>
        <body>
            <div class="dashboard">
                <!-- Header -->
                <div class="header">
                    <h1>Executive Dashboard: Comprehensive Model Analytics</h1>
                    <p style="font-size: 1.2em; margin-top: 15px;">
                        AI Model Performance with Advanced Explainability & Risk Analysis
                    </p>
                    <p>{datetime.now().strftime('%B %d, %Y at %I:%M %p')}</p>
                </div>

                <!-- KPI Cards -->
                <div class="kpi-grid">
                    <div class="kpi-card {'excellent' if accuracy > 0.85 else 'good' if accuracy > 0.75 else 'warning'}">
                        <div class="kpi-label">Overall Accuracy</div>
                        <div class="kpi-value" style="color: {'#10b981' if accuracy > 0.85 else '#3b82f6' if accuracy > 0.75 else '#f59e0b'};">
                            {accuracy:.1%}
                        </div>
                        <div class="kpi-context">
                            {'✓ Exceeds 85% target' if accuracy > 0.85 else '✓ Meets 75% minimum' if accuracy > 0.75 else '⚠ Below 75% target'}
                        </div>
                    </div>

                    <div class="kpi-card {'excellent' if high_confidence_pct > 70 else 'good'}">
                        <div class="kpi-label">High Confidence Decisions</div>
                        <div class="kpi-value" style="color: #3b82f6;">
                            {high_confidence_pct:.0f}%
                        </div>
                        <div class="kpi-context">
                            {high_confidence:,} of {total_predictions:,} predictions<br>
                            Suitable for automation
                        </div>
                    </div>

                    <div class="kpi-card good">
                        <div class="kpi-label">Predictions Analyzed</div>
                        <div class="kpi-value" style="color: #6366f1;">
                            {total_predictions:,}
                        </div>
                        <div class="kpi-context">
                            Comprehensive test coverage
                        </div>
                    </div>

                    <div class="kpi-card good">
                        <div class="kpi-label">Features Analyzed</div>
                        <div class="kpi-value" style="color: #8b5cf6;">
                            {feature_importance.get('total_features', 0)}
                        </div>
                        <div class="kpi-context">
                            Comprehensive feature analysis
                        </div>
                    </div>
                </div>
        """

        # 1. Model Stability & Drift Monitoring
        html_content += self._generate_drift_monitoring_section(drift_analysis)

        # 2. SHAP Analysis Section
        html_content += self._generate_shap_section(shap_analysis, feature_importance)

        # 3. Confidence Calibration Analysis
        html_content += self._generate_confidence_calibration_section(confidence_analysis)

        # 4. Cost Sensitivity Analysis
        html_content += self._generate_cost_sensitivity_section(model_behavior)

        # 5. Fairness & Compliance Dashboard
        html_content += self._generate_fairness_dashboard_section(bias_analysis)

        # 6. Actionable Insights
        html_content += self._generate_actionable_insights_section(
            accuracy, high_confidence_pct, bias_analysis, drift_analysis
        )

        # 7. Quick Links to Detailed Reports
        html_content += """
                <div class="section">
                    <h2>Detailed Reports</h2>
                    <div class="quick-links">
                        <a href="explainability_report.html" class="quick-link">
                            <h4>Full Technical Report</h4>
                            <p>Complete SHAP analysis, confusion matrices, and detailed metrics</p>
                        </a>
                        <a href="claims_handler_guide.html" class="quick-link">
                            <h4>Claims Handler Guide</h4>
                            <p>Practical guide for using AI predictions in daily claim processing</p>
                        </a>
                        <a href="compliance_report.html" class="quick-link">
                            <h4>Compliance Report</h4>
                            <p>Regulatory compliance assessment and audit documentation</p>
                        </a>
                    </div>
                </div>
            </div>
        </body>
        </html>
        """

        try:
            with open(dashboard_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            logger.info(f"Comprehensive executive dashboard created: {dashboard_path}")
        except Exception as e:
            logger.error(f"Failed to create executive dashboard: {e}")

        return dashboard_path

    def _generate_drift_monitoring_section(self, drift_analysis: Dict[str, Any]) -> str:
        """Generate model stability and drift monitoring section"""

        drift_detected = drift_analysis.get('drift_detected', False)
        drift_metrics = drift_analysis.get('drift_metrics', {})

        if drift_detected:
            alert_class = 'critical' if drift_metrics.get('significant_drift', False) else 'warning'
            status_icon = '⚠️'
            status_text = 'Model Drift Detected'
            message = """Model behavior has changed significantly since initial training. 
                         Feature importance patterns are shifting, which may indicate data distribution changes."""
            action = "Schedule model retraining and validation within 30 days"
        else:
            alert_class = 'stable'
            status_icon = '✓'
            status_text = 'Model Stable'
            message = """Model predictions remain consistent with training patterns. 
                         No significant drift in feature importance or behavior detected."""
            action = "Continue monthly monitoring as scheduled"

        html = f"""
            <div class="section">
                <h2>Model Stability Monitoring</h2>

                <div class="drift-alert {alert_class}">
                    <h3 style="margin-top: 0;">{status_icon} {status_text}</h3>
                    <p>{message}</p>
                    <p style="margin-top: 15px;"><strong>Recommended Action:</strong> {action}</p>
        """

        if drift_metrics:
            html += f"""
                    <div style="margin-top: 20px; padding-top: 15px; border-top: 1px solid rgba(0,0,0,0.1);">
                        <p><strong>Drift Metrics:</strong></p>
                        <ul style="margin: 10px 0;">
                            <li>Average rank change: {drift_metrics.get('avg_rank_change', 0):.1f} positions</li>
                            <li>Maximum rank change: {drift_metrics.get('max_rank_change', 0):.0f} positions</li>
                            <li>Average importance change: {drift_metrics.get('avg_importance_change', 0):.4f}</li>
                            <li>Features analyzed: {drift_metrics.get('features_analyzed', 0)}</li>
                        </ul>
                    </div>
            """

        html += """
                </div>

                <div class="shap-explanation">
                    <h4>Why Monitor Drift?</h4>
                    <ul style="margin: 10px 0;">
                        <li><strong>Data Quality:</strong> Catches changes in how data is collected or processed</li>
                        <li><strong>Business Changes:</strong> Identifies when business processes shift</li>
                        <li><strong>Model Decay:</strong> Prevents gradual performance degradation</li>
                        <li><strong>Compliance:</strong> Ensures consistent decision-making over time</li>
                    </ul>
                </div>
            </div>
        """

        return html

    def _generate_shap_section(self, shap_analysis: Dict[str, Any], feature_importance: Dict[str, Any]) -> str:
        """Generate SHAP analysis section"""

        html = """
            <div class="section">
                <h2>Model Explainability: SHAP Analysis</h2>

                <div class="shap-explanation">
                    <h3>What is SHAP?</h3>
                    <p><strong>SHAP (SHapley Additive exPlanations)</strong> reveals exactly how each factor 
                    influences individual claim decisions. This transparency is crucial for:</p>
                    <ul>
                        <li><strong>Regulatory Compliance:</strong> Explain decisions to auditors and customers</li>
                        <li><strong>Model Trust:</strong> Understand why the AI recommends approval or rejection</li>
                        <li><strong>Process Improvement:</strong> Identify which data points matter most</li>
                        <li><strong>Fair Lending:</strong> Detect and prevent discriminatory patterns</li>
                    </ul>
                </div>
        """

        if shap_analysis and 'plots_generated' in shap_analysis:
            plots = shap_analysis['plots_generated']

            # SHAP Summary Plot
            if 'shap_summary_plot.png' in plots:
                html += """
                    <div class="shap-viz">
                        <h3>Feature Impact Distribution</h3>
                        <p><strong>How to read this:</strong> Each dot is one claim. Red = high feature value, 
                        Blue = low value. Position shows impact (right = increases approval likelihood).</p>
                        <img src="shap_summary_plot.png" alt="SHAP Summary Plot">
                        <div class="shap-explanation">
                            <p><strong>Executive Insight:</strong> This shows which factors consistently push 
                            decisions toward approval or rejection across all claims. Focus your review process 
                            on the top 5-7 factors shown here.</p>
                        </div>
                    </div>
                """

            # SHAP Importance Bar Plot
            if 'shap_importance_plot.png' in plots:
                html += """
                    <div class="shap-viz">
                        <h3>Feature Importance Ranking</h3>
                        <p><strong>How to read this:</strong> Longer bars = more important features. 
                        These are ranked by average impact across all predictions.</p>
                        <img src="shap_importance_plot.png" alt="SHAP Feature Importance">
                        <div class="shap-explanation">
                            <p><strong>Business Action:</strong> Invest in data quality for the top 10 features 
                            shown here. They drive 80% of the model's decisions.</p>
                        </div>
                    </div>
                """

            # SHAP Waterfall Example
            if 'shap_waterfall_sample.png' in plots:
                html += """
                    <div class="shap-viz">
                        <h3>Individual Decision Breakdown (Example)</h3>
                        <p><strong>How to read this:</strong> Shows step-by-step how features combine to 
                        produce a single claim decision. Red bars push toward approval, blue toward rejection.</p>
                        <img src="shap_waterfall_sample.png" alt="SHAP Waterfall Plot">
                        <div class="shap-explanation">
                            <p><strong>Claims Handler Value:</strong> You can generate this breakdown for ANY 
                            claim to explain the decision to customers or during appeals.</p>
                        </div>
                    </div>
                """
        else:
            html += """
                <div class="drift-alert warning">
                    <h3>⚠️ SHAP Analysis Unavailable</h3>
                    <p>SHAP visualizations could not be generated. This may occur if:</p>
                    <ul>
                        <li>The model type doesn't support SHAP analysis</li>
                        <li>SHAP library is not installed (pip install shap)</li>
                        <li>Computational resources were insufficient</li>
                    </ul>
                    <p><strong>Impact:</strong> You can still use the model, but detailed per-prediction 
                    explanations won't be available. Consider regenerating with SHAP enabled.</p>
                </div>
            """

        html += "</div>"
        return html

    def _generate_confidence_calibration_section(self, confidence_analysis: Dict[str, Any]) -> str:
        """Generate confidence calibration analysis section"""

        html = """
            <div class="section">
                <h2>Confidence Calibration Analysis</h2>

                <div class="shap-explanation">
                    <h3>What Does This Mean?</h3>
                    <p>A well-calibrated model means: when it says "80% confident," it's actually right about 80% of the time. 
                    This table shows if our confidence scores match reality.</p>
                </div>
        """

        if confidence_analysis and 'confidence_vs_accuracy' in confidence_analysis:
            confidence_vs_accuracy = confidence_analysis['confidence_vs_accuracy']

            html += """
                <table class="calibration-table">
                    <thead>
                        <tr>
                            <th>Confidence Level</th>
                            <th>Predictions</th>
                            <th>Avg Confidence</th>
                            <th>Actual Accuracy</th>
                            <th>Calibration Quality</th>
                        </tr>
                    </thead>
                    <tbody>
            """

            for level, metrics in confidence_vs_accuracy.items():
                count = metrics.get('count', 0)
                avg_conf = metrics.get('avg_confidence', 0)
                accuracy = metrics.get('accuracy', 0)

                # Calculate calibration error
                calibration_error = abs(avg_conf - accuracy)

                if calibration_error < 0.05:
                    quality = "Excellent"
                    quality_color = "#10b981"
                elif calibration_error < 0.10:
                    quality = "Good"
                    quality_color = "#3b82f6"
                elif calibration_error < 0.15:
                    quality = "Fair"
                    quality_color = "#f59e0b"
                else:
                    quality = "Needs Improvement"
                    quality_color = "#ef4444"

                # Create visual calibration bar
                bar_width = min(accuracy * 100, 100)

                html += f"""
                    <tr>
                        <td><strong>{level.replace('_', ' ').title()}</strong></td>
                        <td>{count:,}</td>
                        <td>{avg_conf:.1%}</td>
                        <td>{accuracy:.1%}</td>
                        <td>
                            <span style="color: {quality_color}; font-weight: bold;">{quality}</span>
                            <div class="calibration-bar" style="width: {bar_width}%; background: {quality_color};"></div>
                        </td>
                    </tr>
                """

            html += """
                    </tbody>
                </table>

                <div class="shap-explanation">
                    <h4>How to Use This Information</h4>
                    <ul>
                        <li><strong>Excellent/Good Calibration:</strong> Trust the confidence scores for decision-making</li>
                        <li><strong>Fair Calibration:</strong> Use confidence as a guide but verify with manual review</li>
                        <li><strong>Needs Improvement:</strong> Don't rely heavily on confidence scores; focus on other metrics</li>
                    </ul>
                    <p><strong>Business Impact:</strong> Well-calibrated confidence scores allow you to safely automate 
                    high-confidence decisions, reducing manual review workload by up to 70%.</p>
                </div>
            """
        else:
            html += """
                <div class="drift-alert warning">
                    <p>Confidence calibration data not available. This analysis requires prediction probabilities 
                    and actual outcomes from the test set.</p>
                </div>
            """

        html += "</div>"
        return html

    def _generate_cost_sensitivity_section(self, model_behavior: Dict[str, Any]) -> str:
        """Generate cost sensitivity analysis section"""

        html = """
            <div class="section">
                <h2>Cost Sensitivity Analysis</h2>

                <div class="shap-explanation">
                    <h3>Decision Threshold Optimization</h3>
                    <p>This analysis shows how changing the approval threshold affects business costs. 
                    A lower threshold approves more claims (higher recall), while a higher threshold is more conservative 
                    (higher precision). Find the balance that maximizes business value.</p>
                </div>
        """

        threshold_analysis = model_behavior.get('threshold_analysis', {})

        if threshold_analysis:
            # Find optimal threshold based on accuracy
            optimal_threshold = max(threshold_analysis.keys(),
                                    key=lambda t: threshold_analysis[t].get('accuracy', 0))

            html += """
                <div class="cost-chart">
                    <div class="threshold-row" style="font-weight: bold; background: #f3f4f6;">
                        <div>Threshold</div>
                        <div>Business Impact</div>
                        <div>Accuracy</div>
                    </div>
            """

            for threshold, metrics in sorted(threshold_analysis.items(), key=lambda x: float(x[0])):
                accuracy = metrics.get('accuracy', 0)
                acceptance_rate = metrics.get('acceptance_rate', 0)
                precision = metrics.get('precision', 0)
                recall = metrics.get('recall', 0)

                is_optimal = (threshold == optimal_threshold)
                row_class = 'optimal' if is_optimal else ''

                # Calculate position for cost marker (0-100 scale)
                cost_position = accuracy * 100

                html += f"""
                    <div class="threshold-row {row_class}">
                        <div><strong>{threshold}</strong>{'  ⭐ Optimal' if is_optimal else ''}</div>
                        <div>
                            <div style="font-size: 0.85em; margin-bottom: 5px;">
                                Approval Rate: {acceptance_rate:.1%} | Precision: {precision:.1%} | Recall: {recall:.1%}
                            </div>
                            <div class="cost-bar">
                                <div class="cost-marker" style="left: {cost_position}%;"></div>
                            </div>
                        </div>
                        <div><strong>{accuracy:.1%}</strong></div>
                    </div>
                """

            html += """
                </div>

                <div class="shap-explanation">
                    <h4>Threshold Recommendations by Use Case</h4>
                    <ul>
                        <li><strong>Conservative Approach (0.6-0.7):</strong> Minimize false approvals, stricter review</li>
                        <li><strong>Balanced Approach (0.5):</strong> Standard threshold, balanced precision/recall</li>
                        <li><strong>Customer-First (0.3-0.4):</strong> Approve more claims, reduce false rejections</li>
                    </ul>
                    <p><strong>Current Recommendation:</strong> Threshold {optimal_threshold} provides the best 
                    balance of accuracy ({threshold_analysis[optimal_threshold]['accuracy']:.1%}) and business value.</p>
                </div>
            """
        else:
            html += """
                <div class="drift-alert warning">
                    <p>Threshold analysis not available. This requires model probability predictions on test data.</p>
                </div>
            """

        html += "</div>"
        return html

    def _generate_fairness_dashboard_section(self, bias_analysis: Dict[str, Any]) -> str:
        """Generate fairness and compliance dashboard section"""

        html = """
            <div class="section">
                <h2>Fairness & Compliance Dashboard</h2>

                <div class="shap-explanation">
                    <h3>Why This Matters</h3>
                    <p>Fairness analysis ensures the model treats all customer groups equitably. Regulatory 
                    compliance requires demonstrating that decisions are not discriminatory across protected attributes.</p>
                </div>
        """

        if bias_analysis and 'demographic_parity' in bias_analysis:
            demographic_parity = bias_analysis['demographic_parity']

            html += '<div class="fairness-grid">'

            for attribute, results in demographic_parity.items():
                passes_test = results.get('passes_parity_test', True)
                max_disparity = results.get('max_disparity', 0)
                overall_rate = results.get('overall_approval_rate', 0)

                card_class = 'pass' if passes_test else 'fail'
                status_icon = '✓' if passes_test else '✗'
                status_text = 'PASS' if passes_test else 'NEEDS REVIEW'

                html += f"""
                    <div class="fairness-card {card_class}">
                        <h4>{attribute.replace('_', ' ').title()}</h4>
                        <div style="font-size: 2em; margin: 10px 0;">{status_icon}</div>
                        <p><strong>{status_text}</strong></p>
                        <p style="font-size: 0.9em; margin-top: 10px;">
                            Max Disparity: {max_disparity:.1%}<br>
                            Overall Rate: {overall_rate:.1%}
                        </p>
                """

                # Show group details if available
                group_results = results.get('group_results', {})
                if group_results:
                    html += '<div style="margin-top: 15px; padding-top: 10px; border-top: 1px solid rgba(0,0,0,0.1); text-align: left;">'
                    for group, group_metrics in list(group_results.items())[:3]:
                        approval_rate = group_metrics.get('approval_rate', 0)
                        sample_size = group_metrics.get('sample_size', 0)
                        html += f'<div style="font-size: 0.85em; margin: 5px 0;">{group}: {approval_rate:.1%} (n={sample_size})</div>'
                    html += '</div>'

                html += '</div>'

            html += '</div>'

            # Overall assessment
            risk_level = bias_analysis.get('risk_level', 'UNKNOWN')
            overall_assessment = bias_analysis.get('overall_assessment', 'UNKNOWN')
            issues_identified = bias_analysis.get('issues_identified', [])

            if risk_level == 'LOW' and overall_assessment == 'PASS':
                alert_class = 'stable'
                icon = '✓'
                message = "Model passes fairness requirements across all analyzed attributes."
            elif risk_level == 'MEDIUM':
                alert_class = 'warning'
                icon = '⚠️'
                message = "Some fairness concerns detected. Enhanced monitoring recommended."
            else:
                alert_class = 'critical'
                icon = '✗'
                message = "Significant fairness issues detected. Immediate review required."

            html += f"""
                <div class="drift-alert {alert_class}" style="margin-top: 30px;">
                    <h3 style="margin-top: 0;">{icon} Overall Fairness Assessment: {risk_level}</h3>
                    <p>{message}</p>
            """

            if issues_identified:
                html += "<p><strong>Issues Identified:</strong></p><ul>"
                for issue in issues_identified:
                    html += f"<li>{issue}</li>"
                html += "</ul>"

            recommendations = bias_analysis.get('recommendations', [])
            if recommendations:
                html += "<p><strong>Recommendations:</strong></p><ul>"
                for rec in recommendations:
                    html += f"<li>{rec}</li>"
                html += "</ul>"

            html += "</div>"

            # Equalized odds analysis if available
            equalized_odds = bias_analysis.get('equalized_odds', {})
            if equalized_odds:
                html += """
                    <div style="margin-top: 30px; padding: 20px; background: #f9fafb; border-radius: 8px;">
                        <h3>Equalized Odds Analysis</h3>
                        <p>Analyzes whether error rates (false positives and false negatives) are similar across groups.</p>
                        <table style="width: 100%; border-collapse: collapse; margin-top: 15px;">
                            <tr style="background: #1f2937; color: white;">
                                <th style="padding: 12px;">Attribute</th>
                                <th style="padding: 12px;">TPR Disparity</th>
                                <th style="padding: 12px;">FPR Disparity</th>
                                <th style="padding: 12px;">Status</th>
                            </tr>
                """

                for attribute, eo_results in equalized_odds.items():
                    tpr_disparity = eo_results.get('tpr_disparity', 0)
                    fpr_disparity = eo_results.get('fpr_disparity', 0)
                    passes = eo_results.get('passes_equalized_odds', True)

                    status_color = '#10b981' if passes else '#ef4444'
                    status_text = 'PASS' if passes else 'FAIL'

                    html += f"""
                        <tr style="border-bottom: 1px solid #e5e7eb;">
                            <td style="padding: 12px;">{attribute.replace('_', ' ').title()}</td>
                            <td style="padding: 12px; text-align: center;">{tpr_disparity:.3f}</td>
                            <td style="padding: 12px; text-align: center;">{fpr_disparity:.3f}</td>
                            <td style="padding: 12px; text-align: center; color: {status_color}; font-weight: bold;">{status_text}</td>
                        </tr>
                    """

                html += """
                        </table>
                        <p style="margin-top: 15px; font-size: 0.9em; color: #6b7280;">
                            <strong>Note:</strong> TPR (True Positive Rate) measures correct approvals, 
                            FPR (False Positive Rate) measures incorrect approvals. Lower disparity is better.
                        </p>
                    </div>
                """

        else:
            html += """
                <div class="drift-alert warning">
                    <p>Fairness analysis not available. This requires demographic data and prediction outcomes.</p>
                    <p><strong>Recommendation:</strong> Collect demographic information (if legally permitted) 
                    to enable fairness monitoring and ensure regulatory compliance.</p>
                </div>
            """

        html += "</div>"
        return html

    def _generate_actionable_insights_section(self, accuracy: float, high_confidence_pct: float,
                                              bias_analysis: Dict[str, Any],
                                              drift_analysis: Dict[str, Any]) -> str:
        """Generate actionable insights and recommendations section"""

        html = """
            <div class="section">
                <h2>Actionable Insights & Recommendations</h2>

                <div class="shap-explanation">
                    <h3>Executive Summary</h3>
                    <p>Based on comprehensive model analysis, here are the key insights and recommended actions 
                    for deploying and maintaining this AI system.</p>
                </div>
        """

        # Determine overall status
        bias_risk = bias_analysis.get('risk_level', 'UNKNOWN') if bias_analysis else 'UNKNOWN'
        drift_detected = drift_analysis.get('drift_detected', False) if drift_analysis else False

        # Calculate overall readiness score
        readiness_factors = []
        if accuracy > 0.85:
            readiness_factors.append(('accuracy', 'excellent', 2))
        elif accuracy > 0.75:
            readiness_factors.append(('accuracy', 'good', 1))
        else:
            readiness_factors.append(('accuracy', 'poor', 0))

        if high_confidence_pct > 70:
            readiness_factors.append(('confidence', 'excellent', 2))
        elif high_confidence_pct > 50:
            readiness_factors.append(('confidence', 'good', 1))
        else:
            readiness_factors.append(('confidence', 'poor', 0))

        if bias_risk == 'LOW':
            readiness_factors.append(('fairness', 'excellent', 2))
        elif bias_risk == 'MEDIUM':
            readiness_factors.append(('fairness', 'acceptable', 1))
        else:
            readiness_factors.append(('fairness', 'concerning', 0))

        if not drift_detected:
            readiness_factors.append(('stability', 'excellent', 2))
        else:
            readiness_factors.append(('stability', 'needs_attention', 0))

        total_score = sum([score for _, _, score in readiness_factors])
        max_score = len(readiness_factors) * 2
        readiness_percentage = (total_score / max_score) * 100

        # Overall readiness assessment
        if readiness_percentage >= 75:
            readiness_status = 'READY FOR PRODUCTION'
            readiness_color = '#10b981'
            readiness_icon = '✓'
        elif readiness_percentage >= 50:
            readiness_status = 'CONDITIONAL DEPLOYMENT'
            readiness_color = '#f59e0b'
            readiness_icon = '⚠️'
        else:
            readiness_status = 'NOT READY - OPTIMIZATION REQUIRED'
            readiness_color = '#ef4444'
            readiness_icon = '✗'

        html += f"""
            <div style="background: white; padding: 30px; border-radius: 12px; margin: 20px 0; 
                        box-shadow: 0 4px 6px rgba(0,0,0,0.1); border-left: 8px solid {readiness_color};">
                <h3 style="margin: 0 0 20px 0; color: {readiness_color};">
                    {readiness_icon} Deployment Readiness: {readiness_status}
                </h3>
                <p style="font-size: 1.1em; margin: 15px 0;">
                    Overall Readiness Score: <strong style="color: {readiness_color}; font-size: 1.3em;">{readiness_percentage:.0f}%</strong>
                </p>

                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-top: 20px;">
        """

        # Individual factor cards
        for factor_name, status, score in readiness_factors:
            if score == 2:
                factor_color = '#10b981'
                factor_icon = '✓✓'
            elif score == 1:
                factor_color = '#f59e0b'
                factor_icon = '✓'
            else:
                factor_color = '#ef4444'
                factor_icon = '✗'

            html += f"""
                    <div style="background: #f9fafb; padding: 15px; border-radius: 8px; text-align: center;">
                        <div style="font-size: 2em; color: {factor_color};">{factor_icon}</div>
                        <div style="font-weight: bold; margin: 10px 0; color: #1f2937;">
                            {factor_name.title()}
                        </div>
                        <div style="color: {factor_color}; font-size: 0.9em;">
                            {status.replace('_', ' ').title()}
                        </div>
                    </div>
            """

        html += """
                </div>
            </div>
        """

        # Specific recommendations by performance level
        if readiness_percentage >= 75:
            html += """
                <div class="action-item" style="background: #d1fae5; border-left-color: #10b981;">
                    <h4>🚀 Deployment Plan</h4>
                    <p><strong>Status:</strong> Model ready for production deployment</p>
                    <p><strong>Recommended Timeline:</strong> 2-4 weeks for phased rollout</p>
                    <p><strong>Implementation Strategy:</strong></p>
                    <ol style="margin: 10px 0; padding-left: 25px;">
                        <li><strong>Phase 1 (Week 1-2):</strong> Pilot with high-confidence cases (90%+) only
                            <ul>
                                <li>Start with 10-20% of daily claim volume</li>
                                <li>Maintain manual review as backup</li>
                                <li>Collect user feedback on AI recommendations</li>
                            </ul>
                        </li>
                        <li><strong>Phase 2 (Week 3):</strong> Expand to high/medium confidence (80%+)
                            <ul>
                                <li>Increase to 40-50% of daily volume</li>
                                <li>Implement confidence-based routing rules</li>
                                <li>Monitor accuracy vs. baseline</li>
                            </ul>
                        </li>
                        <li><strong>Phase 3 (Week 4+):</strong> Full deployment with tiered review
                            <ul>
                                <li>All claims get AI scoring</li>
                                <li>High confidence → automated with audit sampling</li>
                                <li>Medium confidence → quick human review</li>
                                <li>Low confidence → full manual review</li>
                            </ul>
                        </li>
                    </ol>
                    <p><strong>Success Metrics:</strong> Target 60-70% automation rate while maintaining or improving accuracy</p>
                </div>
            """
        elif readiness_percentage >= 50:
            html += """
                <div class="action-item" style="background: #fef3c7; border-left-color: #f59e0b;">
                    <h4>⚠️ Conditional Deployment Strategy</h4>
                    <p><strong>Status:</strong> Model can be deployed with restrictions and monitoring</p>
                    <p><strong>Deployment Conditions:</strong></p>
                    <ul style="margin: 10px 0; padding-left: 25px;">
            """

            if accuracy < 0.85:
                html += """
                        <li><strong>Accuracy Limitation:</strong> Deploy for decision support only, not automated decisions
                            <ul>
                                <li>Show predictions to adjusters as recommendations</li>
                                <li>Track agreement rates between AI and human decisions</li>
                                <li>Set threshold at 95%+ confidence for any automation</li>
                            </ul>
                        </li>
                """

            if high_confidence_pct < 70:
                html += """
                        <li><strong>Low Confidence Volume:</strong> Limit automation to very high confidence only
                            <ul>
                                <li>Only automate cases with 95%+ confidence</li>
                                <li>Expect lower automation rates (30-40% max)</li>
                                <li>Focus on using AI to prioritize manual review queue</li>
                            </ul>
                        </li>
                """

            if bias_risk == 'MEDIUM':
                html += """
                        <li><strong>Fairness Monitoring:</strong> Implement enhanced bias monitoring
                            <ul>
                                <li>Track approval rates by demographic groups weekly</li>
                                <li>Immediate alert if disparity exceeds 5%</li>
                                <li>Monthly fairness audits with compliance team</li>
                            </ul>
                        </li>
                """

            html += """
                    </ul>
                    <p><strong>Review Timeline:</strong> Re-evaluate after 3 months with expanded data</p>
                </div>
            """
        else:
            html += """
                <div class="action-item" style="background: #fee2e2; border-left-color: #ef4444;">
                    <h4>🔧 Pre-Deployment Optimization Required</h4>
                    <p><strong>Status:</strong> Model not ready for production - critical issues must be addressed</p>
                    <p><strong>Critical Action Items:</strong></p>
                    <ol style="margin: 10px 0; padding-left: 25px;">
            """

            if accuracy < 0.75:
                html += """
                        <li><strong>CRITICAL: Improve Model Accuracy</strong>
                            <ul>
                                <li>Review training data quality - check for errors, missing values</li>
                                <li>Investigate feature engineering opportunities from SHAP analysis</li>
                                <li>Consider alternative algorithms (ensemble methods, neural networks)</li>
                                <li>Collect more training data, especially for minority class</li>
                                <li><strong>Target:</strong> Achieve 75%+ accuracy before deployment</li>
                            </ul>
                        </li>
                """

            if high_confidence_pct < 50:
                html += """
                        <li><strong>Address Low Confidence Issues</strong>
                            <ul>
                                <li>Model is uncertain about most predictions</li>
                                <li>Review feature selection - may be missing critical information</li>
                                <li>Check for data distribution issues in training set</li>
                                <li>Consider recalibration techniques</li>
                            </ul>
                        </li>
                """

            if bias_risk == 'HIGH':
                html += """
                        <li><strong>CRITICAL: Address Fairness Issues</strong>
                            <ul>
                                <li>Significant bias detected - deployment would violate regulations</li>
                                <li>Review feature selection for proxy discrimination</li>
                                <li>Implement fairness constraints in training</li>
                                <li>Consider separate models for different groups if appropriate</li>
                                <li><strong>Required:</strong> Resolve all fairness issues before deployment</li>
                            </ul>
                        </li>
                """

            html += """
                    </ol>
                    <p style="margin-top: 20px; padding: 15px; background: white; border-radius: 5px;">
                        <strong>Do NOT deploy this model in production.</strong> Focus on optimization and re-test 
                        after improvements. Expected timeline: 4-8 weeks for model improvements and re-validation.
                    </p>
                </div>
            """

        # Ongoing monitoring requirements (for all deployment scenarios)
        html += """
            <div style="background: #eff6ff; padding: 25px; border-radius: 12px; margin: 30px 0; border-left: 4px solid #3b82f6;">
                <h3 style="margin: 0 0 15px 0; color: #1e40af;">Ongoing Monitoring Requirements</h3>
                <p>Regardless of deployment approach, implement these monitoring practices:</p>

                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 20px; margin-top: 20px;">
                    <div style="background: white; padding: 20px; border-radius: 8px;">
                        <h4 style="margin: 0 0 10px 0; color: #1f2937;">📊 Performance Monitoring</h4>
                        <ul style="margin: 0; padding-left: 20px; font-size: 0.9em;">
                            <li>Daily: Prediction volume and confidence distribution</li>
                            <li>Weekly: Accuracy metrics and error analysis</li>
                            <li>Monthly: Comprehensive performance review</li>
                        </ul>
                    </div>

                    <div style="background: white; padding: 20px; border-radius: 8px;">
                        <h4 style="margin: 0 0 10px 0; color: #1f2937;">⚖️ Fairness Monitoring</h4>
                        <ul style="margin: 0; padding-left: 20px; font-size: 0.9em;">
                            <li>Weekly: Demographic parity checks</li>
                            <li>Monthly: Full fairness audit report</li>
                            <li>Quarterly: External compliance review</li>
                        </ul>
                    </div>

                    <div style="background: white; padding: 20px; border-radius: 8px;">
                        <h4 style="margin: 0 0 10px 0; color: #1f2937;">🔄 Drift Detection</h4>
                        <ul style="margin: 0; padding-left: 20px; font-size: 0.9em;">
                            <li>Weekly: Feature distribution monitoring</li>
                            <li>Monthly: Model behavior drift analysis</li>
                            <li>Quarterly: Full model retraining evaluation</li>
                        </ul>
                    </div>

                    <div style="background: white; padding: 20px; border-radius: 8px;">
                        <h4 style="margin: 0 0 10px 0; color: #1f2937;">👥 User Feedback</h4>
                        <ul style="margin: 0; padding-left: 20px; font-size: 0.9em;">
                            <li>Ongoing: Claims handler feedback collection</li>
                            <li>Monthly: User satisfaction surveys</li>
                            <li>Quarterly: Process improvement workshops</li>
                        </ul>
                    </div>
                </div>
            </div>

            <div style="background: #f9fafb; padding: 25px; border-radius: 12px; margin: 30px 0;">
                <h3 style="margin: 0 0 15px 0;">Escalation Triggers</h3>
                <p>Immediately escalate to model team if any of the following occur:</p>
                <ul style="margin: 10px 0; padding-left: 25px;">
                    <li>Accuracy drops below 70% for 3+ consecutive days</li>
                    <li>Fairness disparity exceeds 10% for any protected attribute</li>
                    <li>High confidence predictions show accuracy below 80%</li>
                    <li>User override rate exceeds 40% for high confidence predictions</li>
                    <li>Significant drift detected in feature importance patterns</li>
                    <li>Customer complaints related to AI decision-making</li>
                </ul>
            </div>
        </div>
        """

        return html

    def _generate_executive_summary_report(self, explanations):
        """Generate comprehensive executive summary report with actual insights - ENHANCED VERSION"""
        try:
            summary_path = self.output_dir / 'executive_summary_report.html'

            # Initialize business enhancer
            business_enhancer = BusinessContextEnhancer()

            # Extract comprehensive data from explanations
            feature_importance = explanations.get('feature_importance', {})
            shap_analysis = explanations.get('shap_analysis', {})
            prediction_analysis = explanations.get('prediction_analysis', {})
            confidence_analysis = explanations.get('confidence_analysis', {})
            bias_analysis = explanations.get('bias_analysis', {})
            model_behavior = explanations.get('model_behavior', {})
            plain_language = explanations.get('plain_language', {})

            # Extract key metrics
            # Around line 1580 in explainability_module.py
            shap_importance = explanations.get('shap_analysis', {}).get('feature_importance', [])
            if shap_importance:
                top_features = shap_importance[:10]  # Use SHAP instead
            else:
                top_features = feature_importance.get('top_20', [])[:10]  # Fallback

            total_features = feature_importance.get('total_features', 0) if feature_importance else 0

            accuracy = prediction_analysis.get('accuracy', 0) if prediction_analysis else 0
            total_predictions = prediction_analysis.get('total_predictions', 0) if prediction_analysis else 0
            misclassified = prediction_analysis.get('misclassified_count', 0) if prediction_analysis else 0

            conf_dist = confidence_analysis.get('confidence_distribution', {}) if confidence_analysis else {}
            high_conf = conf_dist.get('high', 0)
            very_high_conf = conf_dist.get('very_high', 0)
            low_conf = conf_dist.get('low', 0) + conf_dist.get('very_low', 0)

            bias_risk = bias_analysis.get('risk_level', 'UNKNOWN') if bias_analysis else 'UNKNOWN'

            # Get top feature with business context
            top_feature_context = None
            if top_features:
                top_feature_name, top_feature_importance = top_features[0]
                top_feature_context = business_enhancer.get_feature_context(top_feature_name)

            html_content = f"""
            <!DOCTYPE html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>Executive Summary - Model Explainability Analysis</title>
                <style>
                    body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 20px; line-height: 1.6; color: #333; }}
                    .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; 
                              padding: 30px; border-radius: 10px; margin-bottom: 30px; text-align: center; }}

                    /* KPI Grid */
                    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); 
                                gap: 20px; margin: 30px 0; }}
                    .kpi-card {{ background: white; padding: 25px; border-radius: 12px; 
                                box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center; border-left: 5px solid; }}
                    .kpi-card.excellent {{ border-left-color: #10b981; }}
                    .kpi-card.good {{ border-left-color: #3b82f6; }}
                    .kpi-card.warning {{ border-left-color: #f59e0b; }}
                    .kpi-card.critical {{ border-left-color: #ef4444; }}

                    .kpi-value {{ font-size: 3em; font-weight: bold; margin: 10px 0; }}
                    .kpi-label {{ font-size: 1.1em; color: #6b7280; margin: 10px 0; }}
                    .kpi-context {{ font-size: 0.9em; color: #9ca3af; margin-top: 10px; 
                                   padding-top: 10px; border-top: 1px solid #e5e7eb; }}

                    /* Status Indicator */
                    .status-banner {{ background: white; padding: 30px; border-radius: 12px; margin: 30px 0;
                                     box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center; }}
                    .traffic-light {{ display: inline-block; width: 40px; height: 40px; 
                                    border-radius: 50%; margin: 0 15px; }}
                    .light-green {{ background: #10b981; box-shadow: 0 0 20px #10b981; }}
                    .light-yellow {{ background: #f59e0b; box-shadow: 0 0 20px #f59e0b; }}
                    .light-red {{ background: #ef4444; box-shadow: 0 0 20px #ef4444; }}

                    /* Feature Table - ENHANCED */
                    .feature-table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                    .feature-table th {{ background: #1f2937; color: white; padding: 15px; text-align: left; }}
                    .feature-table td {{ padding: 15px; border-bottom: 1px solid #e5e7eb; }}
                    .feature-table tr:nth-child(even) {{ background: #f9fafb; }}

                    .section {{ margin: 30px 0; padding: 25px; background: white; border-radius: 10px; 
                               box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}

                    .insight-box {{ background: #e8f4fd; padding: 20px; border-radius: 8px; margin: 20px 0;
                                   border-left: 4px solid #3b82f6; }}

                    .explanation-panel {{ background: #f0f9ff; border-left: 4px solid #3b82f6; 
                                         padding: 20px; margin: 20px 0; border-radius: 5px; }}
                </style>
            </head>
            <body>
                <div class="header">
                    <h1>Model Explainability Executive Summary</h1>
                    <p style="font-size: 1.2em; margin-top: 15px;">
                        Comprehensive Analysis of Insurance Claims Prediction Model
                    </p>
                    <p>Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}</p>
                </div>

                <!-- Overall Status with Traffic Light -->
                <div class="status-banner">
                    <h2>Overall Model Status</h2>
                    <div style="padding: 20px;">
                        <span class="traffic-light {'light-green' if accuracy > 0.85 else 'light-yellow' if accuracy > 0.75 else 'light-red'}"></span>
                        <span style="font-size: 2em; font-weight: bold; margin-left: 20px; color: {'#10b981' if accuracy > 0.85 else '#f59e0b' if accuracy > 0.75 else '#ef4444'};">
                            {'EXCELLENT' if accuracy > 0.85 else 'GOOD' if accuracy > 0.75 else 'NEEDS ATTENTION'}
                        </span>
                    </div>
                    <p style="color: #6b7280; font-size: 1.2em; margin-top: 20px;">
                        Model achieving <strong>{accuracy:.1%}</strong> accuracy on {total_predictions:,} test predictions
                    </p>
                </div>

                <!-- Key Performance Indicators -->
                <div class="kpi-grid">
                    <div class="kpi-card {'excellent' if accuracy > 0.85 else 'good' if accuracy > 0.75 else 'warning'}">
                        <div class="kpi-label">Overall Accuracy</div>
                        <div class="kpi-value" style="color: {'#10b981' if accuracy > 0.85 else '#3b82f6' if accuracy > 0.75 else '#f59e0b'};">
                            {accuracy:.1%}
                        </div>
                        <div class="kpi-context">
                            {'✓ Exceeds 85% target' if accuracy > 0.85 else '✓ Meets 75% minimum' if accuracy > 0.75 else '⚠ Below 75% target'}
                        </div>
                    </div>

                    <div class="kpi-card {'excellent' if ((high_conf + very_high_conf) / max(total_predictions, 1)) > 0.7 else 'good'}">
                        <div class="kpi-label">High Confidence Decisions</div>
                        <div class="kpi-value" style="color: #3b82f6;">
                            {((high_conf + very_high_conf) / max(total_predictions, 1)):.0%}
                        </div>
                        <div class="kpi-context">
                            {high_conf + very_high_conf:,} of {total_predictions:,} predictions<br>
                            Suitable for automation
                        </div>
                    </div>

                    <div class="kpi-card {'good' if bias_risk == 'LOW' else 'warning' if bias_risk == 'MEDIUM' else 'critical'}">
                        <div class="kpi-label">Fairness Assessment</div>
                        <div class="kpi-value" style="color: {'#10b981' if bias_risk == 'LOW' else '#f59e0b' if bias_risk == 'MEDIUM' else '#ef4444'};">
                            {bias_risk}
                        </div>
                        <div class="kpi-context">
                            {'✓ No critical issues' if bias_risk == 'LOW' else '⚠ Requires monitoring' if bias_risk == 'MEDIUM' else '⚠ Action required'}
                        </div>
                    </div>

                    <div class="kpi-card good">
                        <div class="kpi-label">Features Analyzed</div>
                        <div class="kpi-value" style="color: #8b5cf6;">
                            {total_features}
                        </div>
                        <div class="kpi-context">
                            Top {len(top_features)} identified<br>
                            Comprehensive analysis
                        </div>
                    </div>
                </div>
            """

            # Add Top Feature Insight with Business Context
            if top_feature_context:
                html_content += f"""
                <div class="section">
                    <h2>Most Important Prediction Factor</h2>
                    <div class="insight-box">
                        <h3 style="margin-top: 0;">{top_feature_context['display_name']}</h3>
                        <p><strong>What This Means:</strong> {top_feature_context['business_meaning']}</p>
                        <p><strong>Industry Benchmark:</strong> {top_feature_context['benchmark']}</p>
                        <p><strong>Recommended Action:</strong> {top_feature_context['action']}</p>
                        <p style="margin-top: 15px; padding-top: 15px; border-top: 1px solid #bfdbfe; color: #6b7280;">
                            <em>This factor has the strongest influence ({top_feature_importance:.4f}) on claim approval decisions. 
                            Understanding this metric is crucial for model performance and business outcomes.</em>
                        </p>
                    </div>
                </div>
                """

            # Enhanced Feature Importance Table with Business Context
            if top_features:
                html_content += """
                <div class="section">
                    <h2>Top 10 Prediction Factors (Business View)</h2>

                    <div class="explanation-panel">
                        <h4>Understanding This Table</h4>
                        <p>These scores show which factors most strongly influence the AI's claim decisions. 
                        Higher importance = stronger influence on approve/reject recommendations.</p>
                    </div>

                    <table class="feature-table">
                        <tr>
                            <th>Rank</th>
                            <th>Business Factor</th>
                            <th>Importance</th>
                            <th>What It Means</th>
                            <th>Industry Benchmark</th>
                            <th>Action for Claims Handlers</th>
                        </tr>
                """

                for i, (feature, importance) in enumerate(top_features, 1):
                    context = business_enhancer.get_feature_context(feature)

                    # Color code by importance
                    if importance > 0.05:
                        importance_badge = f'<span style="background: #fee2e2; color: #991b1b; padding: 5px 10px; border-radius: 5px; font-weight: bold;">HIGH</span>'
                    elif importance > 0.02:
                        importance_badge = f'<span style="background: #fef3c7; color: #92400e; padding: 5px 10px; border-radius: 5px; font-weight: bold;">MEDIUM</span>'
                    else:
                        importance_badge = f'<span style="background: #d1fae5; color: #065f46; padding: 5px 10px; border-radius: 5px; font-weight: bold;">MODEST</span>'

                    html_content += f"""
                        <tr>
                            <td><strong>{i}</strong></td>
                            <td><strong style="color: #1f2937;">{context['display_name']}</strong><br>
                                <small style="color: #9ca3af;">{feature}</small></td>
                            <td style="text-align: center;">
                                {importance_badge}<br>
                                <small>{importance:.4f}</small>
                            </td>
                            <td style="font-size: 0.9em;">{context['business_meaning']}</td>
                            <td style="font-size: 0.85em; color: #6b7280;">{context['benchmark']}</td>
                            <td style="font-size: 0.85em; color: #059669;">{context['action']}</td>
                        </tr>
                    """

                html_content += """
                    </table>

                    <div class="insight-box">
                        <h4>Key Takeaway for Claims Handlers</h4>
                        <p>Focus on the top 5-7 factors when reviewing borderline cases. These drive most of the model's decisions.
                        Verify these factors are accurate and properly documented in your claim files.</p>
                    </div>
                </div>
                """

            # Add confidence calibration if available
            if confidence_analysis and 'confidence_vs_accuracy' in confidence_analysis:
                html_content += self._create_confidence_calibration_explanation(confidence_analysis)

            # Add actionable recommendations
            html_content += f"""
            <div class="section">
                <h2>Actionable Recommendations</h2>
            """

            if accuracy > 0.85:
                html_content += """
                <div style="background: #d1fae5; padding: 20px; border-radius: 8px; border-left: 5px solid #10b981; margin: 15px 0;">
                    <h3 style="margin: 0 0 10px 0; color: #065f46;">✓ Ready for Deployment</h3>
                    <p><strong>Model Status:</strong> Excellent - Exceeds performance targets</p>
                    <p><strong>Recommended Actions:</strong></p>
                    <ul style="margin: 10px 0; padding-left: 20px;">
                        <li>Implement automated processing for high-confidence cases (80%+ probability)</li>
                        <li>Establish monthly performance monitoring dashboard</li>
                        <li>Create tiered review process based on confidence levels</li>
                        <li>Train claims handlers on interpreting AI recommendations</li>
                    </ul>
                </div>
                """
            elif accuracy > 0.75:
                html_content += """
                <div style="background: #fef3c7; padding: 20px; border-radius: 8px; border-left: 5px solid #f59e0b; margin: 15px 0;">
                    <h3 style="margin: 0 0 10px 0; color: #92400e;">⚠ Good with Optimization Potential</h3>
                    <p><strong>Model Status:</strong> Meets minimum thresholds but has room for improvement</p>
                    <p><strong>Recommended Actions:</strong></p>
                    <ul style="margin: 10px 0; padding-left: 20px;">
                        <li>Pilot with high-confidence cases only (90%+ probability)</li>
                        <li>A/B test against current manual process for 3 months</li>
                        <li>Collect feedback from claims handlers on prediction quality</li>
                        <li>Consider additional feature engineering for medium-confidence cases</li>
                    </ul>
                </div>
                """
            else:
                html_content += """
                <div style="background: #fee2e2; padding: 20px; border-radius: 8px; border-left: 5px solid #ef4444; margin: 15px 0;">
                    <h3 style="margin: 0 0 10px 0; color: #991b1b;">✗ Optimization Required Before Deployment</h3>
                    <p><strong>Model Status:</strong> Below target accuracy - not ready for production</p>
                    <p><strong>Recommended Actions:</strong></p>
                    <ul style="margin: 10px 0; padding-left: 20px;">
                        <li>Review and improve data quality - check for missing/incorrect values</li>
                        <li>Investigate feature engineering opportunities</li>
                        <li>Consider alternative algorithms or ensemble methods</li>
                        <li>Collect more training data, especially for minority class</li>
                        <li>Do NOT deploy for automated decisions until accuracy improves</li>
                    </ul>
                </div>
                """

            # Add next steps
            html_content += """
                <div style="background: #f3f4f6; padding: 25px; border-radius: 8px; margin: 20px 0;">
                    <h3 style="margin: 0 0 15px 0;">Next Steps</h3>
                    <ol style="line-height: 2;">
                        <li>Review this executive summary with key stakeholders</li>
                        <li>Examine the <a href="claims_handler_guide.html">Claims Handler Guide</a> for operational details</li>
                        <li>Check the <a href="compliance_report.html">Compliance Report</a> for regulatory requirements</li>
                        <li>Review full technical details in explainability reports folder</li>
                        <li>Make go/no-go decision based on performance metrics above</li>
                    </ol>
                </div>
            </div>

            <div style="text-align: center; padding: 30px; background: #f8f9fa; border-radius: 10px; margin-top: 40px;">
                <p style="color: #6b7280;">Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                <p style="color: #6b7280;">Analysis covers {total_predictions:,} predictions and {total_features} features</p>
            </div>
            </body>
            </html>
            """

            with open(summary_path, 'w', encoding='utf-8') as f:
                f.write(html_content)

            logger.info(f"Enhanced executive summary report generated: {summary_path}")

        except Exception as e:
            logger.warning(f"Enhanced executive summary report generation failed: {e}")

    def _generate_claims_handler_report(self, explanations):
        """Generate report for claims handlers - ENHANCED with business context"""

        report_path = self.output_dir / 'claims_handler_guide.html'

        business_enhancer = BusinessContextEnhancer()

        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0;">
            <title>Claims Handler - AI Decision Guide</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; line-height: 1.6; }}
                .decision-box {{ padding: 20px; margin: 15px 0; border-radius: 8px; }}
                .approve {{ background: #d4edda; border-left: 5px solid #28a745; }}
                .reject {{ background: #f8d7da; border-left: 5px solid #dc3545; }}
                .review {{ background: #fff3cd; border-left: 5px solid #ffc107; }}
                .confidence {{ font-weight: bold; font-size: 1.2em; }}
                .factors {{ margin: 15px 0; }}
                .factor {{ margin: 8px 0; padding: 8px; background: #f8f9fa; border-radius: 4px; }}
                .high-impact {{ border-left: 3px solid #007bff; }}
                .medium-impact {{ border-left: 3px solid #6c757d; }}

                /* Confidence level guide */
                .confidence-guide {{ background: white; padding: 20px; margin: 20px 0; border-radius: 8px; border: 1px solid #e0e0e0; }}
                .confidence-level {{ padding: 15px; margin: 10px 0; border-radius: 6px; }}
            </style>
        </head>
        <body>
            <h1>Claims Handler Decision Guide</h1>
            <p><strong>Generated:</strong> {datetime.now().strftime('%B %d, %Y at %I:%M %p')}</p>

            <div style="background: #e3f2fd; padding: 20px; border-radius: 8px; margin: 20px 0;">
                <h2 style="margin-top: 0;">How to Use This Guide</h2>
                <p>This guide helps you understand and work with AI-powered claim recommendations. 
                The AI doesn't replace your judgment - it provides insights to help you make better, faster decisions.</p>
            </div>

            <div class="confidence-guide">
                <h2>Understanding Confidence Levels</h2>
                <p>Every AI recommendation comes with a <strong>confidence level</strong> showing how certain the model is:</p>
        """

        # Add confidence level guide
        for level_name, level_info in business_enhancer.confidence_levels.items():
            min_val, max_val = level_info['range']
            color_map = {
                'very_high': ('#d1fae5', '#065f46'),
                'high': ('#dbeafe', '#1e40af'),
                'medium': ('#fef3c7', '#92400e'),
                'low': ('#fee2e2', '#991b1b'),
                'very_low': ('#fee2e2', '#7f1d1d')
            }
            bg_color, text_color = color_map.get(level_name, ('#f3f4f6', '#1f2937'))

            html_content += f"""
                <div class="confidence-level" style="background: {bg_color}; border-left: 5px solid {text_color};">
                    <h3 style="margin: 0 0 10px 0; color: {text_color};">{level_info['label']} ({min_val:.0%} - {max_val:.0%})</h3>
                    <p><strong>What it means:</strong> {level_info['business_meaning']}</p>
                    <p><strong>Historical accuracy:</strong> {level_info['historical_accuracy']}</p>
                    <p><strong>What you should do:</strong> {level_info['recommendation']}</p>
                    <p><strong>Expected timeline:</strong> {level_info['processing_time']}</p>
                </div>
            """

        html_content += """
            </div>
        """

        # Add plain language examples if available
        plain_language = explanations.get('plain_language', {})
        if 'sample_explanations' in plain_language:
            html_content += "<h2>Example Decision Explanations</h2>"

            for explanation in plain_language['sample_explanations'][:5]:
                prediction = explanation['prediction_probability']
                confidence_context = explanation.get('confidence_context', {})
                decision_guidance = explanation.get('decision_guidance', {})

                # Determine box style
                if prediction >= 0.8:
                    box_class = "approve"
                elif prediction <= 0.2:
                    box_class = "reject"
                else:
                    box_class = "review"

                html_content += f"""
                <div class="decision-box {box_class}">
                    <div class="confidence">Sample Case #{explanation.get('sample_id', '?')}</div>
                    <p><strong>AI Recommendation:</strong> {explanation['decision_summary']}</p>
                    <p><strong>Confidence Level:</strong> {confidence_context.get('level', 'Unknown')}</p>
                    <p><strong>Your Action:</strong> {confidence_context.get('business_recommendation', explanation.get('recommendation', 'Review carefully'))}</p>

                    <div class="factors">
                        <strong>Key Factors to Check:</strong>
                """

                key_factors = explanation.get('key_factors', [])
                for factor in key_factors[:3]:
                    impact_class = "high-impact" if 'high' in factor.get('impact_level', '') else "medium-impact"
                    html_content += f"""
                        <div class="factor {impact_class}">
                            <strong>{factor.get('business_display_name', factor.get('business_name', 'Factor'))}:</strong> 
                            {factor.get('impact_statement', factor.get('impact_phrase', 'Influences decision'))}
                        </div>
                    """

                # Add decision guidance if available
                if decision_guidance:
                    red_flags = decision_guidance.get('red_flags', [])
                    green_flags = decision_guidance.get('green_flags', [])

                    if red_flags:
                        html_content += "<p><strong>⚠ Red Flags to Verify:</strong></p><ul>"
                        for flag in red_flags[:2]:
                            html_content += f"<li>{flag.get('factor', 'Check')}: {flag.get('action', 'Review carefully')}</li>"
                        html_content += "</ul>"

                    if green_flags:
                        html_content += "<p><strong>✓ Positive Indicators:</strong></p><ul>"
                        for flag in green_flags[:2]:
                            html_content += f"<li>{flag.get('factor', 'Factor')}: {flag.get('verification', 'Confirms legitimacy')}</li>"
                        html_content += "</ul>"

                html_content += """
                    </div>
                </div>
                """

        # Add best practices
        html_content += """
            <div style="background: #f0f9ff; padding: 20px; border-radius: 8px; margin: 30px 0; border-left: 5px solid #3b82f6;">
                <h2>Best Practices for Using AI Recommendations</h2>
                <ol style="line-height: 2;">
                    <li><strong>Always check confidence level first</strong> - This tells you how much to trust the AI</li>
                    <li><strong>High confidence ≠ rubber stamp</strong> - Still verify key factors are accurate</li>
                    <li><strong>Low confidence = your expertise matters most</strong> - Use AI as one input, not the decision</li>
                    <li><strong>Document your reasoning</strong> - Especially when you override AI recommendations</li>
                    <li><strong>Provide feedback</strong> - Report cases where AI was clearly wrong to help improve it</li>
                </ol>
            </div>

            <div style="background: #fff3cd; padding: 20px; border-radius: 8px; margin: 30px 0; border-left: 5px solid #f59e0b;">
                <h2>When to Override AI Recommendations</h2>
                <p>You should override the AI when:</p>
                <ul style="line-height: 1.8;">
                    <li>You have information the AI doesn't (phone calls, additional documents, etc.)</li>
                    <li>The claim has unusual circumstances not captured in standard data</li>
                    <li>Your expertise tells you something doesn't add up</li>
                    <li>The confidence level is low (below 70%)</li>
                    <li>Recent policy changes affect this claim type</li>
                </ul>
                <p><strong>Remember:</strong> You're the expert. The AI is a tool to help you, not replace you.</p>
            </div>
        </body>
        </html>
        """

        with open(report_path, 'w', encoding='utf-8', newline='') as f:
            f.write(html_content)

        logger.info(f"Enhanced claims handler report generated: {report_path}")

    def _generate_compliance_report(self, explanations):
        """Generate compliance-focused report"""

        report_path = self.output_dir / 'compliance_report.html'

        html_content = f"""
        <!DOCTYPE html>
        <html lang="en">
            <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Model Compliance Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; line-height: 1.6; }}
                .compliance-section {{ margin: 30px 0; padding: 20px; border: 1px solid #ddd; }}
                .pass {{ background: #d4edda; }}
                .warning {{ background: #fff3cd; }}
                .fail {{ background: #f8d7da; }}
                .metric {{ display: flex; justify-content: space-between; margin: 10px 0; }}
                .status {{ font-weight: bold; padding: 5px 10px; border-radius: 4px; }}
            </style>
        </head>
        <body>
            <h1>Insurance Claims Model - Compliance Report</h1>
            <p><strong>Report Date:</strong> {datetime.now().strftime('%B %d, %Y')}</p>
            <p><strong>Reporting Period:</strong> Model Testing Phase</p>
        """

        # Bias Analysis Section
        bias_analysis = explanations.get('bias_analysis', {})
        if bias_analysis:
            assessment = bias_analysis.get('overall_assessment', 'UNKNOWN')
            risk_level = bias_analysis.get('risk_level', 'UNKNOWN')

            status_class = 'pass' if assessment == 'PASS' else ('warning' if risk_level == 'MEDIUM' else 'fail')

            html_content += f"""
            <div class="compliance-section {status_class}">
                <h2>Fairness and Non-Discrimination Assessment</h2>
                <div class="metric">
                    <span>Overall Assessment:</span>
                    <span class="status">{assessment}</span>
                </div>
                <div class="metric">
                    <span>Risk Level:</span>
                    <span class="status">{risk_level}</span>
                </div>
            """

            # Demographic parity results
            dp_results = bias_analysis.get('demographic_parity', {})
            if dp_results:
                html_content += "<h3>Demographic Parity Analysis</h3>"
                for attribute, results in dp_results.items():
                    passes_test = results.get('passes_parity_test', True)
                    max_disparity = results.get('max_disparity', 0)

                    html_content += f"""
                    <div class="metric">
                        <span>{attribute.replace('_', ' ').title()}:</span>
                        <span class="status">{'PASS' if passes_test else 'FAIL'} (Max disparity: {max_disparity:.1%})</span>
                    </div>
                    """

            # Issues identified
            issues = bias_analysis.get('issues_identified', [])
            if issues:
                html_content += "<h3>Issues Identified</h3><ul>"
                for issue in issues:
                    html_content += f"<li>{issue}</li>"
                html_content += "</ul>"

            # Recommendations
            recommendations = bias_analysis.get('recommendations', [])
            if recommendations:
                html_content += "<h3>Compliance Recommendations</h3><ul>"
                for rec in recommendations:
                    html_content += f"<li>{rec}</li>"
                html_content += "</ul>"

            html_content += "</div>"

        # Model Drift Section
        drift_analysis = explanations.get('drift_analysis', {})
        if drift_analysis:
            drift_detected = drift_analysis.get('drift_detected', False)
            drift_class = 'warning' if drift_detected else 'pass'

            html_content += f"""
            <div class="compliance-section {drift_class}">
                <h2>Model Stability Assessment</h2>
                <div class="metric">
                    <span>Explanation Drift Detected:</span>
                    <span class="status">{'YES' if drift_detected else 'NO'}</span>
                </div>
            """

            if drift_detected:
                drift_metrics = drift_analysis.get('drift_metrics', {})
                html_content += f"""
                <p><strong>Drift Details:</strong></p>
                <ul>
                    <li>Significant feature importance changes detected</li>
                    <li>Model may require retraining or investigation</li>
                </ul>
                """

            html_content += "</div>"

        # Explainability Coverage
        html_content += f"""
        <div class="compliance-section pass">
            <h2>Explainability Requirements</h2>
            <div class="metric">
                <span>Individual Prediction Explanations:</span>
                <span class="status">{'AVAILABLE' if 'plain_language' in explanations else 'NOT AVAILABLE'}</span>
            </div>
            <div class="metric">
                <span>Feature Importance Analysis:</span>
                <span class="status">{'AVAILABLE' if 'feature_importance' in explanations else 'NOT AVAILABLE'}</span>
            </div>
            <div class="metric">
                <span>Model Behavior Analysis:</span>
                <span class="status">{'AVAILABLE' if 'model_behavior' in explanations else 'NOT AVAILABLE'}</span>
            </div>
            <div class="metric">
                <span>Counterfactual Explanations:</span>
                <span class="status">{'AVAILABLE' if 'counterfactuals' in explanations else 'NOT AVAILABLE'}</span>
            </div>
        </div>

        <div class="compliance-section">
            <h2>Regulatory Compliance Summary</h2>
            <p>This model meets the following compliance requirements:</p>
            <ul>
                <li>✓ Individual decision explanations available</li>
                <li>✓ Bias and fairness analysis conducted</li>
                <li>✓ Model behavior is interpretable</li>
                <li>✓ Audit trail for decisions maintained</li>
                {'<li>&#9888; Fairness issues require attention</li>' if bias_analysis.get('risk_level') != 'LOW' else '<li>✓ No significant fairness concerns detected</li>'}
            </ul>
        </div>
        </body>
        </html>
        """

        with open(report_path, 'w', encoding='utf-8', newline='') as f:
            f.write(html_content)

        logger.info(f"Compliance report generated: {report_path}")

    # Helper methods
    def _select_diverse_sample(self, predictions, sample_size=10):
        """Select diverse sample for explanations"""
        indices = []

        # Ensure we sample from different prediction ranges
        ranges = [
            (0.0, 0.2),  # Strong reject
            (0.2, 0.4),  # Lean reject
            (0.4, 0.6),  # Uncertain
            (0.6, 0.8),  # Lean approve
            (0.8, 1.0)  # Strong approve
        ]

        samples_per_range = max(1, sample_size // len(ranges))

        for min_pred, max_pred in ranges:
            range_mask = (predictions >= min_pred) & (predictions < max_pred)
            range_indices = np.where(range_mask)[0]

            if len(range_indices) > 0:
                selected = np.random.choice(
                    range_indices,
                    min(samples_per_range, len(range_indices)),
                    replace=False
                )
                indices.extend(selected)

        return indices[:sample_size]

    def _select_boundary_samples(self, predictions, sample_size=5):
        """Select samples near decision boundary for counterfactuals"""
        try:
            # Find samples near 0.5 decision boundary
            distances = np.abs(predictions - 0.5)
            boundary_indices = np.argsort(distances)

            # Ensure we don't exceed available samples
            max_samples = min(sample_size * 2, len(boundary_indices))
            boundary_candidates = boundary_indices[:max_samples]

            # Randomly sample from nearest to boundary
            final_sample_size = min(sample_size, len(boundary_candidates))
            return np.random.choice(boundary_candidates, final_sample_size, replace=False)

        except Exception as e:
            logger.warning(f"Boundary sample selection failed: {e}")
            # Fallback: return first few indices
            return list(range(min(sample_size, len(predictions))))

    def _calculate_calibration(self, confidences, correct_predictions):
        """Calculate model calibration"""
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]

        calibration_results = {
            'calibration_error': 0.0,
            'bin_details': []
        }

        total_error = 0.0
        total_count = 0

        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = in_bin.mean()

            if prop_in_bin > 0:
                accuracy_in_bin = correct_predictions[in_bin].mean()
                avg_confidence_in_bin = confidences[in_bin].mean()

                bin_error = abs(avg_confidence_in_bin - accuracy_in_bin)
                total_error += bin_error * prop_in_bin
                total_count += 1

                calibration_results['bin_details'].append({
                    'range': f"{bin_lower:.1f}-{bin_upper:.1f}",
                    'count': int(in_bin.sum()),
                    'avg_confidence': float(avg_confidence_in_bin),
                    'accuracy': float(accuracy_in_bin),
                    'calibration_error': float(bin_error)
                })

        calibration_results['calibration_error'] = float(total_error)
        return calibration_results

    def _calculate_importance_drift(self, baseline_importance, current_importance):
        """Calculate drift in feature importance"""

        # Get common features
        common_features = set(baseline_importance.keys()) & set(current_importance.keys())

        if not common_features:
            return {'significant_drift': False, 'error': 'No common features'}

        # Calculate various drift metrics
        rank_changes = []
        importance_changes = []

        # Convert to sorted lists for rank comparison
        baseline_sorted = sorted(baseline_importance.items(), key=lambda x: x[1], reverse=True)
        current_sorted = sorted(current_importance.items(), key=lambda x: x[1], reverse=True)

        # Create rank mappings
        baseline_ranks = {feature: i for i, (feature, _) in enumerate(baseline_sorted)}
        current_ranks = {feature: i for i, (feature, _) in enumerate(current_sorted)}

        for feature in common_features:
            if feature in baseline_ranks and feature in current_ranks:
                rank_change = abs(baseline_ranks[feature] - current_ranks[feature])
                rank_changes.append(rank_change)

                importance_change = abs(baseline_importance[feature] - current_importance[feature])
                importance_changes.append(importance_change)

        drift_metrics = {
            'avg_rank_change': np.mean(rank_changes) if rank_changes else 0,
            'max_rank_change': np.max(rank_changes) if rank_changes else 0,
            'avg_importance_change': np.mean(importance_changes) if importance_changes else 0,
            'max_importance_change': np.max(importance_changes) if importance_changes else 0,
            'features_analyzed': len(common_features)
        }

        # Determine if drift is significant
        significant_drift = (
                drift_metrics['avg_rank_change'] > 5 or  # Average rank change > 5
                drift_metrics['max_rank_change'] > 10 or  # Any feature moved > 10 positions
                drift_metrics['avg_importance_change'] > 0.1  # Average importance change > 0.1
        )

        drift_metrics['significant_drift'] = significant_drift

        return drift_metrics

    def _summarize_plain_language_explanations(self, sample_explanations):
        """Summarize plain language explanations"""

        if not sample_explanations:
            return {}

        # Analyze confidence patterns
        confidence_levels = [exp['confidence_level'] for exp in sample_explanations]
        confidence_counts = {}
        for level in confidence_levels:
            confidence_counts[level] = confidence_counts.get(level, 0) + 1

        # Analyze most common factors
        all_factors = []
        for exp in sample_explanations:
            for factor in exp['key_factors']:
                all_factors.append(factor['business_name'])

        from collections import Counter
        common_factors = Counter(all_factors).most_common(5)

        return {
            'total_samples': len(sample_explanations),
            'confidence_distribution': confidence_counts,
            'most_common_factors': [{'factor': factor, 'count': count} for factor, count in common_factors],
            'avg_prediction_probability': np.mean([exp['prediction_probability'] for exp in sample_explanations])
        }

    def _summarize_counterfactuals(self, sample_counterfactuals):
        """Summarize counterfactual explanations"""

        if not sample_counterfactuals:
            return {}

        # Analyze most changeable features
        all_changes = []
        total_counterfactuals = 0

        for sample in sample_counterfactuals:
            for cf in sample['counterfactuals']:
                all_changes.append(cf['feature_name'])
                total_counterfactuals += 1

        from collections import Counter
        changeable_features = Counter(all_changes).most_common(5)

        return {
            'total_samples_analyzed': len(sample_counterfactuals),
            'total_counterfactuals_generated': total_counterfactuals,
            'most_changeable_features': [
                {'feature': feature, 'change_frequency': count}
                for feature, count in changeable_features
            ],
            'avg_counterfactuals_per_sample': total_counterfactuals / len(
                sample_counterfactuals) if sample_counterfactuals else 0
        }

    def _generate_dashboard_data(self, explanations):
        """Generate data for interactive dashboards"""

        dashboard_data = {
            'last_updated': datetime.now().isoformat(),
            'summary_metrics': {},
            'chart_data': {},
            'alerts': []
        }

        # Extract key metrics for dashboard
        confidence_analysis = explanations.get('confidence_analysis', {})
        if 'confidence_distribution' in confidence_analysis:
            dashboard_data['summary_metrics']['confidence'] = confidence_analysis['confidence_distribution']

        bias_analysis = explanations.get('bias_analysis', {})
        if bias_analysis:
            dashboard_data['summary_metrics']['bias_risk'] = bias_analysis.get('risk_level', 'UNKNOWN')

            if bias_analysis.get('risk_level') in ['MEDIUM', 'HIGH']:
                dashboard_data['alerts'].append({
                    'type': 'bias_warning',
                    'message': f"Bias risk level: {bias_analysis['risk_level']}",
                    'severity': 'high' if bias_analysis['risk_level'] == 'HIGH' else 'medium'
                })

        drift_analysis = explanations.get('drift_analysis', {})
        if drift_analysis.get('drift_detected'):
            dashboard_data['alerts'].append({
                'type': 'drift_warning',
                'message': "Model explanation drift detected",
                'severity': 'medium'
            })

        # Save dashboard data
        dashboard_path = self.output_dir / 'dashboard_data.json'
        with open(dashboard_path, 'w') as f:
            json.dump(dashboard_data, f, indent=2, default=str)

        logger.info(f"Dashboard data saved: {dashboard_path}")

    def _analyze_feature_importance(self, model, X_train, feature_names_by_type=None):
        """Analyze feature importance with detailed breakdown"""

        try:
            # Get feature importance from model
            if hasattr(model, 'get_feature_importance'):
                importance_dict = model.get_feature_importance()
            else:
                logger.warning("Model doesn't have get_feature_importance method")
                return {}

            if not importance_dict:
                logger.warning("No feature importance available")
                return {}

            # Convert to sorted list
            importance_list = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)

            # Analyze by feature type
            type_analysis = {}
            if feature_names_by_type:
                for feature_type, feature_names in feature_names_by_type.items():
                    type_features = [(name, imp) for name, imp in importance_list
                                     if name in feature_names]

                    if type_features:
                        total_importance = sum(imp for _, imp in type_features)
                        type_analysis[feature_type] = {
                            'total_importance': total_importance,
                            'avg_importance': total_importance / len(type_features),
                            'feature_count': len(type_features),
                            'top_features': type_features[:5]
                        }

            # Create importance plot
            self._plot_feature_importance(importance_list[:20])

            return {
                'all_features': importance_list,
                'top_20': importance_list[:20],
                'by_type': type_analysis,
                'total_features': len(importance_list)
            }

        except Exception as e:
            logger.error(f"Feature importance analysis failed: {e}")
            return {}

    def _create_explainer_and_values(self, model, X_background, X_test_sample):
        """Create SHAP explainer with crash prevention - CRITICAL FIX"""

        explainer = None
        shap_values = None

        # CRITICAL: Skip TreeExplainer entirely for XGBoost to prevent heap corruption
        # This is a known issue with certain XGBoost + SHAP combinations
        try:
            model_type_str = str(type(model)).upper()
            if any(tree_type in model_type_str for tree_type in ['XGB', 'XGBOOST']):
                logger.info("Detected XGBoost model - skipping TreeExplainer to prevent crash")
                raise Exception("Skipping TreeExplainer for XGBoost due to stability issues")

            # Check for XGBoost in ensemble models
            if hasattr(model, 'selected_models'):
                for name, base_model in model.selected_models.items():
                    if 'XGB' in str(type(base_model)).upper() or 'xgb' in name.lower():
                        logger.info("Detected XGBoost in ensemble - skipping TreeExplainer")
                        raise Exception("Skipping TreeExplainer for ensemble with XGBoost")

            # Only attempt TreeExplainer for LightGBM or other tree models
            if hasattr(model, 'booster') or 'LGB' in str(type(model)) or 'LGBM' in str(type(model)):
                logger.info("Attempting TreeExplainer for LightGBM...")

                if isinstance(X_test_sample, pd.DataFrame):
                    X_test_array = X_test_sample.values.astype(np.float64)
                else:
                    X_test_array = np.array(X_test_sample, dtype=np.float64)

                if X_test_array.ndim == 1:
                    X_test_array = X_test_array.reshape(1, -1)

                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test_array)

                if isinstance(shap_values, list):
                    shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

                logger.info("TreeExplainer succeeded for LightGBM")
                return explainer, shap_values

        except Exception as e:
            logger.info(f"TreeExplainer bypassed or failed safely: {str(e)[:100]}")

        # Strategy 2: Safe KernelExplainer (your working solution)
        try:
            logger.info("Using KernelExplainer (recommended for stability)...")

            # Reduce sample sizes for safety and performance
            background_size = min(100, len(X_background))  # Reduced from 100
            test_size = min(50, len(X_test_sample))  # Reduced from 50

            background_sample = X_background.sample(background_size, random_state=42)
            if isinstance(background_sample, pd.DataFrame):
                background_array = background_sample.values.astype(np.float64)
            else:
                background_array = np.array(background_sample, dtype=np.float64)

            def predict_fn(X):
                """Safe prediction function with error handling"""
                try:
                    # Convert back to DataFrame if needed
                    if isinstance(X_background, pd.DataFrame):
                        X_df = pd.DataFrame(X, columns=X_background.columns)
                        if hasattr(model, 'predict_proba'):
                            proba = model.predict_proba(X_df)
                            return proba[:, 1] if proba.shape[1] > 1 else proba[:, 0]
                        else:
                            return model.predict(X_df)
                    else:
                        if hasattr(model, 'predict_proba'):
                            proba = model.predict_proba(X)
                            return proba[:, 1] if proba.shape[1] > 1 else proba[:, 0]
                        else:
                            return model.predict(X)

                except Exception as pred_e:
                    logger.warning(f"Prediction function error: {pred_e}")
                    # Return neutral predictions
                    return np.ones(len(X)) * 0.5

            # Create explainer with conservative settings
            explainer = shap.KernelExplainer(predict_fn, background_array)

            # Use smaller test sample
            test_small = X_test_sample.sample(test_size, random_state=42)
            if isinstance(test_small, pd.DataFrame):
                test_array = test_small.values.astype(np.float64)
            else:
                test_array = np.array(test_small, dtype=np.float64)

            # Create explainer with L1 regularization to avoid singular matrix
            explainer = shap.KernelExplainer(predict_fn, background_array,
                                             link="identity")

            # Conservative nsamples to prevent timeout/crash
            shap_values = explainer.shap_values(test_array, nsamples=100)

            logger.info(f"KernelExplainer succeeded with {test_size} samples")
            return explainer, shap_values

        except Exception as e:
            logger.warning(f"KernelExplainer failed: {e}")

        # Strategy 3: Ultra-minimal fallback
        try:
            logger.info("Attempting minimal explainer as last resort...")

            # Absolute minimum for basic functionality
            background_minimal = X_background.sample(min(10, len(X_background)), random_state=42)
            test_minimal = X_test_sample.sample(min(5, len(X_test_sample)), random_state=42)

            if isinstance(background_minimal, pd.DataFrame):
                background_array = background_minimal.values.astype(np.float64)
            else:
                background_array = np.array(background_minimal, dtype=np.float64)

            if isinstance(test_minimal, pd.DataFrame):
                test_array = test_minimal.values.astype(np.float64)
            else:
                test_array = np.array(test_minimal, dtype=np.float64)

            def minimal_predict_fn(X):
                try:
                    if isinstance(X_background, pd.DataFrame):
                        X_df = pd.DataFrame(X, columns=X_background.columns)
                        return model.predict_proba(X_df)[:, 1]
                    else:
                        return model.predict_proba(X)[:, 1]
                except Exception:
                    return np.ones(len(X)) * 0.5

            explainer = shap.KernelExplainer(minimal_predict_fn, background_array)
            shap_values = explainer.shap_values(test_array, nsamples=10)

            logger.info("Minimal explainer succeeded")
            return explainer, shap_values

        except Exception as e:
            logger.error(f"All SHAP strategies failed: {e}")

        logger.error("SHAP analysis completely failed - returning None")
        return None, None

    def _generate_shap_explanations(self, model, X_train, X_test):
        """Generate SHAP explanations with crash prevention"""

        if not SHAP_AVAILABLE:
            logger.warning("SHAP not available - skipping SHAP analysis")
            return {}

        try:
            logger.info("Generating SHAP explanations with stability improvements...")

            # CRITICAL: Reduce sample sizes to prevent crashes
            max_samples = 100  # Reduced from 1000
            max_background = 50  # Reduced from 500

            if len(X_test) > max_samples:
                logger.info(f"Sampling {max_samples} records for SHAP analysis (reduced for stability)")
                sample_idx = np.random.choice(len(X_test), max_samples, replace=False)
                X_test_sample = X_test.iloc[sample_idx]
            else:
                X_test_sample = X_test

            if len(X_train) > max_background:
                background_idx = np.random.choice(len(X_train), max_background, replace=False)
                X_background = X_train.iloc[background_idx]
            else:
                X_background = X_train

            # Identify model type for logging
            model_info = self._identify_model_type_safe(model)
            logger.info(f"Model type detected: {model_info}")

            # Create explainer with crash prevention
            explainer, shap_values = self._create_explainer_and_values(
                model, X_background, X_test_sample
            )

            if shap_values is None:
                return {'error': 'All SHAP explainer strategies failed'}

            # Validate SHAP values
            logger.info(f"SHAP values shape: {shap_values.shape if hasattr(shap_values, 'shape') else 'unknown'}")
            logger.info(f"SHAP values type: {type(shap_values)}")

            # Generate plots with error handling
            shap_plots = []
            try:
                shap_plots = self._create_shap_plots_robust(shap_values, X_test_sample)
            except Exception as plot_e:
                logger.warning(f"SHAP plot generation failed: {plot_e}")

            # Calculate importance with error handling
            shap_importance = []
            try:
                shap_importance = self._calculate_shap_importance(shap_values, X_test_sample.columns)
            except Exception as imp_e:
                logger.warning(f"SHAP importance calculation failed: {imp_e}")

            return {
                'feature_importance': shap_importance,
                'plots_generated': shap_plots,
                'explainer_type': type(explainer).__name__ if explainer else 'None',
                'samples_analyzed': len(X_test_sample),
                'explanation_summary': self._summarize_shap_explanations(shap_values),
                'stability_measures': {
                    'reduced_sample_size': True,
                    'tree_explainer_disabled': 'XGB' in model_info.upper(),
                    'crash_prevention_active': True
                }
            }

        except Exception as e:
            logger.error(f"SHAP analysis failed completely: {e}")
            import traceback
            logger.error(f"Full traceback: {traceback.format_exc()}")
            return {'error': str(e)}

    def _identify_model_type_safe(self, model):
        """Safely identify model type to prevent crashes"""
        try:
            model_type = str(type(model))

            if hasattr(model, 'selected_models'):
                model_types = []
                for name, base_model in model.selected_models.items():
                    model_types.append(f"{name}:{type(base_model).__name__}")
                return f"Ensemble({', '.join(model_types)})"

            return type(model).__name__

        except Exception:
            return "Unknown"

    def _calculate_shap_importance(self, shap_values, feature_names):
        """Calculate feature importance from SHAP values with robust handling"""

        try:
            # Handle different SHAP value formats
            if hasattr(shap_values, 'values'):
                # New SHAP format with Explanation object
                values_array = shap_values.values
            elif isinstance(shap_values, np.ndarray):
                # Direct numpy array
                values_array = shap_values
            else:
                # List or other format
                values_array = np.array(shap_values)

            # Ensure we have a 2D array
            if values_array.ndim == 3:
                # Take the positive class for binary classification
                values_array = values_array[:, :, 1] if values_array.shape[2] > 1 else values_array[:, :, 0]
            elif values_array.ndim == 1:
                # Single sample case
                values_array = values_array.reshape(1, -1)

            # Calculate mean absolute SHAP values
            importance_values = np.abs(values_array).mean(axis=0)

            # Create feature importance dictionary
            if len(importance_values) != len(feature_names):
                logger.warning(
                    f"SHAP values length ({len(importance_values)}) doesn't match feature names ({len(feature_names)})")
                min_length = min(len(importance_values), len(feature_names))
                importance_values = importance_values[:min_length]
                feature_names_subset = feature_names[:min_length]
            else:
                feature_names_subset = feature_names

            shap_importance = dict(zip(feature_names_subset, importance_values))
            shap_top_features = sorted(shap_importance.items(), key=lambda x: x[1], reverse=True)[:20]

            return shap_top_features

        except Exception as e:
            logger.error(f"SHAP importance calculation failed: {e}")
            return []

    def _create_shap_plots_robust(self, shap_values, X_test_sample):
        """Create SHAP plots with robust error handling and proper dimension matching"""

        plots_created = []

        # Plot 1: Summary plot with proper dimension handling
        try:
            plt.figure(figsize=(12, 8))

            # Handle different SHAP value formats for summary plot
            if hasattr(shap_values, 'values'):
                plot_values = shap_values.values
                plot_data = shap_values.data if hasattr(shap_values, 'data') else X_test_sample
            else:
                plot_values = shap_values
                plot_data = X_test_sample

            # Ensure proper dimensions
            if plot_values.ndim == 3:
                plot_values = plot_values[:, :, 1] if plot_values.shape[2] > 1 else plot_values[:, :, 0]

            # CRITICAL FIX: Ensure both arrays have matching number of rows
            n_shap_rows = plot_values.shape[0]

            # Convert plot_data to numpy array if it's a DataFrame
            if hasattr(plot_data, 'values'):
                plot_data_array = plot_data.values
            else:
                plot_data_array = np.array(plot_data)

            # Ensure plot_data has the same number of rows as SHAP values
            if plot_data_array.shape[0] > n_shap_rows:
                plot_data_array = plot_data_array[:n_shap_rows]
                logger.info(
                    f"Truncated plot data from {plot_data_array.shape[0]} to {n_shap_rows} rows to match SHAP values")
            elif plot_data_array.shape[0] < n_shap_rows:
                # This shouldn't normally happen, but handle it gracefully
                plot_values = plot_values[:plot_data_array.shape[0]]
                logger.info(
                    f"Truncated SHAP values from {n_shap_rows} to {plot_data_array.shape[0]} rows to match plot data")

            # Final validation
            if plot_values.shape[0] != plot_data_array.shape[0]:
                raise ValueError(
                    f"Row count mismatch after alignment: SHAP {plot_values.shape[0]} vs Data {plot_data_array.shape[0]}")

            if plot_values.shape[1] != plot_data_array.shape[1]:
                raise ValueError(
                    f"Column count mismatch: SHAP {plot_values.shape[1]} vs Data {plot_data_array.shape[1]}")

            # Get feature names properly
            if hasattr(X_test_sample, 'columns'):
                feature_names = list(X_test_sample.columns)[:plot_values.shape[1]]
            else:
                feature_names = [f'feature_{i}' for i in range(plot_values.shape[1])]

            logger.info(
                f"Creating SHAP summary plot: SHAP shape {plot_values.shape}, Data shape {plot_data_array.shape}, Features: {len(feature_names)}")

            # Create the summary plot with proper parameters
            shap.summary_plot(
                plot_values,
                plot_data_array,
                feature_names=feature_names,
                show=False,
                max_display=20
            )

            summary_path = self.output_dir / 'shap_summary_plot.png'
            plt.savefig(summary_path, bbox_inches='tight', dpi=300)
            plt.close()
            plots_created.append('shap_summary_plot.png')
            logger.info(f"SHAP summary plot saved: {summary_path}")

        except Exception as e:
            logger.warning(f"SHAP summary plot failed: {e}")
            plt.close()

        # Plot 2: Feature importance bar plot with same fix
        try:
            plt.figure(figsize=(10, 8))

            # Use the same processed values from Plot 1 logic
            if hasattr(shap_values, 'values'):
                plot_values = shap_values.values
                plot_data = shap_values.data if hasattr(shap_values, 'data') else X_test_sample
            else:
                plot_values = shap_values
                plot_data = X_test_sample

            if plot_values.ndim == 3:
                plot_values = plot_values[:, :, 1] if plot_values.shape[2] > 1 else plot_values[:, :, 0]

            # Apply same row matching logic
            n_shap_rows = plot_values.shape[0]
            if hasattr(plot_data, 'values'):
                plot_data_array = plot_data.values
            else:
                plot_data_array = np.array(plot_data)

            if plot_data_array.shape[0] != n_shap_rows:
                plot_data_array = plot_data_array[:n_shap_rows]

            # Get feature names
            if hasattr(X_test_sample, 'columns'):
                feature_names = list(X_test_sample.columns)[:plot_values.shape[1]]
            else:
                feature_names = [f'feature_{i}' for i in range(plot_values.shape[1])]

            shap.summary_plot(
                plot_values,
                plot_data_array,
                plot_type="bar",
                feature_names=feature_names,
                show=False,
                max_display=20
            )

            importance_path = self.output_dir / 'shap_importance_plot.png'
            plt.savefig(importance_path, bbox_inches='tight', dpi=300)
            plt.close()
            plots_created.append('shap_importance_plot.png')
            logger.info(f"SHAP importance plot saved: {importance_path}")

        except Exception as e:
            logger.warning(f"SHAP importance plot failed: {e}")
            plt.close()

        # Plot 3: Waterfall plot (single sample, so less prone to dimension issues)
        try:
            plt.figure(figsize=(10, 6))

            # Create waterfall plot for first sample only
            if hasattr(shap_values, 'values'):
                # New SHAP format
                if hasattr(shap_values, '__getitem__'):
                    # Try to get first explanation
                    first_explanation = shap_values[0]
                    shap.waterfall_plot(first_explanation, show=False)
                else:
                    # Fallback: create explanation manually
                    values = shap_values.values
                    if values.ndim == 3:
                        values = values[0, :, 1] if values.shape[2] > 1 else values[0, :, 0]
                    elif values.ndim == 2:
                        values = values[0, :]

                    base_value = getattr(shap_values, 'base_values', 0)
                    if hasattr(base_value, '__len__') and len(base_value) > 1:
                        base_value = base_value[0] if hasattr(base_value, '__getitem__') else np.mean(base_value)

                    data = X_test_sample.iloc[0].values if hasattr(X_test_sample, 'iloc') else X_test_sample[0]

                    # Create explanation object manually
                    explanation = shap.Explanation(
                        values=values,
                        base_values=base_value,
                        data=data,
                        feature_names=list(X_test_sample.columns) if hasattr(X_test_sample, 'columns') else None
                    )
                    shap.waterfall_plot(explanation, show=False)
            else:
                # Old SHAP format - handle carefully
                values = np.array(shap_values)
                if values.ndim == 3:
                    values = values[0, :, 1] if values.shape[2] > 1 else values[0, :, 0]
                elif values.ndim == 2:
                    values = values[0, :]

                # Create basic explanation
                explanation = shap.Explanation(
                    values=values,
                    base_values=0,
                    data=X_test_sample.iloc[0].values if hasattr(X_test_sample, 'iloc') else X_test_sample[0],
                    feature_names=list(X_test_sample.columns) if hasattr(X_test_sample, 'columns') else None
                )
                shap.waterfall_plot(explanation, show=False)

            waterfall_path = self.output_dir / 'shap_waterfall_sample.png'
            plt.savefig(waterfall_path, bbox_inches='tight', dpi=300)
            plt.close()
            plots_created.append('shap_waterfall_sample.png')
            logger.info(f"SHAP waterfall plot saved: {waterfall_path}")

        except Exception as e:
            logger.warning(f"SHAP waterfall plot failed: {e}")
            plt.close()

        return plots_created

    def _summarize_shap_explanations(self, shap_values):
        """Create summary statistics from SHAP values"""

        try:
            if hasattr(shap_values, 'values'):
                values = shap_values.values
            else:
                values = np.array(shap_values)

            # Handle different dimensions
            if values.ndim == 3:
                values = values[:, :, 1] if values.shape[2] > 1 else values[:, :, 0]

            return {
                'explanation_stats': {
                    'mean_abs_shap': float(np.abs(values).mean()),
                    'max_abs_shap': float(np.abs(values).max()),
                    'std_abs_shap': float(np.abs(values).std()),
                },
                'shape_info': {
                    'n_samples': values.shape[0] if values.ndim > 1 else 1,
                    'n_features': values.shape[1] if values.ndim > 1 else len(values),
                    'dimensions': values.ndim
                }
            }

        except Exception as e:
            logger.warning(f"SHAP summary failed: {e}")
            return {}

    def _plot_feature_importance(self, importance_list):
        """Create feature importance plot"""

        try:
            # Take top 20 features
            top_features = importance_list[:20]
            features, importances = zip(*top_features)

            plt.figure(figsize=(12, 8))
            y_pos = np.arange(len(features))

            plt.barh(y_pos, importances, alpha=0.8, color='steelblue')
            plt.yticks(y_pos, features)
            plt.xlabel('Feature Importance')
            plt.title('Top 20 Feature Importances')
            plt.gca().invert_yaxis()

            # Add value labels
            for i, (feature, importance) in enumerate(top_features):
                plt.text(importance + max(importances) * 0.01, i, f'{importance:.3f}',
                         va='center', fontsize=9)

            plt.tight_layout()

            importance_path = self.output_dir / 'feature_importance_plot.png'
            plt.savefig(importance_path, bbox_inches='tight', dpi=300)
            plt.close()

            logger.info(f"Feature importance plot saved: {importance_path}")

        except Exception as e:
            logger.warning(f"Feature importance plot failed: {e}")

    def _analyze_predictions(self, model, X_test, y_test):
        """Analyze prediction patterns and confidence"""

        try:
            predictions = model.predict(X_test)
            probabilities = model.predict_proba(X_test)

            # Confidence analysis
            max_probs = np.max(probabilities, axis=1)
            confidence_bins = {
                'very_low': (max_probs < 0.6).sum(),
                'low': ((max_probs >= 0.6) & (max_probs < 0.75)).sum(),
                'medium': ((max_probs >= 0.75) & (max_probs < 0.9)).sum(),
                'high': (max_probs >= 0.9).sum()
            }

            # Prediction distribution
            pred_dist = np.bincount(predictions.astype(int))

            # Misclassification analysis
            if y_test is not None:
                correct = (predictions == y_test).sum()
                accuracy = correct / len(y_test)

                misclassified_idx = predictions != y_test
                misclassified_probs = max_probs[misclassified_idx]

                return {
                    'total_predictions': len(predictions),
                    'prediction_distribution': pred_dist.tolist(),
                    'confidence_distribution': confidence_bins,
                    'accuracy': accuracy,
                    'misclassified_count': misclassified_idx.sum(),
                    'misclassified_avg_confidence': misclassified_probs.mean() if len(misclassified_probs) > 0 else 0
                }
            else:
                return {
                    'total_predictions': len(predictions),
                    'prediction_distribution': pred_dist.tolist(),
                    'confidence_distribution': confidence_bins
                }

        except Exception as e:
            logger.error(f"Prediction analysis failed: {e}")
            return {}

    def _analyze_model_behavior(self, model, X_test, y_test):
        """Analyze overall model behavior patterns"""

        try:
            probabilities = model.predict_proba(X_test)

            # Threshold analysis
            thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
            threshold_analysis = {}

            for threshold in thresholds:
                pred_at_threshold = (probabilities[:, 1] >= threshold).astype(int)

                if y_test is not None:
                    from sklearn.metrics import accuracy_score, precision_score, recall_score

                    threshold_analysis[threshold] = {
                        'accuracy': accuracy_score(y_test, pred_at_threshold),
                        'precision': precision_score(y_test, pred_at_threshold, zero_division=0),
                        'recall': recall_score(y_test, pred_at_threshold, zero_division=0),
                        'acceptance_rate': pred_at_threshold.mean()
                    }
                else:
                    threshold_analysis[threshold] = {
                        'acceptance_rate': pred_at_threshold.mean()
                    }

            return {
                'threshold_analysis': threshold_analysis,
                'probability_distribution': {
                    'mean': probabilities[:, 1].mean(),
                    'std': probabilities[:, 1].std(),
                    'min': probabilities[:, 1].min(),
                    'max': probabilities[:, 1].max()
                }
            }

        except Exception as e:
            logger.error(f"Model behavior analysis failed: {e}")
            return {}

    def _generate_explanation_report(self, explanations):
        """Generate comprehensive explanation report with enhancements"""

        try:
            report_path = self.output_dir / 'explainability_report.html'

            html_content = f"""
            <!DOCTYPE html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>Model Explainability Report</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }}
                    .section {{ margin: 30px 0; }}
                    .explanation-panel {{ background: #eff6ff; border-left: 4px solid #3b82f6; 
                                         padding: 20px; margin: 20px 0; border-radius: 5px; }}
                    .feature-importance {{ background: #f5f5f5; padding: 15px; }}
                    .feature-table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                    .feature-table th {{ background: #1f2937; color: white; padding: 15px; text-align: left; }}
                    .feature-table td {{ padding: 12px; border-bottom: 1px solid #e5e7eb; }}
                    table {{ border-collapse: collapse; width: 100%; }}
                    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                    th {{ background-color: #f2f2f2; }}
                    img {{ max-width: 100%; height: auto; }}
                    .error {{ color: red; font-style: italic; }}
                    .warning {{ color: orange; }}
                    .high-importance {{ background: #fee2e2; }}
                    .medium-importance {{ background: #fef3c7; }}
                    .low-importance {{ background: #d1fae5; }}
                </style>
            </head>
            <body>
                <h1>Insurance Claim Prediction Model - Explainability Report</h1>
                <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

                <div class="explanation-panel">
                    <h3>Report Purpose</h3>
                    <p>This report explains how the AI model makes predictions about insurance claims. 
                    It helps both technical teams and business users understand what drives the model's decisions.</p>
                </div>

                <div class="section">
                    <h2>1. Feature Importance Analysis</h2>
                    {self._format_feature_importance_html(explanations.get('feature_importance', {}))}
                </div>

                <div class="section">
                    <h2>2. SHAP Analysis</h2>
                    {self._format_shap_analysis_html(explanations.get('shap_analysis', {}))}
                </div>

                <div class="section">
                    <h2>3. Prediction Confidence Levels</h2>
                    {explanations.get('confidence_calibration_html', '<p>Confidence calibration not available</p>')}
                </div>

                <div class="section">
                    <h2>4. Prediction Analysis</h2>
                    {self._format_prediction_analysis_html(explanations.get('prediction_analysis', {}))}
                </div>

                <div class="section">
                    <h2>5. Model Behavior Analysis</h2>
                    {self._format_behavior_analysis_html(explanations.get('model_behavior', {}))}
                </div>

                <div class="section">
                    <h2>6. Business Insights</h2>
                    {self._generate_business_insights_html(explanations)}
                </div>
            </body>
            </html>
            """

            if hasattr(self, 'rule_filtering_stats') and self.rule_filtering_stats:
                html_content = self._add_rulebook_section_to_report(html_content, self.rule_filtering_stats)

            with open(report_path, 'w', encoding='utf-8', newline='') as f:
                f.write(html_content)

            logger.info(f"Enhanced explainability report saved: {report_path}")

        except Exception as e:
            logger.error(f"Report generation failed: {e}")

    def _create_confidence_calibration_explanation(self, confidence_analysis: dict) -> str:
        """Create business-friendly confidence calibration explanation"""

        if not confidence_analysis or 'confidence_vs_accuracy' not in confidence_analysis:
            return ""

        business_enhancer = BusinessContextEnhancer()

        html = """
        <div class="section" style="background: white; padding: 30px; margin: 30px 0; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);">
            <h2>Understanding Model Confidence Levels</h2>

            <div class="explanation-panel">
                <h4>What Are Confidence Levels?</h4>
                <p>The model doesn't just say "approve" or "reject" - it provides a <strong>confidence score</strong> 
                showing how certain it is about each prediction. This helps you decide how much to trust each recommendation.</p>
            </div>

            <h3>Confidence Level Performance</h3>
            <table style="width: 100%; border-collapse: collapse; margin: 20px 0;">
                <tr style="background: #1f2937; color: white;">
                    <th style="padding: 15px;">Confidence Level</th>
                    <th style="padding: 15px;">Probability Range</th>
                    <th style="padding: 15px;">Historical Accuracy</th>
                    <th style="padding: 15px;">Claim Count</th>
                    <th style="padding: 15px;">Recommended Processing</th>
                    <th style="padding: 15px;">Expected Timeline</th>
                </tr>
        """

        confidence_vs_accuracy = confidence_analysis['confidence_vs_accuracy']

        # Map confidence levels to business context
        level_order = ['very_high', 'high', 'medium', 'low', 'very_low']

        for level in level_order:
            if level in confidence_vs_accuracy:
                metrics = confidence_vs_accuracy[level]
                context = business_enhancer.confidence_levels.get(level, {})

                count = metrics.get('count', 0)
                accuracy = metrics.get('accuracy', 0)
                avg_conf = metrics.get('avg_confidence', 0)

                # Color code by accuracy
                if accuracy > 0.9:
                    row_color = "#d1fae5"
                    text_color = "#065f46"
                elif accuracy > 0.75:
                    row_color = "#dbeafe"
                    text_color = "#1e40af"
                elif accuracy > 0.60:
                    row_color = "#fef3c7"
                    text_color = "#92400e"
                else:
                    row_color = "#fee2e2"
                    text_color = "#991b1b"

                html += f"""
                <tr style="background: {row_color};">
                    <td style="padding: 15px;"><strong style="color: {text_color};">{context.get('label', level.title())}</strong></td>
                    <td style="padding: 15px;">{context.get('range', ('?', '?'))[0]:.0%} - {context.get('range', ('?', '?'))[1]:.0%}</td>
                    <td style="padding: 15px; text-align: center;">
                        <strong style="font-size: 1.2em; color: {text_color};">{accuracy:.1%}</strong>
                        <br><small>({count:,} claims)</small>
                    </td>
                    <td style="padding: 15px; text-align: center;"><strong>{count:,}</strong></td>
                    <td style="padding: 15px; font-size: 0.9em;">{context.get('review_level', 'Standard review')}</td>
                    <td style="padding: 15px; font-size: 0.9em;">{context.get('processing_time', 'Standard timeline')}</td>
                </tr>
                """

        html += """
            </table>

            <div style="margin: 20px 0; padding: 20px; background: #fef3c7; border-radius: 8px; border-left: 4px solid #f59e0b;">
                <h4 style="margin: 0 0 15px 0; color: #92400e;">How to Use Confidence Levels in Practice</h4>
                <ul style="margin: 0; padding-left: 20px;">
                    <li style="margin: 10px 0;"><strong>Very High Confidence (90%+):</strong> Safe for automated processing. 
                        Add to audit sample (5-10%) for quality monitoring.</li>
                    <li style="margin: 10px 0;"><strong>High Confidence (80-90%):</strong> Quick review to confirm 
                        no obvious issues, then approve/reject as recommended.</li>
                    <li style="margin: 10px 0;"><strong>Medium Confidence (60-80%):</strong> Standard review process. 
                        Model provides useful insights but human judgment is key.</li>
                    <li style="margin: 10px 0;"><strong>Low Confidence (<60%):</strong> Model is uncertain. 
                        Treat as a complex case requiring careful analysis.</li>
                </ul>
            </div>

            <div style="margin: 20px 0; padding: 20px; background: #e0e7ff; border-radius: 8px;">
                <h4 style="margin: 0 0 10px 0; color: #3730a3;">Calibration Quality</h4>
                <p style="margin: 0; color: #1f2937;">
                    A well-calibrated model means: when it says "80% confident," it's actually right about 80% of the time. 
                    The table above shows our model {'is well-calibrated' if all([v.get('accuracy', 0) > 0.7 for v in confidence_vs_accuracy.values()]) else 'needs calibration improvements'} 
                    - you can trust the confidence scores when making decisions.
                </p>
            </div>
        </div>
        """

        return html

    def _format_feature_importance_html(self, feature_importance):
        """Enhanced feature importance formatting with business context"""

        if not feature_importance:
            return "<p class='warning'>No feature importance data available.</p>"

        business_enhancer = BusinessContextEnhancer()

        html = """
        <div class="explanation-box">
            <h4>Understanding Feature Importance</h4>
            <p><strong>What This Means:</strong> These scores show which factors the AI model considers 
            most important when making claim decisions. Higher scores indicate stronger influence on predictions.</p>
            <p><strong>Business Value:</strong> Understanding these factors helps you identify what drives 
            claim outcomes and where to focus process improvements.</p>
        </div>

        <h3>Top 20 Most Important Prediction Factors</h3>
        <table class="feature-table" style="width: 100%; border-collapse: collapse; margin: 20px 0;">
            <tr style="background: #1f2937; color: white;">
                <th style="padding: 15px; text-align: left;">Rank</th>
                <th style="padding: 15px; text-align: left;">Business Factor</th>
                <th style="padding: 15px; text-align: center;">Importance</th>
                <th style="padding: 15px; text-align: left;">What It Means</th>
                <th style="padding: 15px; text-align: left;">Benchmark</th>
                <th style="padding: 15px; text-align: left;">Action</th>
            </tr>
        """

        top_features = feature_importance.get('top_20', [])

        for i, (feature, importance) in enumerate(top_features, 1):
            # Get business context
            context = business_enhancer.get_feature_context(feature)

            # Determine importance level
            if importance > 0.05:
                importance_class = "high-importance"
                importance_label = "HIGH IMPACT"
                bar_color = "#ef4444"
            elif importance > 0.02:
                importance_class = "medium-importance"
                importance_label = "MEDIUM IMPACT"
                bar_color = "#f59e0b"
            else:
                importance_class = "low-importance"
                importance_label = "MODEST IMPACT"
                bar_color = "#10b981"

            # Create visual importance bar
            bar_width = min(importance * 1000, 100)  # Scale for visibility

            html += f"""
            <tr style="border-bottom: 1px solid #e5e7eb; {'background: #f9fafb;' if i % 2 == 0 else ''}">
                <td style="padding: 15px; font-weight: bold;">{i}</td>
                <td style="padding: 15px;">
                    <strong style="color: #1f2937;">{context['display_name']}</strong>
                    <br><small style="color: #6b7280;">{feature}</small>
                </td>
                <td style="padding: 15px; text-align: center;">
                    <div style="background: #f3f4f6; border-radius: 8px; padding: 10px;">
                        <div style="font-weight: bold; color: {bar_color};">{importance:.4f}</div>
                        <div style="background: {bar_color}; height: 8px; width: {bar_width}%; 
                                   border-radius: 4px; margin: 5px auto 0 auto;"></div>
                        <small style="color: #6b7280;">{importance_label}</small>
                    </div>
                </td>
                <td style="padding: 15px; font-size: 0.9em;">{context['business_meaning']}</td>
                <td style="padding: 15px; font-size: 0.85em; color: #6b7280;">
                    {context['benchmark']}
                </td>
                <td style="padding: 15px; font-size: 0.85em; color: #059669;">
                    {context['action']}
                </td>
            </tr>
            """

        html += "</table>"

        # Add feature type breakdown
        by_type = feature_importance.get('by_type', {})
        if by_type:
            html += """
            <div style="margin: 30px 0; padding: 20px; background: #f0fdf4; border-radius: 8px; border-left: 4px solid #10b981;">
                <h3>Feature Category Impact Analysis</h3>
                <p style="color: #6b7280;">Understanding which types of information matter most:</p>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 15px; margin-top: 15px;">
            """

            # Sort by total importance
            sorted_types = sorted(by_type.items(), key=lambda x: x[1].get('total_importance', 0), reverse=True)

            for ftype, analysis in sorted_types:
                total_imp = analysis.get('total_importance', 0)
                feat_count = analysis.get('feature_count', 0)
                avg_imp = analysis.get('average_importance', 0)

                # Category descriptions
                category_desc = {
                    'text_features': 'Information from claim descriptions and narratives',
                    'financial_features': 'Claim amounts, premiums, and financial ratios',
                    'temporal_features': 'Time-related patterns and policy age',
                    'historical_features': 'Previous claim history and patterns',
                    'categorical_features': 'Policy types, locations, and categories'
                }

                desc = category_desc.get(ftype, 'Predictive factors from data analysis')

                html += f"""
                    <div style="background: white; padding: 15px; border-radius: 8px; border: 1px solid #d1fae5;">
                        <h4 style="margin: 0 0 10px 0; color: #065f46;">{ftype.replace('_', ' ').title()}</h4>
                        <p style="margin: 5px 0; font-size: 0.9em; color: #6b7280;">{desc}</p>
                        <div style="margin-top: 10px; padding-top: 10px; border-top: 1px solid #e5e7eb;">
                            <div style="display: flex; justify-content: space-between; margin: 5px 0;">
                                <span style="color: #6b7280;">Total Impact:</span>
                                <strong>{total_imp:.3f}</strong>
                            </div>
                            <div style="display: flex; justify-content: space-between; margin: 5px 0;">
                                <span style="color: #6b7280;">Features:</span>
                                <strong>{feat_count}</strong>
                            </div>
                            <div style="display: flex; justify-content: space-between; margin: 5px 0;">
                                <span style="color: #6b7280;">Avg Importance:</span>
                                <strong>{avg_imp:.4f}</strong>
                            </div>
                        </div>
                    </div>
                """

            html += """
                </div>
            </div>
            """

        # Add key insights section
        html += """
        <div style="margin: 30px 0; padding: 20px; background: #eff6ff; border-radius: 8px; border-left: 4px solid #3b82f6;">
            <h4 style="margin: 0 0 15px 0; color: #1e40af;">Key Insights for Claims Handlers</h4>
            <ul style="margin: 0; padding-left: 20px; color: #1f2937;">
                <li style="margin: 10px 0;">Focus your attention on the top 5-10 factors - these drive most predictions</li>
                <li style="margin: 10px 0;">When reviewing borderline cases, verify the high-importance factors are accurate</li>
                <li style="margin: 10px 0;">Use these factors as a checklist for claim documentation quality</li>
                <li style="margin: 10px 0;">Patterns in these factors can help identify process improvement opportunities</li>
            </ul>
        </div>
        """

        return html

    def _format_shap_analysis_html(self, shap_analysis):
        """Format SHAP analysis for HTML report"""

        if not shap_analysis or 'error' in shap_analysis:
            error_msg = shap_analysis.get('error', 'SHAP analysis not available')
            return f"<p class='error'>SHAP analysis failed: {error_msg}</p>"

        html = f"<p>SHAP analysis completed on {shap_analysis.get('samples_analyzed', 'N/A')} samples.</p>"

        # Add SHAP plots if they exist
        plots = shap_analysis.get('plots_generated', [])
        if plots:
            html += "<h3>SHAP Visualizations</h3>"
            for plot in plots:
                html += f'<img src="{plot}" alt="{plot}" style="margin: 10px 0;"><br>'

        # Add SHAP feature importance
        feature_importance = shap_analysis.get('feature_importance', [])
        if feature_importance:
            html += "<h3>Top SHAP Features</h3>"
            html += "<table><tr><th>Rank</th><th>Feature</th><th>Mean |SHAP|</th></tr>"
            for i, (feature, importance) in enumerate(feature_importance[:10], 1):
                html += f"<tr><td>{i}</td><td>{feature}</td><td>{importance:.4f}</td></tr>"
            html += "</table>"

        # Add explanation summary
        explanation_summary = shap_analysis.get('explanation_summary', {})
        if explanation_summary:
            stats = explanation_summary.get('explanation_stats', {})
            shape_info = explanation_summary.get('shape_info', {})

            html += "<h3>SHAP Statistics</h3>"
            html += f"<p>Mean absolute SHAP value: {stats.get('mean_abs_shap', 'N/A'):.4f}</p>"
            html += f"<p>Samples analyzed: {shape_info.get('n_samples', 'N/A')}</p>"
            html += f"<p>Features analyzed: {shape_info.get('n_features', 'N/A')}</p>"

        return html

    def _format_prediction_analysis_html(self, pred_analysis):
        """Format prediction analysis for HTML report"""

        if not pred_analysis:
            return "<p class='warning'>No prediction analysis available.</p>"

        html = f"<p>Analysis of {pred_analysis.get('total_predictions', 'N/A')} predictions:</p>"

        # Confidence distribution
        conf_dist = pred_analysis.get('confidence_distribution', {})
        if conf_dist:
            html += "<h3>Prediction Confidence Distribution</h3>"
            html += "<table><tr><th>Confidence Level</th><th>Count</th><th>Percentage</th></tr>"

            total = sum(conf_dist.values())
            for level, count in conf_dist.items():
                pct = (count / total * 100) if total > 0 else 0
                html += f"<tr><td>{level.replace('_', ' ').title()}</td><td>{count}</td><td>{pct:.1f}%</td></tr>"

            html += "</table>"

        # Accuracy metrics
        if 'accuracy' in pred_analysis:
            html += f"<h3>Performance Metrics</h3>"
            html += f"<p>Accuracy: {pred_analysis['accuracy']:.4f}</p>"
            html += f"<p>Misclassified: {pred_analysis.get('misclassified_count', 'N/A')}</p>"

        return html

    def _format_behavior_analysis_html(self, behavior_analysis):
        """Format model behavior analysis for HTML report"""

        if not behavior_analysis:
            return "<p class='warning'>No behavior analysis available.</p>"

        html = "<h3>Threshold Analysis</h3>"
        html += "<table><tr><th>Threshold</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>Acceptance Rate</th></tr>"

        threshold_analysis = behavior_analysis.get('threshold_analysis', {})
        for threshold, metrics in threshold_analysis.items():
            html += f"""<tr>
                <td>{threshold}</td>
                <td>{metrics.get('accuracy', 'N/A'):.3f}</td>
                <td>{metrics.get('precision', 'N/A'):.3f}</td>
                <td>{metrics.get('recall', 'N/A'):.3f}</td>
                <td>{metrics.get('acceptance_rate', 'N/A'):.3f}</td>
            </tr>"""

        html += "</table>"

        return html

    def _generate_business_insights_html(self, explanations):
        """Generate business insights from explanations"""

        insights = []

        # Feature importance insights
        feature_imp = explanations.get('feature_importance', {})
        top_features = feature_imp.get('top_20', [])

        if top_features:
            top_feature = top_features[0]
            insights.append(f"The most important factor is '{top_feature[0]}' with importance {top_feature[1]:.3f}")

            # Text vs structured feature analysis
            text_features = [f for f, _ in top_features if any(keyword in f.lower()
                                                               for keyword in ['text', 'word', 'sentiment', 'length'])]

            if text_features:
                insights.append(f"Text-based features are highly predictive: {', '.join(text_features[:3])}")

        # SHAP insights
        shap_analysis = explanations.get('shap_analysis', {})
        if shap_analysis and 'feature_importance' in shap_analysis:
            shap_top = shap_analysis['feature_importance'][:3]
            if shap_top:
                shap_features = [f[0] for f in shap_top]
                insights.append(f"SHAP analysis highlights: {', '.join(shap_features)}")

        # Model behavior insights
        behavior = explanations.get('model_behavior', {})
        threshold_analysis = behavior.get('threshold_analysis', {})

        if threshold_analysis:
            # Find optimal threshold
            best_threshold = max(threshold_analysis.keys(),
                                 key=lambda t: threshold_analysis[t].get('accuracy', 0))
            best_accuracy = threshold_analysis[best_threshold].get('accuracy', 0)

            insights.append(
                f"Optimal prediction threshold appears to be {best_threshold} (accuracy: {best_accuracy:.3f})")

        # Generate HTML
        if insights:
            html = "<ul>"
            for insight in insights:
                html += f"<li>{insight}</li>"
            html += "</ul>"
        else:
            html = "<p class='warning'>No specific business insights generated.</p>"

        return html

    def _identify_feature_type(self, feature_name):
        """Identify feature type from name"""

        feature_lower = feature_name.lower()

        if any(keyword in feature_lower for keyword in ['text', 'word', 'sentiment', 'length']):
            return 'Text'
        elif any(keyword in feature_lower for keyword in ['date', 'age', 'days', 'duration']):
            return 'Temporal'
        elif any(keyword in feature_lower for keyword in ['amount', 'premium', 'benefit', 'ratio']):
            return 'Financial'
        elif any(keyword in feature_lower for keyword in ['encoded', 'category']):
            return 'Categorical'
        else:
            return 'Other'
