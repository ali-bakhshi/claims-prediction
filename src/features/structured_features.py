# claim_prediction/src/features/structured_features.py
import logging
from typing import Dict, List

import numpy as np
import pandas as pd

from .base import BaseFeatureExtractor

logger = logging.getLogger(__name__)

OCCUPATIONAL_RISK_MAPPING = {
    'Sedentary': 1, 'Light': 2, 'Medium': 3, 'Heavy': 4, 'Very Heavy': 5, 'Unknown': 3
}

PERIOD_LOOKUP = {
    '0 weeks': 0, 'immediate': 0, '0': 0,
    '1 week': 7, '2 weeks': 14, '3 weeks': 21, '4 weeks': 28,
    '30 days': 30, '60 days': 60, '90 days': 90,
    '13 weeks': 91, '26 weeks': 182, '52 weeks': 365,
    '1 month': 30, '2 months': 60, '3 months': 90, '6 months': 182,
    '1 year': 365, '2 years': 730, '5 years': 1825, 'life': 36500,
    '65/65': 36500  # Age-based benefit period
}


class StructuredFeatureExtractor(BaseFeatureExtractor):
    """Extract features from structured data with proper base class implementation"""

    def __init__(self, config):
        super().__init__(config)
        self.label_encoders = {}
        self.scalers = {}
        self.expected_columns = self._define_expected_columns()
        self.fitted = False

        self.occupational_risk_mapping = OCCUPATIONAL_RISK_MAPPING
        self.period_lookup = PERIOD_LOOKUP

    def _safe_division(self, numerator: pd.Series, denominator: pd.Series, fill_value: float = 0.0) -> pd.Series:
        """Safely divide two series, handling zeros and nulls"""
        return np.where(
            (denominator.notna()) & (denominator != 0),
            numerator / denominator,
            fill_value
        )

    def _robust_categorical_encoder(self, df: pd.DataFrame, column: str, max_categories: int = 20) -> pd.DataFrame:
        """Robust categorical encoding with cardinality control"""
        features = pd.DataFrame(index=df.index)

        if column not in df.columns:
            logger.warning(f"Column {column} not found")
            return features

        try:
            # Clean and standardize the column
            col_clean = df[column].astype(str).str.strip().str.lower()
            col_clean = col_clean.replace(['nan', 'none', ''], 'unknown')

            # During fit, store top categories
            if not hasattr(self, 'categorical_mappings'):
                self.categorical_mappings = {}

            if column not in self.categorical_mappings:
                # Get top categories by frequency, keeping 'unknown' if it exists
                value_counts = col_clean.value_counts()
                top_categories = value_counts.head(max_categories - 1).index.tolist()

                # Always include 'unknown' as a category
                if 'unknown' not in top_categories:
                    top_categories.append('unknown')

                self.categorical_mappings[column] = {
                    'top_categories': top_categories,
                    'other_threshold': max_categories
                }

            # Apply the mapping
            top_categories = self.categorical_mappings[column]['top_categories']
            col_mapped = col_clean.apply(lambda x: x if x in top_categories else 'other')

            # Create binary features (more stable than one-hot for high cardinality)
            prefix = column.replace('claim', '').replace('occupation', 'occ')[:6]  # Short prefix

            # Create top-k binary features
            for category in top_categories[:10]:  # Limit to top 10 even if max_categories is higher
                features[f'{prefix}_{category}'] = (col_mapped == category).astype(int)

            # Add frequency-based features
            category_freq = col_clean.map(col_clean.value_counts())
            features[f'{prefix}_frequency'] = category_freq.fillna(1)
            features[f'{prefix}_is_rare'] = (category_freq <= 2).astype(int)

            logger.debug(f"Encoded {column}: {len(features.columns)} features created")

        except Exception as e:
            logger.error(f"Failed to encode {column}: {e}")
            features[f'{column}_unknown'] = 1

        return features

    def _create_robust_policy_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create policy features with better error handling and Australian context"""
        features = pd.DataFrame(index=df.index)

        # Sum Insured features with proper null handling
        if 'SumInsured' in df.columns:
            sum_insured = pd.to_numeric(df['SumInsured'], errors='coerce')

            # Handle nulls explicitly
            sum_insured_clean = sum_insured.fillna(0)
            features['sum_insured'] = sum_insured_clean
            features['has_sum_insured'] = sum_insured.notna().astype(int)

            # Australian-specific sum insured bands
            features['sum_insured_band_low'] = (sum_insured_clean <= 100000).astype(int)
            features['sum_insured_band_medium'] = ((sum_insured_clean > 100000) & (sum_insured_clean <= 500000)).astype(
                int)
            features['sum_insured_band_high'] = (sum_insured_clean > 500000).astype(int)

            # Log transform for skewed distribution
            features['sum_insured_log'] = np.log1p(sum_insured_clean)

        # Premium features with safe ratios
        if 'AnnualPremium' in df.columns:
            annual_premium = pd.to_numeric(df['AnnualPremium'], errors='coerce').fillna(0)
            features['annual_premium'] = annual_premium
            features['has_premium'] = (annual_premium > 0).astype(int)

            # Premium to sum insured ratio (safe division)
            if 'sum_insured' in features.columns:
                features['premium_rate'] = self._safe_division(
                    annual_premium,
                    features['sum_insured'],
                    fill_value=0
                ) * 1000  # Convert to rate per $1000 coverage

        # Waiting period with lookup table
        if 'WaitingPeriod' in df.columns:
            waiting_days = self._convert_period_lookup(df['WaitingPeriod'])
            features['waiting_period_days'] = waiting_days

            # Australian insurance standard waiting periods
            features['waiting_immediate'] = (waiting_days == 0).astype(int)
            features['waiting_standard'] = (waiting_days == 30).astype(int)
            features['waiting_extended'] = (waiting_days >= 90).astype(int)

        # Cover type features (Australian products)
        cover_products = ['LOSS OF INCOME', 'TRAUMA', 'TPD', 'ACCIDENTAL DEATH', 'LIFE']
        if 'CoverName' in df.columns:
            cover_clean = df['CoverName'].astype(str).str.upper()
            for product in cover_products:
                features[f'product_{product.lower().replace(" ", "_")}'] = cover_clean.str.contains(product,
                                                                                                    na=False).astype(
                    int)

        return features

    def _create_australian_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create Australian-specific temporal features"""
        features = pd.DataFrame(index=df.index)

        # Parse dates with Australian format preference
        date_columns = {
            'ClaimEventDate': 'claim',
            'policystartdate': 'policy_start',
            'ClaimCreatedDate': 'claim_created'
        }

        parsed_dates = {}
        for col, prefix in date_columns.items():
            if col in df.columns:
                # Explicitly handle Australian date format (d/m/yyyy)
                parsed_dates[prefix] = pd.to_datetime(df[col], dayfirst=True, errors='coerce')

        # Australian financial year features (July 1 - June 30)
        if 'claim' in parsed_dates:
            claim_date = parsed_dates['claim']

            # Financial year calculation
            claim_month = claim_date.dt.month
            claim_year = claim_date.dt.year
            fin_year = np.where(claim_month >= 7, claim_year + 1, claim_year)
            features['financial_year'] = fin_year

            # Financial year timing (important for Australian tax/super)
            features['claim_eofy_period'] = claim_month.isin([5, 6, 7]).astype(int)  # End of financial year
            features['claim_new_fy'] = (claim_month == 7).astype(int)  # New financial year

            # Australian public holiday periods (approximate)
            features['claim_christmas_period'] = claim_month.isin([12, 1]).astype(int)
            features['claim_easter_period'] = claim_month.isin([3, 4]).astype(int)

            # School holiday impact (4 main periods)
            features['claim_school_holidays'] = claim_month.isin([1, 4, 7, 10]).astype(int)

        # Policy timing features (avoid leakage)
        if 'claim' in parsed_dates and 'policy_start' in parsed_dates:
            policy_tenure = (parsed_dates['claim'] - parsed_dates['policy_start']).dt.days
            policy_tenure_safe = policy_tenure.fillna(0)
            features['policy_tenure_days'] = policy_tenure_safe

            # Policy lapse risk periods (Australian insurance patterns)
            features['policy_very_new'] = (policy_tenure_safe <= 30).astype(int)  # First month
            features['policy_cooling_off'] = (policy_tenure_safe <= 14).astype(int)  # Cooling-off period
            features['policy_first_year'] = (policy_tenure_safe <= 365).astype(int)

            # Anniversary proximity (claims near anniversaries are higher risk)
            days_to_anniversary = policy_tenure_safe % 365
            features['near_policy_anniversary'] = (
                    (days_to_anniversary <= 30) | (days_to_anniversary >= 335)
            ).astype(int)

        # Reporting delay (time from event to claim lodgment) - NOT from RTW
        if 'claim' in parsed_dates and 'claim_created' in parsed_dates:
            reporting_delay = (parsed_dates['claim_created'] - parsed_dates['claim']).dt.days
            reporting_delay_safe = reporting_delay.fillna(0).clip(lower=0)  # Can't report before event
            features['days_to_report'] = reporting_delay_safe

            # Reporting patterns
            features['immediate_reporting'] = (reporting_delay_safe <= 1).astype(int)
            features['delayed_reporting'] = (reporting_delay_safe > 30).astype(int)
            features['suspicious_delay'] = (reporting_delay_safe > 90).astype(int)

        return features

    def _create_leakage_safe_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create features that avoid future information leakage"""
        features = pd.DataFrame(index=df.index)

        # RTW features - only use ABSENCE of dates, not actual dates
        rtw_columns = ['InsuredRTWDate', 'MedicalRTWDate']
        for col in rtw_columns:
            if col in df.columns:
                prefix = col.replace('Date', '').lower()
                features[f'{prefix}_provided'] = df[col].notna().astype(int)
                # Don't use actual RTW dates as they're outcomes, not predictors

        # Flag features (safe as they represent application-time info)
        flag_columns = ['LivingOutsideAustraliaFlag', 'UrgentFinancialNeedFlag']
        for col in flag_columns:
            if col in df.columns:
                flag_name = col.replace('Flag', '').lower()
                flag_values = df[col].astype(str).str.upper().fillna('N')
                features[f'{flag_name}_flag'] = flag_values.isin(['Y', 'YES', '1', 'TRUE']).astype(int)

        # Claim status at application time (not final status)
        if 'claimstatus' in df.columns:
            # Only use initial status patterns, avoid final outcomes
            initial_status = df['claimstatus'].astype(str).str.lower()
            features['initial_status_open'] = initial_status.str.contains('open|pending|assess', na=False).astype(int)

        return features

    def _convert_period_lookup(self, period_series: pd.Series) -> pd.Series:
        """Convert period strings using lookup table with better error handling"""

        def lookup_period(period_text):
            if pd.isna(period_text):
                return 30  # Default waiting period

            period_clean = str(period_text).lower().strip()

            # Handle the specific case from your logs
            if period_clean == 'optimal cover - refer to policy document':
                logger.warning(f"Could not parse period: {period_text}, using default")
                return 30  # Default for unparseable periods

            # Direct lookup first
            if period_clean in PERIOD_LOOKUP:
                return PERIOD_LOOKUP[period_clean]

            # Handle variations
            for key, value in PERIOD_LOOKUP.items():
                if key in period_clean:
                    return value

            # Extract numbers as fallback
            import re
            numbers = re.findall(r'\d+', period_clean)
            if numbers:
                num = int(numbers[0])
                if 'week' in period_clean:
                    return num * 7
                elif 'month' in period_clean:
                    return num * 30
                elif 'year' in period_clean:
                    return num * 365
                elif 'day' in period_clean:
                    return num

            # Log the specific unparseable period only once per unique value
            if not hasattr(self, '_logged_unparseable_periods'):
                self._logged_unparseable_periods = set()

            if period_text not in self._logged_unparseable_periods:
                logger.warning(f"Could not parse period: {period_text}, using default")
                self._logged_unparseable_periods.add(period_text)

            return 30  # Conservative default

        return period_series.apply(lookup_period)

    def _define_expected_columns(self) -> Dict[str, List[str]]:
        """Define expected columns for different feature types"""
        return {
            'categorical': [
                'primarynatureofclaim', 'claimcause', 'occupationcategory',
                'claimeventtype', 'brand', 'CoverName', 'TPD_Definition'
            ],
            'numerical': [
                'age_at_claim', 'policy_tenure_days', 'days_to_report',
                'SumInsured', 'InstallmentPremium', 'AnnualPremium',
                'MonthlyIncomeBenefit'
            ],
            'flag': ['LivingOutsideAustraliaFlag', 'UrgentFinancialNeedFlag']
        }

    def fit(self, df: pd.DataFrame) -> 'StructuredFeatureExtractor':
        """Fit the structured feature extractor"""

        logger.info("Fitting StructuredFeatureExtractor on aggregated claim data...")

        if df.empty:
            raise ValueError("Cannot fit on empty DataFrame")

        # Store reference values for feature engineering
        self.reference_stats = {}

        # Calculate reference statistics for normalization
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if col in df.columns:
                col_series = pd.to_numeric(df[col], errors='coerce')
                if col_series.notna().any():
                    self.reference_stats[col] = {
                        'median': col_series.median(),
                        'mean': col_series.mean(),
                        'std': col_series.std(),
                        'q75': col_series.quantile(0.75),
                        'q25': col_series.quantile(0.25)
                    }

        # Initialize categorical mappings properly
        if not hasattr(self, 'categorical_mappings'):
            self.categorical_mappings = {}

        # Store categorical value mappings for consistent handling
        categorical_columns = [
            'primarynatureofclaim', 'claimcause', 'occupationcategory',
            'brand', 'CoverName', 'TPD_Definition'
        ]

        for col in categorical_columns:
            if col in df.columns:
                try:
                    # FIXED: Don't call _robust_categorical_encoder here, just store raw mappings
                    col_clean = df[col].astype(str).str.strip().str.lower()
                    col_clean = col_clean.replace(['nan', 'none', ''], 'unknown')

                    # Get top categories by frequency
                    value_counts = col_clean.value_counts()
                    top_categories = value_counts.head(19).index.tolist()  # Max 20-1 for 'other'

                    if 'unknown' not in top_categories:
                        top_categories.append('unknown')

                    self.categorical_mappings[col] = {
                        'top_categories': top_categories,
                        'other_threshold': 20
                    }

                    logger.debug(f"Stored {len(top_categories)} categories for {col}")

                except Exception as e:
                    logger.warning(f"Failed to process categorical mappings for {col}: {e}")
                    self.categorical_mappings[col] = {
                        'top_categories': ['unknown'],
                        'other_threshold': 20
                    }

        # Calculate feature names that will be generated
        self.fitted = True  # Allow transform to run during fitting
        try:
            sample_features = self.transform(df.head(1))
            self.feature_names_ = list(sample_features.columns)
        except Exception as e:
            self.fitted = False
            logger.error(f"Failed to determine feature names during fit: {e}")
            raise e

        logger.info(f"StructuredFeatureExtractor fitted: {len(self.feature_names_)} features")

        return self

    def get_feature_names(self) -> List[str]:
        """Get feature names generated by this extractor"""

        if not self.fitted:
            logger.warning("Structured extractor not fitted, returning empty feature list")
            return []

        return getattr(self, 'feature_names_', [])

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Enhanced transform with safe categorical handling"""

        if not self.fitted:
            raise ValueError("StructuredFeatureExtractor must be fitted first")

        features = []

        try:
            # 1. Robust policy features
            policy_features = self._create_robust_policy_features(df)
            features.append(policy_features)

            # 2. Australian temporal features
            temporal_features = self._create_australian_temporal_features(df)
            features.append(temporal_features)

            # 3. Leakage-safe features
            safe_features = self._create_leakage_safe_features(df)
            features.append(safe_features)

            # 4. Categorical encoding with cardinality control
            for col in ['primarynatureofclaim', 'claimcause', 'occupationdescription']:
                if col in df.columns:
                    cat_features = self._robust_categorical_encoder(df, col, max_categories=15)
                    features.append(cat_features)

            # 5. Sequence-based features from aggregation
            if any(col in df.columns for col in ['total_communications', 'communication_span_days']):
                sequence_features = self._create_sequence_features(df)
                features.append(sequence_features)
                logger.debug(f"Created {len(sequence_features.columns)} sequence features")

            # 6. Advanced features
            advanced_features = self._create_advanced_features(df)
            if not advanced_features.empty:
                features.append(advanced_features)

        except Exception as e:
            logger.error(f"Feature creation failed: {e}")
            # Return minimal features to prevent pipeline failure
            return pd.DataFrame(
                {'structured_dummy': [0] * len(df)},
                index=df.index
            )

        # Combine all features
        if features:
            try:
                combined = pd.concat(features, axis=1)

                # Remove duplicate columns that might arise from aggregation
                if combined.columns.duplicated().any():
                    combined = combined.loc[:, ~combined.columns.duplicated()]

                # Fill any remaining nulls
                combined = combined.fillna(0)

                return combined
            except Exception as e:
                logger.error(f"Feature combination failed: {e}")
                return pd.DataFrame(
                    {'structured_dummy': [0] * len(df)},
                    index=df.index
                )
        else:
            return pd.DataFrame(index=df.index)

    def _create_sequence_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create features from the aggregated sequence data"""

        features = pd.DataFrame(index=df.index)

        # Communication frequency features
        if 'total_communications' in df.columns:
            comm_total = pd.to_numeric(df['total_communications'], errors='coerce').fillna(0)
            features['total_communications'] = comm_total

            # Create communication frequency bins
            features['comm_frequency_low'] = (comm_total <= 2).astype(int)
            features['comm_frequency_medium'] = (
                    (comm_total > 2) & (comm_total <= 5)
            ).astype(int)
            features['comm_frequency_high'] = (comm_total > 5).astype(int)

        # Communication timing features
        if 'communication_span_days' in df.columns:
            span_days = pd.to_numeric(df['communication_span_days'], errors='coerce').fillna(0)
            features['communication_span_days'] = span_days

            # Rapid vs extended communication patterns
            features['rapid_resolution'] = (span_days <= 7).astype(int)
            features['extended_case'] = (span_days > 30).astype(int)

        if 'avg_days_between_comms' in df.columns:
            avg_days = pd.to_numeric(df['avg_days_between_comms'], errors='coerce').fillna(0)
            features['avg_days_between_comms'] = avg_days

            # Communication urgency indicators
            features['urgent_pattern'] = (avg_days <= 1).astype(int)
            features['delayed_pattern'] = (avg_days > 7).astype(int)

        # FIXED: Text trend features with proper categorical handling
        if 'text_length_trend' in df.columns:
            text_trend_clean = df['text_length_trend'].astype(str).str.lower().fillna('stable')

            features['text_trend_increasing'] = (text_trend_clean == 'increasing').astype(int)
            features['text_trend_decreasing'] = (text_trend_clean == 'decreasing').astype(int)
            features['text_trend_stable'] = (text_trend_clean == 'stable').astype(int)

        # Status change features
        if 'status_changes' in df.columns:
            status_changes = pd.to_numeric(df['status_changes'], errors='coerce').fillna(0)
            features['status_changes'] = status_changes
            features['multiple_status_changes'] = (status_changes > 2).astype(int)

        # Urgency features
        if 'urgency_flags_count' in df.columns:
            urgency_count = pd.to_numeric(df['urgency_flags_count'], errors='coerce').fillna(0)
            features['urgency_flags_count'] = urgency_count
            features['has_urgency_flags'] = (urgency_count > 0).astype(int)

        return features

    def validate_fitted_state(self) -> Dict[str, any]:
        """Validate the extractor's fitted state"""
        return {
            'is_fitted': self.fitted,
            'feature_count': len(getattr(self, 'feature_names_', [])),
            'has_reference_stats': bool(getattr(self, 'reference_stats', {})),
            'has_categorical_mappings': bool(getattr(self, 'categorical_mappings', {})),
            'feature_names': getattr(self, 'feature_names_', [])
        }

    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create cross-feature interaction features"""

        features = pd.DataFrame(index=df.index)

        # Communication pattern × demographic interactions
        if all(col in df.columns for col in ['total_communications', 'age_at_claim']):
            # Young claimants with high communication frequency (potential flag)
            age = pd.to_numeric(df['age_at_claim'], errors='coerce').fillna(40)
            comms = pd.to_numeric(df['total_communications'], errors='coerce').fillna(0)

            features['young_high_communication'] = ((age <= 35) & (comms > 5)).astype(int)
            comms_safe = comms.clip(lower=0).fillna(0)
            features['age_communication_interaction'] = age * np.log1p(comms_safe)

        # Text sentiment × sequence features
        if all(col in df.columns for col in ['communication_span_days', 'urgency_trend']):
            span_days = pd.to_numeric(df['communication_span_days'], errors='coerce').fillna(0)

            # Long cases with escalation (complex claims)
            has_escalation = df['urgency_trend'] == 'increasing' if 'urgency_trend' in df.columns else False
            features['long_escalating_case'] = ((span_days > 30) & has_escalation).astype(int)

        # Policy value × communication complexity
        if all(col in df.columns for col in ['sum_insured', 'total_communications']):
            sum_insured = pd.to_numeric(df['sum_insured'], errors='coerce').fillna(0)
            comms = pd.to_numeric(df['total_communications'], errors='coerce').fillna(1)

            # High-value claims with minimal communication (suspicious)
            features['high_value_low_communication'] = (
                    (sum_insured > 100000) & (comms <= 2)
            ).astype(int)

            # Communication intensity relative to claim value
            features['communication_per_dollar'] = comms / (sum_insured / 10000 + 1)

        # Early claim × communication patterns
        if all(col in df.columns for col in ['policy_tenure_days', 'days_to_report']):
            tenure = pd.to_numeric(df['policy_tenure_days'], errors='coerce').fillna(365)
            report_delay = pd.to_numeric(df['days_to_report'], errors='coerce').fillna(0)

            # Early claims with immediate reporting (potential fraud indicator)
            features['early_immediate_claim'] = (
                    (tenure <= 90) & (report_delay <= 1)
            ).astype(int)

            # Tenure-reporting interaction
            tenure_safe = tenure.clip(lower=0).fillna(0)
            report_delay_safe = report_delay.clip(lower=0).fillna(0)
            features['tenure_reporting_interaction'] = np.log1p(tenure_safe) * np.log1p(report_delay_safe + 1)

        # Medical content × decision indicators
        if all(col in df.columns for col in ['medical_content_ratio', 'decision_phrase_density']):
            medical_ratio = pd.to_numeric(df['medical_content_ratio'], errors='coerce').fillna(0)
            decision_density = pd.to_numeric(df['decision_phrase_density'], errors='coerce').fillna(0)

            # Low medical content but high decision density (administrative decisions)
            features['admin_heavy_decision'] = (
                    (medical_ratio < 0.3) & (decision_density > 0.5)
            ).astype(int)

            # Medical-decision interaction strength
            features['medical_decision_interaction'] = medical_ratio * decision_density

        # Stakeholder diversity × communication quality
        if all(col in df.columns for col in ['stakeholder_diversity', 'avg_information_completeness']):
            diversity = pd.to_numeric(df['stakeholder_diversity'], errors='coerce').fillna(0)
            completeness = pd.to_numeric(df['avg_information_completeness'], errors='coerce').fillna(0)

            # High stakeholder involvement with good information quality
            features['collaborative_high_quality'] = (
                    (diversity >= 2) & (completeness >= 5)
            ).astype(int)

            features['stakeholder_quality_interaction'] = diversity * completeness

        # Temporal patterns × outcome indicators
        if 'communication_intensity' in df.columns:
            intensity = pd.to_numeric(df['communication_intensity'], errors='coerce').fillna(0)

            # Burst communication patterns (high intensity over short periods)
            features['burst_communication_pattern'] = (intensity > 1.0).astype(int)

            if 'max_gap_days' in df.columns:
                max_gap = pd.to_numeric(df['max_gap_days'], errors='coerce').fillna(0)
                # Irregular communication (high intensity but large gaps)
                features['irregular_communication'] = (
                        (intensity > 0.5) & (max_gap > 14)
                ).astype(int)

        return features

    def _create_advanced_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create advanced composite and interaction features"""

        features = pd.DataFrame(index=df.index)

        # Get existing advanced features
        if all(col in df.columns for col in ['policy_tenure_days', 'age_at_claim']):
            features['early_claim_risk'] = self._calculate_early_claim_risk(df)

        if 'total_communications' in df.columns and 'communication_span_days' in df.columns:
            comm_total = pd.to_numeric(df['total_communications'], errors='coerce').fillna(1)
            span_days = pd.to_numeric(df['communication_span_days'], errors='coerce').fillna(1)
            span_days_safe = span_days.clip(lower=0).fillna(0)
            features['communication_complexity'] = (comm_total * np.log1p(span_days_safe)) / 10

        if 'annual_premium' in df.columns and 'age_at_claim' in df.columns:
            premium = pd.to_numeric(df['annual_premium'], errors='coerce').fillna(0)
            age = pd.to_numeric(df['age_at_claim'], errors='coerce').fillna(40)
            features['premium_age_interaction'] = (premium / 1000) / (age / 40)

        # NEW: Add interaction features
        interaction_features = self._create_interaction_features(df)
        features = pd.concat([features, interaction_features], axis=1)

        # NEW: Risk composite scores
        features = self._create_risk_composites(df, features)

        return features

    def _create_risk_composites(self, df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
        """Create composite risk scores from multiple indicators"""

        # Fraud risk composite
        fraud_indicators = []

        if 'early_immediate_claim' in features.columns:
            fraud_indicators.append(features['early_immediate_claim'])

        if 'high_value_low_communication' in features.columns:
            fraud_indicators.append(features['high_value_low_communication'])

        if 'young_high_communication' in features.columns:
            fraud_indicators.append(features['young_high_communication'])

        if fraud_indicators:
            features['composite_fraud_risk'] = pd.concat(fraud_indicators, axis=1).sum(axis=1)
        else:
            features['composite_fraud_risk'] = 0

        # Complexity risk composite
        complexity_indicators = []

        if 'stakeholder_diversity' in df.columns:
            diversity = pd.to_numeric(df['stakeholder_diversity'], errors='coerce').fillna(0)
            complexity_indicators.append(diversity / 3)  # Normalize

        if 'communication_complexity' in features.columns:
            complexity_indicators.append(features['communication_complexity'] / 5)  # Normalize

        if 'max_urgency_score' in df.columns:
            urgency = pd.to_numeric(df['max_urgency_score'], errors='coerce').fillna(0)
            complexity_indicators.append(urgency / 5)  # Normalize

        if complexity_indicators:
            features['composite_complexity_risk'] = pd.concat(complexity_indicators, axis=1).mean(axis=1)
        else:
            features['composite_complexity_risk'] = 0

        # Positive outcome likelihood composite
        positive_indicators = []

        if 'collaborative_high_quality' in features.columns:
            positive_indicators.append(features['collaborative_high_quality'])

        if 'medical_content_ratio' in df.columns:
            medical_ratio = pd.to_numeric(df['medical_content_ratio'], errors='coerce').fillna(0)
            positive_indicators.append((medical_ratio > 0.5).astype(int))

        if 'avg_information_completeness' in df.columns:
            completeness = pd.to_numeric(df['avg_information_completeness'], errors='coerce').fillna(0)
            positive_indicators.append((completeness > 5).astype(int))

        if positive_indicators:
            features['composite_positive_likelihood'] = pd.concat(positive_indicators, axis=1).mean(axis=1)
        else:
            features['composite_positive_likelihood'] = 0.5

        return features

    def _calculate_early_claim_risk(self, df: pd.DataFrame) -> pd.Series:
        """Calculate composite early claim risk score"""
        risk_score = pd.Series(0.0, index=df.index)

        # Short policy tenure risk
        if 'policy_tenure_days' in df.columns:
            tenure = pd.to_numeric(df['policy_tenure_days'], errors='coerce').fillna(365)
            tenure_risk = np.maximum(0, (365 - tenure.clip(0, 365)) / 365)
            risk_score += tenure_risk * 0.4

        # Young claimant risk
        if 'age_at_claim' in df.columns:
            age = pd.to_numeric(df['age_at_claim'], errors='coerce').fillna(40)
            age_risk = np.maximum(0, (35 - age) / 35)
            risk_score += age_risk * 0.3

        # Immediate reporting risk
        if 'days_to_report' in df.columns:
            report_days = pd.to_numeric(df['days_to_report'], errors='coerce').fillna(7)
            reporting_risk = np.exp(-report_days / 5)
            risk_score += reporting_risk * 0.3

        return risk_score.clip(0, 1)
