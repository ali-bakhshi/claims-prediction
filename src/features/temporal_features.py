import logging
from datetime import datetime
from typing import Dict, List

import numpy as np
import pandas as pd

from .base import BaseFeatureExtractor

logger = logging.getLogger(__name__)

# Australian holiday periods (approximate)
AUSTRALIAN_HOLIDAY_PERIODS = [
    ('christmas', [12, 1]),
    ('easter', [3, 4]),  # Variable, but typically March-April
    ('winter_school', [7]),
    ('spring_school', [10])
]


class TemporalFeatureExtractor(BaseFeatureExtractor):
    """Extract temporal features from date columns with robust error handling"""

    def __init__(self, config):
        super().__init__(config)
        self.fitted_feature_names = []

    def fit(self, df: pd.DataFrame) -> 'TemporalFeatureExtractor':
        """Fixed fit method with proper feature name tracking"""

        if df.empty:
            raise ValueError("Cannot fit temporal extractor on empty DataFrame")

        logger.info("Fitting temporal feature extractor...")

        # CRITICAL FIX: Create sample features to establish feature names
        sample_features = self._extract_features_safe(df.head(min(100, len(df))))

        # Store the actual feature names that will be generated
        self.fitted_feature_names = list(sample_features.columns) if not sample_features.empty else []

        # IMPORTANT: Also set the feature_names attribute for consistency
        self.feature_names = self.fitted_feature_names.copy()

        self.is_fitted = True

        # Store date validation statistics
        self.date_validation_stats = {}
        date_columns = ['ClaimEventDate', 'policystartdate', 'ClaimCreatedDate', 'updateddate', 'insuredbirthdate']

        for col in date_columns:
            if col in df.columns:
                valid_dates = pd.to_datetime(df[col], dayfirst=True, errors='coerce').notna().sum()
                total_rows = len(df)
                self.date_validation_stats[col] = {
                    'valid_ratio': valid_dates / total_rows if total_rows > 0 else 0,
                    'total_rows': total_rows
                }

        logger.info(f"Temporal extractor fitted: {len(self.fitted_feature_names)} features")

        # FIXED: Log the actual feature names being returned
        if self.fitted_feature_names:
            logger.info(f"Temporal features: {self.fitted_feature_names[:10]}...")  # Show first 10
        else:
            logger.warning("No temporal features generated during fit")

        return self

    def get_feature_names(self) -> List[str]:
        """Fixed get_feature_names method"""
        if not self.is_fitted:
            logger.warning("Temporal extractor not fitted, returning empty feature list")
            return []

        return self.fitted_feature_names.copy() if hasattr(self, 'fitted_feature_names') else []

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract temporal features with consistent output structure"""

        if not self.is_fitted:
            raise ValueError("Temporal feature extractor must be fitted first")

        if df.empty:
            logger.warning("Temporal extractor received empty DataFrame")
            return pd.DataFrame(
                0.0,
                index=df.index if hasattr(df, 'index') else [],
                columns=self.fitted_feature_names
            )

        try:
            features_df = self._extract_features_safe(df)

            # Ensure exact match with fitted feature names
            final_features = pd.DataFrame(
                0.0,
                index=df.index,
                columns=self.fitted_feature_names
            )

            # Copy matching features
            for col in self.fitted_feature_names:
                if col in features_df.columns:
                    final_features[col] = features_df[col].fillna(-1)

            if final_features.empty or len(final_features.columns) == 0:
                logger.warning("No temporal features could be extracted")
                return pd.DataFrame(
                    0.0,
                    index=df.index,
                    columns=self.fitted_feature_names if self.fitted_feature_names else ['temporal_dummy']
                )

            logger.info(f"Extracted {len(final_features.columns)} temporal features")
            return final_features

        except Exception as e:
            logger.error(f"Temporal feature extraction failed: {e}")
            # Return consistent structure even on failure
            return pd.DataFrame(
                0.0,
                index=df.index,
                columns=self.fitted_feature_names if self.fitted_feature_names else ['temporal_dummy']
            )

    def _parse_australian_dates(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """Parse dates with Australian format preference and validation"""

        date_columns = {
            'ClaimEventDate': 'claim_event',
            'policystartdate': 'policy_start',
            'ClaimCreatedDate': 'claim_created',
            'updateddate': 'last_updated',
            'insuredbirthdate': 'birth'  # Add birth date
        }

        parsed_dates = {}
        current_year = datetime.now().year

        for col, key in date_columns.items():
            if col in df.columns:
                try:
                    # Try Australian format first (d/m/yyyy), then ISO format
                    date_series = pd.to_datetime(df[col], dayfirst=True, errors='coerce')

                    # Validate reasonable date ranges
                    min_reasonable = pd.Timestamp('1900-01-01')
                    max_reasonable = pd.Timestamp.now() + pd.Timedelta(days=365)

                    # Filter unreasonable dates
                    date_series = date_series.where(
                        (date_series >= min_reasonable) & (date_series <= max_reasonable)
                    )

                    parsed_dates[key] = date_series

                    valid_count = date_series.notna().sum()
                    total_count = len(date_series)
                    logger.debug(f"Parsed {col}: {valid_count}/{total_count} valid dates")

                except Exception as e:
                    logger.warning(f"Failed to parse {col}: {e}")
                    parsed_dates[key] = pd.Series([pd.NaT] * len(df), index=df.index)

        return parsed_dates

    def _create_comprehensive_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create comprehensive temporal features avoiding redundancy"""
        features = pd.DataFrame(index=df.index)

        # Parse all dates once
        dates = self._parse_australian_dates(df)

        # === CLAIM EVENT DATE FEATURES ===
        if 'claim_event' in dates:
            claim_date = dates['claim_event']

            # Basic temporal components (consolidated)
            features['claim_year'] = claim_date.dt.year.fillna(datetime.now().year)
            features['claim_month'] = claim_date.dt.month.fillna(6)  # Mid-year default
            features['claim_day_of_year'] = claim_date.dt.dayofyear.fillna(180)
            features['claim_weekday'] = claim_date.dt.dayofweek.fillna(2)  # Wednesday default

            # Australian Financial Year (July-June)
            claim_month = claim_date.dt.month.fillna(6)
            claim_year = claim_date.dt.year.fillna(datetime.now().year)
            financial_year = np.where(claim_month >= 7, claim_year + 1, claim_year)
            features['financial_year'] = financial_year

            # Financial year quarters (different from calendar quarters)
            fy_quarter = np.where(claim_month.isin([7, 8, 9]), 1,
                                  np.where(claim_month.isin([10, 11, 12]), 2,
                                           np.where(claim_month.isin([1, 2, 3]), 3, 4)))
            features['fy_quarter'] = fy_quarter

            # Key Australian periods (orthogonal features)
            features['end_of_financial_year'] = claim_month.isin([5, 6]).astype(int)
            features['new_financial_year'] = claim_month.isin([7, 8]).astype(int)
            features['holiday_season'] = claim_month.isin([12, 1]).astype(int)
            features['weekend_claim'] = (claim_date.dt.dayofweek >= 5).astype(int).fillna(0)

            # School term periods (affects family claims)
            features['school_holidays'] = claim_month.isin([1, 4, 7, 10]).astype(int)

        # === AGE CALCULATION ===
        if 'birth' in dates and 'claim_event' in dates:
            age_at_claim = ((dates['claim_event'] - dates['birth']).dt.days / 365.25).fillna(40)
            features['age_at_claim'] = age_at_claim.clip(lower=18, upper=100)  # Reasonable bounds

            # Age-based risk categories (Australian insurance standards)
            features['age_young_adult'] = ((age_at_claim >= 18) & (age_at_claim < 30)).astype(int)
            features['age_prime_working'] = ((age_at_claim >= 30) & (age_at_claim < 50)).astype(int)
            features['age_pre_retirement'] = ((age_at_claim >= 50) & (age_at_claim < 65)).astype(int)
            features['age_retirement'] = (age_at_claim >= 65).astype(int)

        # === POLICY TENURE (NO LEAKAGE) ===
        if 'policy_start' in dates and 'claim_event' in dates:
            policy_tenure = (dates['claim_event'] - dates['policy_start']).dt.days.fillna(365)
            policy_tenure_safe = policy_tenure.clip(lower=0, upper=36500)  # Max 100 years
            features['policy_tenure_days'] = policy_tenure_safe
            features['policy_tenure_years'] = (policy_tenure_safe / 365.25).round(2)

            # Australian insurance risk periods
            features['policy_cooling_off'] = (policy_tenure_safe <= 14).astype(int)  # 14-day cooling off
            features['policy_first_month'] = (policy_tenure_safe <= 30).astype(int)
            features['policy_first_year'] = (policy_tenure_safe <= 365).astype(int)
            features['policy_established'] = (policy_tenure_safe > 1095).astype(int)  # 3+ years

            # Anniversary proximity (higher risk period)
            days_since_anniversary = policy_tenure_safe % 365
            features['near_anniversary'] = (
                    (days_since_anniversary <= 30) | (days_since_anniversary >= 335)
            ).astype(int)

        # === REPORTING PATTERNS ===
        if 'claim_created' in dates and 'claim_event' in dates:
            days_to_report = (dates['claim_created'] - dates['claim_event']).dt.days
            days_to_report_safe = days_to_report.fillna(7).clip(lower=0, upper=365)  # Max 1 year
            features['days_to_report'] = days_to_report_safe

            # Reporting urgency patterns
            features['same_day_reporting'] = (days_to_report_safe == 0).astype(int)
            features['immediate_reporting'] = (days_to_report_safe <= 2).astype(int)
            features['delayed_reporting'] = (days_to_report_safe > 30).astype(int)
            features['very_delayed_reporting'] = (days_to_report_safe > 90).astype(int)

        # === PROCESSING DURATION ===
        if 'last_updated' in dates and 'claim_created' in dates:
            processing_days = (dates['last_updated'] - dates['claim_created']).dt.days
            processing_days_safe = processing_days.fillna(30).clip(lower=0, upper=1095)  # Max 3 years
            features['processing_duration'] = processing_days_safe

            # Processing speed categories
            features['fast_processing'] = (processing_days_safe <= 14).astype(int)
            features['standard_processing'] = ((processing_days_safe > 14) & (processing_days_safe <= 60)).astype(int)
            features['slow_processing'] = (processing_days_safe > 90).astype(int)

        # === CYCLICAL TIME FEATURES (for ML algorithms) ===
        if 'claim_event' in dates:
            # Convert temporal features to cyclical representations
            claim_day_of_year = features['claim_day_of_year']
            features['day_of_year_sin'] = np.sin(2 * np.pi * claim_day_of_year / 365)
            features['day_of_year_cos'] = np.cos(2 * np.pi * claim_day_of_year / 365)

            claim_weekday = features['claim_weekday']
            features['weekday_sin'] = np.sin(2 * np.pi * claim_weekday / 7)
            features['weekday_cos'] = np.cos(2 * np.pi * claim_weekday / 7)

        return features

    def _extract_features_safe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Main extraction method with improved error handling"""

        if df.empty:
            logger.warning("Empty DataFrame provided to temporal feature extraction")
            return pd.DataFrame(index=df.index if hasattr(df, 'index') else [])

        try:
            # Pre-allocate features dictionary for efficiency
            all_features = {}

            # Extract comprehensive features
            temporal_features = self._create_comprehensive_temporal_features(df)
            all_features.update(temporal_features.to_dict('series'))

            # Convert to DataFrame in one operation
            features_df = pd.DataFrame(all_features, index=df.index)

            # Final validation and cleanup
            features_df = features_df.select_dtypes(include=[np.number])  # Only numeric features
            features_df = features_df.fillna(-1)  # Consistent missing value indicator

            # Remove any duplicate columns
            features_df = features_df.loc[:, ~features_df.columns.duplicated()]

            logger.info(f"Successfully extracted {len(features_df.columns)} temporal features")

            return features_df

        except Exception as e:
            logger.error(f"Critical error in temporal feature extraction: {e}")
            # Return minimal safe features
            emergency_features = pd.DataFrame({
                'temporal_available': [1] * len(df),
                'extraction_failed': [1] * len(df)
            }, index=df.index)

            return emergency_features
