# claim_prediction/features/enhanced_text_processor.py
import logging
import re
from typing import Dict, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class EnhancedClaimTextProcessor:
    """Enhanced claim text processor that creates communication features"""

    def __init__(self):
        self.medical_keywords = [
            'diagnosis', 'treatment', 'doctor', 'medical', 'injury', 'condition',
            'unable to work', 'return to work', 'specialist', 'hospital',
            'approved', 'denied', 'paid', 'benefit', 'claim', 'surgery',
            'medication', 'therapy', 'rehabilitation', 'assessment'
        ]

    def process_claim_notes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process claim notes with enhanced temporal analysis - COMPLETE IMPLEMENTATION"""

        if 'claimnumber' not in df.columns:
            raise ValueError("DataFrame must contain 'claimnumber' column")

        if 'notetext' not in df.columns:
            logger.warning("No 'notetext' column found")
            return pd.DataFrame()

        logger.info(f"Processing {len(df)} note records for {df['claimnumber'].nunique()} unique claims")

        enhanced_claims = []

        for claim_id, claim_group in df.groupby('claimnumber'):
            try:
                # Sort by date if available
                if 'updateddate' in claim_group.columns:
                    claim_group = claim_group.sort_values('updateddate')

                # Clean the text data
                claim_group_clean = claim_group.copy()
                claim_group_clean['notetext_clean'] = claim_group_clean['notetext'].apply(self.clean_note_text)

                # Create basic claim features
                claim_features = {'claimnumber': claim_id}

                # TEXT AGGREGATION - Create multiple text strategies
                claim_features.update(self._create_text_aggregations(claim_group_clean))

                # COMMUNICATION PATTERNS - Add the missing features
                claim_features.update(self._calculate_communication_patterns(claim_group_clean))

                # TEMPORAL FEATURES - Add timing analysis
                claim_features.update(self._calculate_temporal_features(claim_group_clean))

                # CONTENT ANALYSIS - Add text quality metrics
                claim_features.update(self._calculate_content_metrics(claim_group_clean))

                # Copy over other columns from the first record
                for col in claim_group.columns:
                    if col not in ['notetext', 'notetext_clean'] and col not in claim_features:
                        claim_features[col] = claim_group[col].iloc[0]

                enhanced_claims.append(claim_features)

            except Exception as e:
                logger.warning(f"Failed to process claim {claim_id}: {e}")
                continue

        if not enhanced_claims:
            logger.error("No claims processed successfully")
            return pd.DataFrame()

        result_df = pd.DataFrame(enhanced_claims)

        # Validate expected features were created
        expected_features = [
            'communication_span_days', 'avg_days_between_comms', 'total_communications',
            'notetext_clean', 'notetext_recent', 'notetext_initial'
        ]

        missing_features = [f for f in expected_features if f not in result_df.columns]
        if missing_features:
            logger.warning(f"Missing expected features: {missing_features}")
            # Add defaults
            for feature in missing_features:
                if 'days' in feature or 'communications' in feature:
                    result_df[feature] = 0
                else:
                    result_df[feature] = ''

        logger.info(f"Enhanced processing complete: {len(result_df)} claims with {len(result_df.columns)} features")
        return result_df

    def clean_note_text(self, text: str) -> str:
        """Clean and standardize note text"""

        if pd.isna(text) or not isinstance(text, str):
            return ""

        # Basic cleaning
        text = text.strip()

        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)

        # Remove common system artifacts
        text = re.sub(r'\[.*?\]', '', text)  # Remove bracketed content
        text = re.sub(r'_{3,}', '', text)  # Remove long underscores
        text = re.sub(r'-{3,}', '', text)  # Remove long dashes

        # Standardize line breaks
        text = text.replace('\r\n', ' ').replace('\n', ' ').replace('\r', ' ')

        # Remove excessive punctuation
        text = re.sub(r'[.]{3,}', '...', text)
        text = re.sub(r'[!]{2,}', '!', text)
        text = re.sub(r'[?]{2,}', '?', text)

        return text.strip()

    def _create_text_aggregations(self, claim_group: pd.DataFrame) -> Dict[str, str]:
        """Create different text aggregation strategies"""

        text_aggs = {}

        # Get clean text records
        clean_texts = claim_group['notetext_clean'].fillna('').astype(str)
        clean_texts = clean_texts[clean_texts.str.len() > 0]  # Remove empty

        if len(clean_texts) == 0:
            return {
                'notetext_clean': '',
                'notetext_recent': '',
                'notetext_initial': '',
                'notetext_longest': ''
            }

        # Strategy 1: All text combined
        text_aggs['notetext_clean'] = ' [COMM_BREAK] '.join(clean_texts.tolist())

        # Strategy 2: Most recent text
        text_aggs['notetext_recent'] = clean_texts.iloc[-1] if len(clean_texts) > 0 else ''

        # Strategy 3: Initial text
        text_aggs['notetext_initial'] = clean_texts.iloc[0] if len(clean_texts) > 0 else ''

        # Strategy 4: Longest text
        if len(clean_texts) > 0:
            longest_idx = clean_texts.str.len().idxmax()
            text_aggs['notetext_longest'] = clean_texts.loc[longest_idx]
        else:
            text_aggs['notetext_longest'] = ''

        return text_aggs

    def _calculate_communication_patterns(self, claim_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate communication patterns and timing - FIXED VERSION"""

        patterns = {
            'total_communications': len(claim_df),
            'communication_span_days': 0,
            'avg_days_between_comms': 0.0,
            'max_gap_days': 0,
            'communication_intensity': 0.0,
            'status_changes': 0,
            'urgency_flags_count': 0
        }

        try:
            # Calculate communication span
            if 'updateddate' in claim_df.columns and len(claim_df) > 1:
                dates = pd.to_datetime(claim_df['updateddate'], dayfirst=True, errors='coerce')
                valid_dates = dates.dropna().sort_values()

                if len(valid_dates) > 1:
                    span = (valid_dates.max() - valid_dates.min()).days
                    patterns['communication_span_days'] = max(0, span)

                    # Average days between communications
                    date_diffs = valid_dates.diff().dt.days.dropna()
                    if len(date_diffs) > 0:
                        patterns['avg_days_between_comms'] = float(date_diffs.mean())
                        patterns['max_gap_days'] = float(date_diffs.max())

            # Communication intensity (communications per day)
            if patterns['communication_span_days'] > 0:
                patterns['communication_intensity'] = float(
                    patterns['total_communications'] / patterns['communication_span_days'])

            # Status changes
            if 'claimstatus' in claim_df.columns:
                unique_statuses = claim_df['claimstatus'].nunique()
                patterns['status_changes'] = max(0, unique_statuses - 1)

            # Urgency flags
            urgency_columns = ['UrgentFinancialNeedFlag']
            for col in urgency_columns:
                if col in claim_df.columns:
                    urgency_count = claim_df[col].astype(str).str.upper().isin(['Y', 'YES', '1', 'TRUE']).sum()
                    patterns['urgency_flags_count'] += int(urgency_count)

            # Ensure all values are serializable
            for key, value in patterns.items():
                if pd.isna(value):
                    patterns[key] = 0
                elif isinstance(value, (np.integer, np.floating)):
                    patterns[key] = float(value) if not np.isnan(value) else 0.0

        except Exception as e:
            logger.warning(f"Communication pattern calculation failed: {e}")
            # Return safe defaults
            patterns = {
                'total_communications': len(claim_df),
                'communication_span_days': 0,
                'avg_days_between_comms': 0.0,
                'max_gap_days': 0,
                'communication_intensity': 0.0,
                'status_changes': 0,
                'urgency_flags_count': 0
            }

        return patterns

    def _calculate_temporal_features(self, claim_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate temporal features"""

        temporal = {}

        try:
            # Time to first communication
            if 'ClaimCreatedDate' in claim_df.columns and 'updateddate' in claim_df.columns:
                claim_created = pd.to_datetime(claim_df['ClaimCreatedDate'], dayfirst=True, errors='coerce')
                first_update = pd.to_datetime(claim_df['updateddate'], dayfirst=True, errors='coerce')

                if claim_created.notna().any() and first_update.notna().any():
                    first_created = claim_created.dropna().iloc[0]
                    first_updated = first_update.dropna().iloc[0]

                    days_diff = (first_updated - first_created).days
                    temporal['time_to_first_communication'] = max(0, days_diff)
                else:
                    temporal['time_to_first_communication'] = 0
            else:
                temporal['time_to_first_communication'] = 0

        except Exception as e:
            logger.debug(f"Temporal feature calculation failed: {e}")
            temporal['time_to_first_communication'] = 0

        return temporal

    def _calculate_content_metrics(self, claim_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate content quality metrics"""

        metrics = {}

        try:
            # Text length statistics
            if 'notetext_clean' in claim_df.columns:
                text_lengths = claim_df['notetext_clean'].astype(str).str.len()
                metrics['avg_communication_length'] = float(text_lengths.mean())
                metrics['max_communication_length'] = float(text_lengths.max())
                metrics['min_communication_length'] = float(text_lengths.min())
            else:
                metrics['avg_communication_length'] = 0.0
                metrics['max_communication_length'] = 0.0
                metrics['min_communication_length'] = 0.0

            # Information completeness (basic heuristic)
            if 'notetext' in claim_df.columns:
                non_empty_texts = claim_df['notetext'].astype(str).str.len() > 10
                metrics['information_completeness'] = float(non_empty_texts.mean())
            else:
                metrics['information_completeness'] = 0.0

            # Medical content density
            if 'notetext_clean' in claim_df.columns:
                medical_mentions = 0
                total_words = 0

                for text in claim_df['notetext_clean'].fillna(''):
                    text_lower = str(text).lower()
                    words = len(text_lower.split())
                    medical_count = sum(1 for keyword in self.medical_keywords if keyword in text_lower)

                    medical_mentions += medical_count
                    total_words += words

                metrics['medical_content_density'] = float(
                    medical_mentions / max(1, total_words / 100))  # Per 100 words
            else:
                metrics['medical_content_density'] = 0.0

        except Exception as e:
            logger.debug(f"Content metrics calculation failed: {e}")
            metrics = {
                'avg_communication_length': 0.0,
                'max_communication_length': 0.0,
                'min_communication_length': 0.0,
                'information_completeness': 0.0,
                'medical_content_density': 0.0
            }

        return metrics

    def is_useful_text(self, text: str) -> bool:
        """Identify useful vs non-useful note content"""
        if pd.isna(text) or str(text).strip() == '':
            return False

        text_str = str(text).strip()

        # Non-useful patterns
        non_useful_patterns = [
            r'^\s*CoverageType\s*IncomeProtection.*ExcludedCoverages.*IncludedCoverages',
            r'^\s*$',  # Empty or whitespace only
            r'^[\s\.\-]*$',  # Only dots, dashes, spaces
            r'^\s*CreateNotes\s*Referral Notes on Creation',  # Administrative notes
        ]

        # Check for non-useful patterns
        for pattern in non_useful_patterns:
            if re.match(pattern, text_str, re.IGNORECASE | re.DOTALL):
                return False

        # Must have minimum meaningful content
        meaningful_words = re.findall(r'\b[A-Za-z]{3,}\b', text_str)
        return len(meaningful_words) >= 5  # At least 5 meaningful words
