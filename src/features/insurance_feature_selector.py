# src/features/insurance_feature_selector.py
import logging

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold

logger = logging.getLogger(__name__)


class InsuranceFeatureSelector:
    """
    Two-stage feature selection specifically for insurance claims text features
    Stage 1: Domain-driven selection (keep known important patterns)
    Stage 2: Statistical selection (pick best from remaining)
    """

    def __init__(self, target_features=150):
        self.target_features = target_features
        self.selected_features = []
        self.feature_importance_scores = {}

        # Define insurance-specific feature priorities
        self.domain_priorities = {
            'critical': [  # Always keep these if they exist
                'work_inability_score', 'work_capacity_composite', 'evidence_quality_ratio',
                'outcome_signal_strength', 'medical_complexity_score', 'entity_total_entities',
                'work_incapacity_score', 'claim_outcome_signal', 'risk_assessment_score'
            ],
            'important_patterns': [  # Keep best from these patterns
                'work_', 'evidence_', 'medical_', 'entity_', 'outcome_', 'quality_',
                'semantic_coherence', 'positive_exemplar_similarity', 'negative_exemplar_similarity',
                'healthcare_', 'has_medical_', 'has_work_', 'has_evidence_', 'has_outcome_'
            ],
            'limits': {
                'tfidf': 40,  # Maximum TF-IDF features
                'topic': 5,  # Maximum topic features
                'semantic_dim': 8,  # Maximum semantic dimension features
                'domain_pattern': 25,  # Maximum per pattern type
                'count': 15  # Maximum count features
            }
        }

    def fit_select(self, X, y, feature_names):
        """Main feature selection method with robust error handling"""
        logger.info(f"Starting targeted feature selection on {len(feature_names)} features...")
        logger.info(f"Target: {self.target_features} features")

        # Convert to DataFrame if needed
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=feature_names)

        # CRITICAL: Ensure feature_names matches X.columns exactly
        actual_columns = list(X.columns)
        if set(feature_names) != set(actual_columns):
            logger.warning("Feature names mismatch detected:")
            logger.warning(f"Expected features: {len(feature_names)}")
            logger.warning(f"Actual columns: {len(actual_columns)}")

            missing_in_data = set(feature_names) - set(actual_columns)
            missing_in_names = set(actual_columns) - set(feature_names)

            if missing_in_data:
                logger.warning(f"Features in names but not in data: {list(missing_in_data)[:10]}")
            if missing_in_names:
                logger.warning(f"Features in data but not in names: {list(missing_in_names)[:10]}")

            # Use actual columns as the authoritative source
            feature_names = actual_columns
            logger.info(f"Updated feature names to match data: {len(feature_names)} features")

        # Clean the data
        X = self._clean_features(X)

        # Proceed with selection using the corrected feature names
        try:
            # Stage 1: Domain-driven selection
            stage1_features = self._stage1_domain_selection(X, feature_names)
            logger.info(f"Stage 1 (domain-driven): {len(stage1_features)} features")

            # Stage 2: Statistical selection if we need more features
            remaining_budget = self.target_features - len(stage1_features)
            stage2_features = []

            if remaining_budget > 0:
                stage2_features = self._stage2_statistical_selection(
                    X, y, feature_names, stage1_features, remaining_budget
                )
                logger.info(f"Stage 2 (statistical): {len(stage2_features)} features")
            elif remaining_budget < 0:
                logger.warning(
                    f"Domain selection produced {len(stage1_features)} features, trimming to {self.target_features}")
                stage1_features = self._trim_domain_features(X, y, stage1_features)

            # Combine and finalize
            self.selected_features = stage1_features + stage2_features

            # Calculate importance scores
            if self.selected_features:
                self._calculate_importance_scores(X[self.selected_features], y)

            # Log final summary
            self._log_selection_summary()

            return self.selected_features

        except Exception as e:
            logger.error(f"Feature selection failed: {e}")
            # Return a reasonable subset of features as fallback
            fallback_features = feature_names[:min(self.target_features, len(feature_names))]
            logger.warning(f"Using fallback selection: first {len(fallback_features)} features")
            self.selected_features = fallback_features
            return fallback_features

    def _clean_features(self, X):
        """Clean feature matrix"""
        # Fill NaN values
        X = X.fillna(0)

        # Replace infinite values
        X = X.replace([np.inf, -np.inf], 0)

        return X

    def _stage1_domain_selection(self, X, feature_names):
        """Stage 1: Domain knowledge-based selection"""
        selected = []

        # 1. Critical features (always include if they exist and have variance)
        for critical_feature in self.domain_priorities['critical']:
            if critical_feature in feature_names:
                if X[critical_feature].var() > 1e-8:
                    selected.append(critical_feature)
                    logger.debug(f"Critical: {critical_feature}")

        # 2. Pattern-based selection
        for pattern in self.domain_priorities['important_patterns']:
            pattern_features = [f for f in feature_names
                                if pattern in f and f not in selected]

            if pattern_features:
                # Select best from this pattern by variance
                pattern_scores = [(f, X[f].var()) for f in pattern_features
                                  if X[f].var() > 1e-8]

                if pattern_scores:
                    pattern_scores.sort(key=lambda x: x[1], reverse=True)

                    # Take top features from this pattern
                    limit = self.domain_priorities['limits'].get('domain_pattern', 5)
                    pattern_selected = [f[0] for f in pattern_scores[:limit]]
                    selected.extend(pattern_selected)

                    if pattern_selected:
                        logger.debug(f"Pattern '{pattern}': {len(pattern_selected)} features")

        # 3. TF-IDF features (select highest variance ones)
        tfidf_features = [f for f in feature_names
                          if f.startswith('tfidf_') and f not in selected]

        if tfidf_features:
            tfidf_scores = [(f, X[f].var()) for f in tfidf_features]
            tfidf_scores.sort(key=lambda x: x[1], reverse=True)

            tfidf_selected = [f[0] for f in tfidf_scores[:self.domain_priorities['limits']['tfidf']]]
            selected.extend(tfidf_selected)
            logger.debug(f"TF-IDF: {len(tfidf_selected)} features")

        # 4. Topic features
        topic_features = [f for f in feature_names
                          if f.startswith('topic_') and f not in selected]

        if topic_features:
            topic_scores = [(f, X[f].var()) for f in topic_features]
            topic_scores.sort(key=lambda x: x[1], reverse=True)

            topic_selected = [f[0] for f in topic_scores[:self.domain_priorities['limits']['topic']]]
            selected.extend(topic_selected)
            logger.debug(f"Topics: {len(topic_selected)} features")

        # 5. Semantic dimension features
        semantic_features = [f for f in feature_names
                             if f.startswith('semantic_dim_') and f not in selected]

        if semantic_features:
            semantic_scores = [(f, X[f].var()) for f in semantic_features]
            semantic_scores.sort(key=lambda x: x[1], reverse=True)

            semantic_selected = [f[0] for f in semantic_scores[:self.domain_priorities['limits']['semantic_dim']]]
            selected.extend(semantic_selected)
            logger.debug(f"Semantic dims: {len(semantic_selected)} features")

        # 6. Count features
        count_features = [f for f in feature_names
                          if f.startswith('count_') and f not in selected]

        if count_features:
            count_scores = [(f, X[f].var()) for f in count_features]
            count_scores.sort(key=lambda x: x[1], reverse=True)

            count_selected = [f[0] for f in count_scores[:self.domain_priorities['limits']['count']]]
            selected.extend(count_selected)
            logger.debug(f"Count: {len(count_selected)} features")

        return selected

    def _stage2_statistical_selection(self, X, y, feature_names, already_selected, budget):
        """Stage 2: Statistical selection from remaining features"""

        remaining_features = [f for f in feature_names if f not in already_selected]

        if not remaining_features or budget <= 0:
            return []

        try:
            # Variance threshold
            X_remaining = X[remaining_features]

            # Remove zero/near-zero variance
            variance_threshold = VarianceThreshold(threshold=1e-8)
            X_var_filtered = variance_threshold.fit_transform(X_remaining)

            if X_var_filtered.shape[1] == 0:
                logger.warning("No features passed variance threshold")
                return []

            var_mask = variance_threshold.get_support()
            var_features = [remaining_features[i] for i, keep in enumerate(var_mask) if keep]

            # Statistical selection
            k = min(budget, len(var_features))

            if len(np.unique(y)) < 2:
                logger.warning("Target has <2 unique values, using variance selection")
                # Fallback to variance-based selection
                var_scores = [(f, X[f].var()) for f in var_features]
                var_scores.sort(key=lambda x: x[1], reverse=True)
                return [f[0] for f in var_scores[:k]]

            # Use SelectKBest with f_classif
            selector = SelectKBest(f_classif, k=k)
            X_selected = selector.fit_transform(X[var_features], y)

            selected_mask = selector.get_support()
            statistical_selected = [var_features[i] for i, keep in enumerate(selected_mask) if keep]

            return statistical_selected

        except Exception as e:
            logger.warning(f"Statistical selection failed: {e}")
            # Fallback: highest variance features
            remaining_scores = [(f, X[f].var()) for f in remaining_features]
            remaining_scores.sort(key=lambda x: x[1], reverse=True)
            return [f[0] for f in remaining_scores[:budget]]

    def _trim_domain_features(self, X, y, domain_features):
        """Trim domain features if we selected too many"""

        if len(domain_features) <= self.target_features:
            return domain_features

        try:
            # Use statistical scoring to trim
            from sklearn.feature_selection import f_classif

            if len(np.unique(y)) >= 2:
                scores, _ = f_classif(X[domain_features], y)
                feature_scores = list(zip(domain_features, scores))
                feature_scores.sort(key=lambda x: x[1], reverse=True)

                trimmed = [f[0] for f in feature_scores[:self.target_features]]
                logger.info(f"Trimmed domain features from {len(domain_features)} to {len(trimmed)}")
                return trimmed
            else:
                # Fallback to variance
                variances = [(f, X[f].var()) for f in domain_features]
                variances.sort(key=lambda x: x[1], reverse=True)
                return [f[0] for f in variances[:self.target_features]]

        except Exception as e:
            logger.warning(f"Feature trimming failed: {e}, using first {self.target_features}")
            return domain_features[:self.target_features]

    def _calculate_importance_scores(self, X_selected, y):
        """Calculate importance scores for selected features"""
        try:
            from sklearn.feature_selection import mutual_info_classif

            # Mutual information scores
            mi_scores = mutual_info_classif(X_selected, y, random_state=42)

            for i, feature in enumerate(X_selected.columns):
                self.feature_importance_scores[feature] = {
                    'mutual_info': mi_scores[i] if i < len(mi_scores) else 0,
                    'variance': X_selected[feature].var(),
                    'mean': X_selected[feature].mean(),
                    'std': X_selected[feature].std()
                }

        except Exception as e:
            logger.warning(f"Importance calculation failed: {e}")
            # Basic importance based on variance
            for feature in X_selected.columns:
                self.feature_importance_scores[feature] = {
                    'mutual_info': 0,
                    'variance': X_selected[feature].var(),
                    'mean': X_selected[feature].mean(),
                    'std': X_selected[feature].std()
                }

    def _log_selection_summary(self):
        """Log detailed selection summary"""

        # Count by type
        type_counts = {
            'critical_domain': 0,
            'work_capacity': 0,
            'evidence': 0,
            'medical': 0,
            'outcome': 0,
            'tfidf': 0,
            'topic': 0,
            'semantic': 0,
            'quality': 0,
            'other': 0
        }

        for feature in self.selected_features:
            if feature in self.domain_priorities['critical']:
                type_counts['critical_domain'] += 1
            elif 'work_' in feature:
                type_counts['work_capacity'] += 1
            elif 'evidence_' in feature:
                type_counts['evidence'] += 1
            elif 'medical_' in feature:
                type_counts['medical'] += 1
            elif 'outcome_' in feature:
                type_counts['outcome'] += 1
            elif feature.startswith('tfidf_'):
                type_counts['tfidf'] += 1
            elif feature.startswith('topic_'):
                type_counts['topic'] += 1
            elif 'semantic' in feature:
                type_counts['semantic'] += 1
            elif 'quality_' in feature:
                type_counts['quality'] += 1
            else:
                type_counts['other'] += 1

        logger.info("=" * 50)
        logger.info("FEATURE SELECTION SUMMARY")
        logger.info("=" * 50)
        logger.info(f"Total selected: {len(self.selected_features)}/{self.target_features}")

        for ftype, count in type_counts.items():
            if count > 0:
                logger.info(f"  {ftype}: {count}")

        # Top features by importance
        if self.feature_importance_scores:
            top_features = self.get_top_features(10)
            logger.info(f"\nTop 10 features by mutual information:")
            for i, feature in enumerate(top_features, 1):
                score = self.feature_importance_scores[feature]['mutual_info']
                logger.info(f"  {i:2d}. {feature[:40]:<40} ({score:.4f})")

        logger.info("=" * 50)

    def get_top_features(self, n=20):
        """Get top N features by mutual information"""
        if not self.feature_importance_scores:
            return self.selected_features[:n]

        sorted_features = sorted(
            self.feature_importance_scores.items(),
            key=lambda x: x[1]['mutual_info'],
            reverse=True
        )

        return [f[0] for f in sorted_features[:n]]

    def get_feature_categories(self):
        """Return selected features organized by category"""
        categories = {
            'Work Capacity': [f for f in self.selected_features if 'work_' in f],
            'Evidence Quality': [f for f in self.selected_features if 'evidence_' in f],
            'Medical': [f for f in self.selected_features if 'medical_' in f or 'entity_' in f],
            'Outcomes': [f for f in self.selected_features if 'outcome_' in f],
            'Text Quality': [f for f in self.selected_features if 'quality_' in f],
            'TF-IDF': [f for f in self.selected_features if f.startswith('tfidf_')],
            'Topics': [f for f in self.selected_features if f.startswith('topic_')],
            'Semantic': [f for f in self.selected_features if 'semantic' in f],
            'Other': []
        }

        # Assign remaining features to 'Other'
        assigned = set()
        for cat_features in categories.values():
            assigned.update(cat_features)

        categories['Other'] = [f for f in self.selected_features if f not in assigned]

        # Remove empty categories
        return {k: v for k, v in categories.items() if v}

    def transform(self, X, feature_names=None):
        """Transform feature matrix using selected features"""
        if not self.selected_features:
            raise ValueError("Must call fit_select first")

        if isinstance(X, pd.DataFrame):
            # Ensure all selected features exist
            missing_features = set(self.selected_features) - set(X.columns)
            if missing_features:
                logger.warning(f"Missing features in transform: {missing_features}")
                # Add missing features as zeros
                for feature in missing_features:
                    X[feature] = 0.0

            return X[self.selected_features]
        else:
            # Convert to DataFrame first
            if feature_names is None:
                raise ValueError("feature_names required when X is not DataFrame")

            X_df = pd.DataFrame(X, columns=feature_names)
            return self.transform(X_df).values
