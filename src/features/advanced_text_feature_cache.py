import hashlib
import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class AdvancedTextFeatureCache:
    """
    Enhanced caching system specifically designed for expensive text features
    Supports batch processing, feature-level caching, and intelligent invalidation
    """

    def __init__(self, config, base_cache_dir: str = "feature_cache"):
        self.config = config
        self.base_cache_dir = Path(base_cache_dir)
        self.cache_enabled = getattr(config.features.caching, 'enabled', True)

        # Create specialized cache directories
        self.text_cache_dir = self.base_cache_dir / "text_features"
        self.embedding_cache_dir = self.base_cache_dir / "embeddings"
        self.entity_cache_dir = self.base_cache_dir / "entities"

        # Ensure directories exist
        for cache_dir in [self.text_cache_dir, self.embedding_cache_dir, self.entity_cache_dir]:
            cache_dir.mkdir(parents=True, exist_ok=True)

        # Cache configuration
        self.cache_ttl_hours = getattr(config.features.caching, 'cache_ttl_hours', 168)
        self.max_cache_size_gb = getattr(config.features.caching, 'max_cache_size_gb', 10)

        # Batch processing settings
        self.embedding_batch_size = getattr(config.features, 'embedding_batch_size', 32)
        self.entity_batch_size = getattr(config.features, 'entity_batch_size', 64)

        # Cache statistics
        self.cache_stats = {
            'embeddings': {'hits': 0, 'misses': 0, 'batch_hits': 0},
            'entities': {'hits': 0, 'misses': 0},
            'features': {'hits': 0, 'misses': 0}
        }

        self.embedding_cache = {}

    def _generate_text_hash(self, text: str, feature_type: str, model_config: Dict = None) -> str:
        """Generate stable hash for text + configuration"""
        # Include feature type and model configuration in hash
        hash_input = f"{text}|{feature_type}"

        if model_config:
            config_str = json.dumps(model_config, sort_keys=True)
            hash_input += f"|{config_str}"

        return hashlib.sha256(hash_input.encode()).hexdigest()

    def _generate_batch_hash(self, texts: List[str], feature_type: str, model_config: Dict = None) -> str:
        """Generate hash for batch of texts"""
        # Sort texts to ensure consistent hashing regardless of order
        sorted_texts = sorted(texts)
        combined_text = "|".join(sorted_texts)
        return self._generate_text_hash(combined_text, feature_type, model_config)

    def cache_embeddings_batch(self, texts: List[str], embeddings: np.ndarray,
                               model_name: str, cache_context: str = None) -> None:
        """Cache embeddings for a batch of texts"""
        if not self.cache_enabled:
            return

        try:
            model_config = {'model_name': model_name, 'context': cache_context}

            # Cache individual embeddings
            for text, embedding in zip(texts, embeddings):
                text_hash = self._generate_text_hash(text, 'embedding', model_config)
                cache_file = self.embedding_cache_dir / f"{text_hash}.pkl"

                cache_data = {
                    'embedding': embedding,
                    'model_name': model_name,
                    'text_length': len(text),
                    'timestamp': pd.Timestamp.now().isoformat(),
                    'cache_context': cache_context
                }

                with open(cache_file, 'wb') as f:
                    pickle.dump(cache_data, f)

            # Cache batch embedding for future batch requests
            batch_hash = self._generate_batch_hash(texts, 'embedding', model_config)
            batch_cache_file = self.embedding_cache_dir / f"batch_{batch_hash}.pkl"

            batch_cache_data = {
                'embeddings': embeddings,
                'texts': texts,
                'model_name': model_name,
                'timestamp': pd.Timestamp.now().isoformat(),
                'cache_context': cache_context
            }

            with open(batch_cache_file, 'wb') as f:
                pickle.dump(batch_cache_data, f)

            logger.debug(f"Cached {len(texts)} embeddings for model {model_name}")

        except Exception as e:
            logger.warning(f"Failed to cache embeddings: {e}")

    def get_cached_embeddings_batch(self, texts: List[str], model_name: str,
                                    cache_context: str = None) -> Optional[np.ndarray]:
        """Retrieve cached embeddings for batch of texts"""
        if not self.cache_enabled:
            return None

        try:
            model_config = {'model_name': model_name, 'context': cache_context}

            # First try batch cache
            batch_hash = self._generate_batch_hash(texts, 'embedding', model_config)
            batch_cache_file = self.embedding_cache_dir / f"batch_{batch_hash}.pkl"

            if batch_cache_file.exists():
                with open(batch_cache_file, 'rb') as f:
                    batch_data = pickle.load(f)

                # Validate cache freshness
                if self._is_cache_valid(batch_data.get('timestamp')):
                    self.cache_stats['embeddings']['batch_hits'] += 1
                    logger.debug(f"Batch cache hit for {len(texts)} embeddings")
                    return batch_data['embeddings']

            # Try individual caches
            cached_embeddings = []
            missing_indices = []

            for i, text in enumerate(texts):
                text_hash = self._generate_text_hash(text, 'embedding', model_config)
                cache_file = self.embedding_cache_dir / f"{text_hash}.pkl"

                if cache_file.exists():
                    try:
                        with open(cache_file, 'rb') as f:
                            cache_data = pickle.load(f)

                        if self._is_cache_valid(cache_data.get('timestamp')):
                            cached_embeddings.append((i, cache_data['embedding']))
                            self.cache_stats['embeddings']['hits'] += 1
                        else:
                            missing_indices.append(i)
                    except Exception as e:
                        logger.warning(f"Failed to load cached embedding: {e}")
                        missing_indices.append(i)
                else:
                    missing_indices.append(i)
                    self.cache_stats['embeddings']['misses'] += 1

            # Return partial results if we have some cached
            if cached_embeddings and not missing_indices:
                # All cached, reconstruct in order
                embeddings_array = np.zeros((len(texts), cached_embeddings[0][1].shape[0]))
                for idx, embedding in cached_embeddings:
                    embeddings_array[idx] = embedding

                logger.debug(f"Individual cache hit for all {len(texts)} embeddings")
                return embeddings_array

            # Partial or no cache hit
            return None

        except Exception as e:
            logger.warning(f"Failed to retrieve cached embeddings: {e}")
            return None

    def cache_entities_batch(self, texts: List[str], entities_list: List[Dict],
                             extractor_config: Dict, cache_context: str = None) -> None:
        """Cache entity extraction results"""
        if not self.cache_enabled:
            return

        try:
            for text, entities in zip(texts, entities_list):
                text_hash = self._generate_text_hash(text, 'entities', extractor_config)
                cache_file = self.entity_cache_dir / f"{text_hash}.pkl"

                cache_data = {
                    'entities': entities,
                    'extractor_config': extractor_config,
                    'text_length': len(text),
                    'timestamp': pd.Timestamp.now().isoformat(),
                    'cache_context': cache_context
                }

                with open(cache_file, 'wb') as f:
                    pickle.dump(cache_data, f)

            logger.debug(f"Cached entities for {len(texts)} texts")

        except Exception as e:
            logger.warning(f"Failed to cache entities: {e}")

    def get_cached_entities_batch(self, texts: List[str], extractor_config: Dict,
                                  cache_context: str = None) -> Dict[int, Dict]:
        """Retrieve cached entities for texts"""
        if not self.cache_enabled:
            return {}

        cached_entities = {}

        try:
            for i, text in enumerate(texts):
                text_hash = self._generate_text_hash(text, 'entities', extractor_config)
                cache_file = self.entity_cache_dir / f"{text_hash}.pkl"

                if cache_file.exists():
                    try:
                        with open(cache_file, 'rb') as f:
                            cache_data = pickle.load(f)

                        if self._is_cache_valid(cache_data.get('timestamp')):
                            cached_entities[i] = cache_data['entities']
                            self.cache_stats['entities']['hits'] += 1
                        else:
                            self.cache_stats['entities']['misses'] += 1
                    except Exception as e:
                        logger.warning(f"Failed to load cached entities: {e}")
                        self.cache_stats['entities']['misses'] += 1
                else:
                    self.cache_stats['entities']['misses'] += 1

        except Exception as e:
            logger.warning(f"Failed to retrieve cached entities: {e}")

        return cached_entities

    def cache_feature_dataframe(self, df: pd.DataFrame, feature_type: str,
                                config_hash: str, cache_context: str = None) -> None:
        """Cache complete feature DataFrame"""
        if not self.cache_enabled:
            return

        try:
            cache_key = f"{feature_type}_{config_hash}_{cache_context or 'default'}"
            cache_file = self.text_cache_dir / f"{cache_key}.pkl"

            cache_data = {
                'features': df,
                'feature_type': feature_type,
                'config_hash': config_hash,
                'timestamp': pd.Timestamp.now().isoformat(),
                'cache_context': cache_context,
                'shape': df.shape
            }

            with open(cache_file, 'wb') as f:
                pickle.dump(cache_data, f)

            logger.debug(f"Cached {feature_type} features: {df.shape}")

        except Exception as e:
            logger.warning(f"Failed to cache feature DataFrame: {e}")

    def get_cached_feature_dataframe(self, feature_type: str, config_hash: str,
                                     expected_index: pd.Index, cache_context: str = None) -> Optional[pd.DataFrame]:
        """Retrieve cached feature DataFrame"""
        if not self.cache_enabled:
            return None

        try:
            cache_key = f"{feature_type}_{config_hash}_{cache_context or 'default'}"
            cache_file = self.text_cache_dir / f"{cache_key}.pkl"

            if cache_file.exists():
                with open(cache_file, 'rb') as f:
                    cache_data = pickle.load(f)

                if self._is_cache_valid(cache_data.get('timestamp')):
                    cached_df = cache_data['features']

                    # Validate index compatibility
                    if cached_df.index.equals(expected_index):
                        self.cache_stats['features']['hits'] += 1
                        logger.debug(f"Feature cache hit for {feature_type}: {cached_df.shape}")
                        return cached_df
                    else:
                        logger.debug(f"Feature cache index mismatch for {feature_type}")
                        self.cache_stats['features']['misses'] += 1
                else:
                    logger.debug(f"Feature cache expired for {feature_type}")
                    self.cache_stats['features']['misses'] += 1
            else:
                self.cache_stats['features']['misses'] += 1

        except Exception as e:
            logger.warning(f"Failed to retrieve cached features: {e}")
            self.cache_stats['features']['misses'] += 1

        return None

    def _is_cache_valid(self, timestamp_str: str) -> bool:
        """Check if cache entry is still valid"""
        if not timestamp_str:
            return False

        try:
            cached_time = pd.Timestamp(timestamp_str)
            expiry_time = cached_time + pd.Timedelta(hours=self.cache_ttl_hours)
            return pd.Timestamp.now() < expiry_time
        except Exception:
            return False

    def get_cache_statistics(self) -> Dict[str, Any]:
        """Get cache performance statistics"""
        stats = self.cache_stats.copy()

        # Calculate hit rates
        for cache_type in stats:
            hits = stats[cache_type]['hits']
            misses = stats[cache_type]['misses']
            total = hits + misses

            stats[cache_type]['hit_rate'] = hits / total if total > 0 else 0.0
            stats[cache_type]['total_requests'] = total

        # Add cache size information
        stats['cache_sizes'] = {
            'embeddings_mb': self._get_directory_size(self.embedding_cache_dir),
            'entities_mb': self._get_directory_size(self.entity_cache_dir),
            'features_mb': self._get_directory_size(self.text_cache_dir)
        }

        return stats

    def _get_directory_size(self, directory: Path) -> float:
        """Get directory size in MB"""
        try:
            total_size = sum(f.stat().st_size for f in directory.rglob('*') if f.is_file())
            return total_size / (1024 * 1024)
        except Exception:
            return 0.0

    def cleanup_expired_cache(self) -> Dict[str, int]:
        """Clean up expired cache entries"""
        if not self.cache_enabled:
            return {'removed': 0}

        removed_count = 0

        for cache_dir in [self.embedding_cache_dir, self.entity_cache_dir, self.text_cache_dir]:
            for cache_file in cache_dir.glob('*.pkl'):
                try:
                    with open(cache_file, 'rb') as f:
                        cache_data = pickle.load(f)

                    if not self._is_cache_valid(cache_data.get('timestamp')):
                        cache_file.unlink()
                        removed_count += 1

                except Exception as e:
                    logger.warning(f"Failed to check cache file {cache_file}: {e}")
                    # Remove corrupted cache files
                    try:
                        cache_file.unlink()
                        removed_count += 1
                    except Exception:
                        pass

        logger.info(f"Cleaned up {removed_count} expired cache entries")
        return {'removed': removed_count}
