# claim_prediction/config/settings.py

import os
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Union

import yaml
from dotenv import load_dotenv

load_dotenv()


@dataclass
class PipelineConfig:
    target_column: str = "target"


@dataclass
class AzureConfig:
    """Azure OpenAI configuration optimized for parallel processing"""
    endpoint: str = None
    api_version: str = "2024-08-01-preview"
    deployment_name: str = "chatckb-preprod-openai-syd-gpt-4o"
    max_tokens: int = 1000  # OPTIMIZED for faster processing
    temperature: float = 0.1

    # OPTIMIZED: Connection settings for parallel processing
    request_timeout: int = 120  # INCREASED for batch processing
    max_retries: int = 2
    backoff_factor: float = 1.5

    # Enhanced token management
    token_refresh_buffer_seconds: int = 300
    auth_retry_attempts: int = 3
    auth_retry_delay: float = 2.0

    # OPTIMIZED: Rate limiting for parallel requests
    rate_limit_delay: float = 1.0  # REDUCED for parallel batches
    max_concurrent_requests: int = 8  # INCREASED for parallel processing

    @classmethod
    def from_env(cls) -> 'AzureConfig':
        return cls(
            endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
            deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4"),
            max_tokens=int(os.getenv("AZURE_OPENAI_MAX_TOKENS", 1000)),
            temperature=float(os.getenv("AZURE_OPENAI_TEMPERATURE", 0.1)),
            request_timeout=int(os.getenv("AZURE_OPENAI_REQUEST_TIMEOUT", 120)),
            max_retries=int(os.getenv("AZURE_OPENAI_MAX_RETRIES", 2)),
            backoff_factor=float(os.getenv("AZURE_OPENAI_BACKOFF_FACTOR", 1.5)),
            token_refresh_buffer_seconds=int(os.getenv("AZURE_TOKEN_REFRESH_BUFFER", 300)),
            auth_retry_attempts=int(os.getenv("AZURE_AUTH_RETRY_ATTEMPTS", 3)),
            auth_retry_delay=float(os.getenv("AZURE_AUTH_RETRY_DELAY", 2.0)),
            rate_limit_delay=float(os.getenv("AZURE_RATE_LIMIT_DELAY", 1.0)),
            max_concurrent_requests=int(os.getenv("AZURE_MAX_CONCURRENT_REQUESTS", 8)),
        )


@dataclass
class TargetCreationConfig:
    use_multiple_signals: bool = True
    require_confidence_threshold: float = 0.3
    combine_strategies: List[str] = field(default_factory=lambda: ["status", "events", "payment", "text"])
    strategy_weights: Dict[str, float] = field(default_factory=lambda: {
        "payment": 0.4,
        "events": 0.3,
        "status": 0.2,
        "text": 0.1
    })


@dataclass
class DataConfig:
    """Data processing configuration with enhanced parameters"""
    chunk_size: int = 10000
    max_text_length: int = 2000
    random_seed: int = 42
    test_size: float = 0.2
    validation_size: float = 0.1
    min_target_class_size: int = 50
    max_missing_rate: float = 0.8
    remove_duplicates: bool = True
    optimize_memory: bool = True

    # ADDED: Missing parameters from fixes
    date_format_dayfirst: bool = True
    date_format: Optional[str] = None
    category_threshold: float = 0.5  # For memory optimization

    # File paths
    claims_notes_path: str = "data/claims_notes.csv"
    policy_benefits_path: str = "data/policy_benefits.csv"
    claims_events_path: str = "data/claims_events.csv"

    target_creation: TargetCreationConfig = field(default_factory=TargetCreationConfig)


@dataclass
class CachingConfig:
    """More conservative caching for development/debugging"""
    enabled: bool = True
    cache_directory: str = "feature_cache"
    cache_ttl_hours: int = 24  # REDUCED from 168
    training_cache_ttl_hours: int = 6  # REDUCED from 12
    max_cache_size_gb: int = 10
    auto_cleanup: bool = True
    cleanup_older_than_days: int = 7  # REDUCED from 30
    force_refresh: bool = False  # Set to True to bypass cache completely

    # Split-aware caching
    split_aware_caching: bool = True
    separate_training_cache: bool = True

    strategies: Dict[str, str] = field(default_factory=lambda: {
        "llm": "always",
        "text_tfidf": "large",
        "text_stats": "never",
        "structured": "never",
        "temporal": "never"
    })

    # More frequent validation
    validate_data_consistency: bool = True
    hash_sample_size: int = 500  # REDUCED from 1000


@dataclass
class TrainingConfig:
    """Enhanced training config with LLM debugging"""
    is_retraining: bool = False
    fresh_features: bool = False  # Set to True if cache issues persist
    use_cached_expensive_features: bool = True

    # Split-type tracking
    enable_split_type_tracking: bool = True
    prevent_cache_leakage: bool = True

    # NEW: Debugging and monitoring
    debug_llm_features: bool = True  # NEW: Extra logging
    monitor_api_usage: bool = True  # NEW: Track API patterns
    fail_fast_on_llm_errors: bool = False  # NEW: Continue with defaults

    cv_folds: int = 5
    stratified_cv: bool = True


@dataclass
class ErrorHandlingConfig:
    """NEW: Comprehensive error handling for LLM features"""
    llm_fallback_strategy: str = "default_values"  # Use 3.0 for all on failure
    max_llm_failures_per_batch: int = 3  # Skip batch after failures
    circuit_breaker_enabled: bool = True  # Stop after repeated failures
    circuit_breaker_threshold: int = 10  # Threshold for breaker
    circuit_breaker_reset_timeout: int = 300  # 5 min before retry

    # Timeout handling
    progressive_timeout: bool = True  # Increase timeout on retries
    max_timeout_seconds: int = 120  # Maximum timeout
    timeout_multiplier: float = 1.5  # Multiply timeout on retry


@dataclass
class EarlyStoppingConfig:
    enabled: bool = True
    patience: int = 10
    min_delta: float = 0.001
    restore_best_weights: bool = True


@dataclass
class ModelSelectionConfig:
    metric: str = "roc_auc"
    cross_validate: bool = True
    save_all_models: bool = True


@dataclass
class HyperparameterTuningConfig:
    enabled: bool = False
    method: str = "optuna"
    n_trials: int = 100
    timeout_minutes: int = 60


@dataclass
class ModelConfig:
    output_dir: str = "models/outputs"
    ensemble_method: str = "weighted_average"
    calibrate_probabilities: bool = True
    models_to_train: List[str] = field(default_factory=lambda: ["random_forest", "xgboost", "lightgbm"])
    model_selection: ModelSelectionConfig = field(default_factory=ModelSelectionConfig)
    hyperparameter_tuning: HyperparameterTuningConfig = field(default_factory=HyperparameterTuningConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    lightgbm_params: Dict[str, Any] = field(default_factory=lambda: {
        'n_estimators': 1000,
        'learning_rate': 0.01,
        'max_depth': 6,
        'num_leaves': 31,
        'min_child_samples': 20,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'random_state': 42,
        'verbose': -1,
        'force_col_wise': True,
        'feature_pre_filter': False,
        'early_stopping_rounds': 50
    })
    random_forest_params: Dict[str, Any] = field(default_factory=lambda: {
        'n_estimators': 500,
        'max_depth': 15,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'max_features': "sqrt",
        'bootstrap': True,
        'random_state': 42,
        'n_jobs': -1
    })
    xgboost_params: Dict[str, Any] = field(default_factory=lambda: {
        'n_estimators': 1000,
        'learning_rate': 0.01,
        'max_depth': 6,
        'min_child_weight': 1,
        'gamma': 0,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'random_state': 42,
        'verbosity': 0,
        'early_stopping_rounds': 50
    })


# Keep your existing configurations (no changes needed)
@dataclass
class ExplainabilityConfig:
    generate_shap: bool = True
    shap_sample_size: int = 1000
    generate_plots: bool = True
    create_html_report: bool = True
    plot_dpi: int = 300
    feature_importance: Dict[str, Any] = field(default_factory=lambda: {
        'by_type': True,
        'top_k_features': 50,
        'plot_importance': True
    })
    business_analysis: Dict[str, Any] = field(default_factory=lambda: {
        'cost_benefit_analysis': True,
        'threshold_optimization': True,
        'generate_recommendations': True
    })


@dataclass
class ValidationConfig:
    strict_temporal_split: bool = True
    buffer_days: int = 7
    comprehensive_validation: bool = True
    business_metrics: bool = True
    drift_detection: bool = True
    performance_monitoring: bool = True
    alert_thresholds: Dict[str, Any] = field(default_factory=lambda: {
        'min_accuracy': 0.75,
        'min_roc_auc': 0.80,
        'max_drift_score': 0.1
    })


@dataclass
class LoggingConfig:
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_to_file: bool = True
    log_file: str = "logs/training.log"
    max_file_size_mb: int = 100
    backup_count: int = 5
    feature_pipeline_level: str = "INFO"
    data_processing_level: str = "INFO"
    model_training_level: str = "INFO"
    cache_level: str = "WARNING"


@dataclass
class PerformanceConfig:
    """Updated performance config with LLM-specific limits"""
    max_memory_gb: int = 16
    enable_memory_monitoring: bool = True
    enable_profiling: bool = False
    max_workers: int = 2  # REDUCED from 4
    chunk_processing: bool = True
    cleanup_temp_files: bool = True
    cleanup_on_error: bool = True

    # NEW: LLM-specific resource limits
    llm_processing: Dict[str, Any] = field(default_factory=lambda: {
        'memory_limit_gb': 4,  # NEW: Memory limit for LLM
        'timeout_buffer_seconds': 10,  # NEW: Additional timeout buffer
        'circuit_breaker_threshold': 5,  # NEW: Stop after failures
    })


@dataclass
class ParallelProcessingConfig:
    """NEW: Configuration for parallel LLM processing"""
    enabled: bool = True
    max_workers: int = 6  # Parallel workers for LLM
    use_thread_pool: bool = True  # Use ThreadPoolExecutor
    worker_timeout: int = 300  # 5 minutes per worker

    # Batch processing
    batch_size: int = 10  # Texts per API call
    max_concurrent_batches: int = 6  # Concurrent batch processing

    # Error handling
    max_worker_failures: int = 3  # Stop worker after failures
    worker_restart_enabled: bool = True  # Restart failed workers
    batch_retry_enabled: bool = True  # Retry failed batches


@dataclass
class LLMFeaturesConfig:
    """OPTIMIZED LLM features configuration with parallel processing"""
    # Core processing settings
    batch_size: int = 10
    max_retries: int = 2
    timeout_seconds: int = 120
    enable_caching: bool = True
    cache_by_text_hash: bool = True

    # NEW: Parallel processing configuration
    enable_parallel_processing: bool = True
    parallel_config: ParallelProcessingConfig = field(default_factory=ParallelProcessingConfig)

    # Performance controls
    delay_between_batches: float = 0.5  # REDUCED for parallel processing
    max_concurrent_workers: int = 6  # INCREASED for parallel
    exponential_backoff: bool = True
    connection_pool_size: int = 8  # INCREASED for parallel connections

    # Enhanced error handling
    circuit_breaker_enabled: bool = True
    circuit_breaker_threshold: int = 10
    circuit_breaker_reset_timeout: int = 300
    fallback_to_defaults: bool = True

    # Split-aware parameters
    split_aware_processing: bool = True
    separate_split_cache: bool = True

    # Feature definitions with optimized prompts
    features: Dict[str, Any] = field(default_factory=lambda: {
        'sentiment_score': {
            'enabled': True,
            'scale': [0, 1],
            'prompt_type': 'sentiment_analysis',
            'timeout_override': 60
        },
        'urgency_level': {
            'enabled': True,
            'scale': [0, 1],
            'prompt_type': 'urgency_assessment',
            'timeout_override': 60
        },
        'complexity_score': {
            'enabled': True,
            'scale': [0, 1],
            'prompt_type': 'complexity_rating',
            'timeout_override': 60
        },
        'medical_terms_count': {
            'enabled': True,
            'scale': [0, 50],
            'prompt_type': 'medical_term_count',
            'timeout_override': 45
        },
        'legal_terms_count': {
            'enabled': True,
            'scale': [0, 20],
            'prompt_type': 'legal_term_count',
            'timeout_override': 45
        },
        'emotional_intensity': {
            'enabled': True,
            'scale': [0, 1],
            'prompt_type': 'emotional_analysis',
            'timeout_override': 60
        }
    })


@dataclass
class FeatureConfig:
    llm_cache_only: bool = False
    """Updated feature configuration"""

    # Feature toggles
    use_text_features: bool = True
    use_multiple_text_features: bool = True
    use_structured_features: bool = True
    use_temporal_features: bool = True
    use_llm_features: bool = True
    use_keywords: bool = True
    use_parallel_processing: bool = True
    use_parallel_llm: bool = True
    max_workers: int = 8

    # Text feature config
    primary_text_strategy: str = 'full'
    text_feature_mode: str = "australian_life_insurance"
    text_column: str = 'notetext_clean'

    # Transformer config
    use_transformers: bool = True
    transformer_model: str = "dmis-lab/biobert-base-cased-v1.1"
    max_sequence_length: int = 512

    # NLP pipeline config
    use_spacy: bool = True
    spacy_model: str = "en_core_web_sm"
    min_entity_confidence: float = 0.7

    # Feature optimization
    max_semantic_dimensions: int = 10
    enable_entity_extraction: bool = True
    enable_quality_analysis: bool = True
    enable_semantic_features: bool = True

    # Australian-specific settings
    australian_context_weight: float = 1.5
    work_capacity_emphasis: bool = True
    evidence_quality_scoring: bool = True

    # Updated configurations
    caching: CachingConfig = field(default_factory=CachingConfig)
    llm_features: LLMFeaturesConfig = field(default_factory=LLMFeaturesConfig)

    # Keep your existing text_features config
    text_features: Dict[str, Any] = field(default_factory=lambda: {
        'max_features': 1000,
        'ngram_range': [1, 2],
        'min_df': 5,
        'max_df': 0.95,
        'use_sentiment': True,
        'use_readability': True,
        'use_svd': True,
        'svd_components': 50,
        'max_tfidf_features': 1000,
        'min_df_ratio': 0.01,
        'max_df_ratio': 0.95,
        'min_texts_for_tfidf': 2,
        'min_texts_for_svd': 5,
        'medical_keywords': [
            'injury', 'medical', 'treatment', 'doctor', 'hospital', 'pain',
            'therapy', 'rehabilitation', 'physiotherapy', 'surgery'
        ],
        'insurance_keywords': [
            'claim', 'benefit', 'coverage', 'policy', 'compensation',
            'premium', 'deductible', 'settlement'
        ]
    })

    # Keep existing structured and temporal configs
    structured_features: Dict[str, Any] = field(default_factory=lambda: {
        'categorical_encoding': 'target',
        'handle_missing': 'median',
        'scale_features': True,
        'create_derived_features': True,
        'flag_features': True
    })
    temporal_features: Dict[str, Any] = field(default_factory=lambda: {
        'create_cyclical': True,
        'create_bins': True,
        'create_seasonal': True,
        'handle_missing_dates': True
    })

@dataclass
class MLflowConfig:
    tracking_uri: str = "mlruns"
    experiment_name: str = "insurance_claims_prediction"
    register_models: bool = True
    registered_model_name: str = "insurance_claims_model"
    log_models: bool = True
    log_artifacts: bool = True
    log_params: bool = True
    log_metrics: bool = True
    autolog: bool = False
    default_tags: Dict[str, str] = field(default_factory=dict)



@dataclass
class Config:
    """Main configuration class with new error handling"""
    data: 'DataConfig' = field(default_factory=lambda: DataConfig())
    features: FeatureConfig = field(default_factory=FeatureConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    model: 'ModelConfig' = field(default_factory=lambda: ModelConfig())  # Keep your existing
    explainability: 'ExplainabilityConfig' = field(default_factory=lambda: ExplainabilityConfig())  # Keep existing
    azure: AzureConfig = field(default_factory=AzureConfig)
    validation: 'ValidationConfig' = field(default_factory=lambda: ValidationConfig())  # Keep existing
    logging: 'LoggingConfig' = field(default_factory=lambda: LoggingConfig())  # Keep existing
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    error_handling: ErrorHandlingConfig = field(default_factory=ErrorHandlingConfig)  # NEW
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)

    @classmethod
    def from_yaml(cls, config_path: str):
        """Enhanced YAML loading with better error handling"""
        try:
            with open(config_path, 'r') as f:
                config_dict = yaml.safe_load(f)

            def create_config_object(config_class, data_dict):
                if not data_dict:
                    return config_class()

                init_kwargs = {}
                for field_name, field_info in config_class.__dataclass_fields__.items():
                    if field_name in data_dict:
                        field_value = data_dict[field_name]
                        field_type = field_info.type

                        # Handle Optional types
                        if hasattr(field_type, '__origin__') and field_type.__origin__ is Union:
                            field_type = field_type.__args__[0]

                        if hasattr(field_type, '__dataclass_fields__'):
                            init_kwargs[field_name] = create_config_object(field_type, field_value)
                        else:
                            init_kwargs[field_name] = field_value

                return config_class(**init_kwargs)

            # Create all config objects
            config_objects = {}
            config_classes = {
                'data': DataConfig,
                'features': FeatureConfig,
                'training': TrainingConfig,
                'azure': AzureConfig,
                'performance': PerformanceConfig,
                'error_handling': ErrorHandlingConfig,
                # Add other configs as needed
            }

            for section_name, section_class in config_classes.items():
                config_objects[section_name] = create_config_object(
                    section_class, config_dict.get(section_name, {})
                )

            # Create the main config with available objects
            return cls(**{k: v for k, v in config_objects.items() if k in cls.__dataclass_fields__})

        except Exception as e:
            raise RuntimeError(f"Failed to load configuration from {config_path}: {e}")

    def get_optimized_llm_settings(self) -> Dict[str, Any]:
        """Get the optimized LLM settings for debugging"""
        return {
            'azure_timeout': self.azure.request_timeout,
            'azure_retries': self.azure.max_retries,
            'llm_batch_size': self.features.llm_features.batch_size,
            'llm_timeout': self.features.llm_features.timeout_seconds,
            'rate_limit_delay': self.azure.rate_limit_delay,
            'concurrent_requests': self.azure.max_concurrent_requests,
            'token_refresh_buffer': self.azure.token_refresh_buffer_seconds,
        }


@dataclass
class RefactoredConfig:
    """Example configuration for refactored system"""

    @staticmethod
    def get_analyzer_config():
        return {
            'enable_claim_specific_features': True,
            'enable_temporal_analysis': True,
            'enable_fraud_detection': True,
            'enable_occupational_matching': True,
            'supported_claim_types': ['Mental', 'Cancer', 'Musculoskeletal', 'Injury', 'Circulatory', 'Respiratory'],
            'feature_extraction_batch_size': 100,
            'use_analyzer_coordinator': True
        }


