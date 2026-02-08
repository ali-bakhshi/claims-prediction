# claim_prediction/src/utils/pipeline_diagnostics.py
import json
import logging
import pickle
from pathlib import Path

import joblib

logger = logging.getLogger(__name__)


def diagnose_pipeline_files(model_path: str):
    """Comprehensive diagnostic tool for pipeline files"""

    model_dir = Path(model_path)
    print("=" * 80)
    print("PIPELINE FILES DIAGNOSTIC REPORT")
    print("=" * 80)

    if not model_dir.exists():
        print(f"ERROR: Model directory does not exist: {model_dir}")
        return

    print(f"Model Directory: {model_dir}")
    print(f"Directory exists: {model_dir.exists()}")
    print()

    # Check all files
    print("DIRECTORY CONTENTS:")
    print("-" * 40)

    all_files = {}
    for item in model_dir.rglob("*"):
        if item.is_file():
            rel_path = item.relative_to(model_dir)
            size = item.stat().st_size
            all_files[str(rel_path)] = {
                'path': item,
                'size': size,
                'exists': True
            }
            print(f"  {rel_path} ({size:,} bytes)")

    print()

    # Check critical files
    critical_files = {
        'feature_names_by_type.json': 'Feature metadata (CRITICAL)',
        'final_feature_order.json': 'Feature order (BACKUP)',
        'feature_pipeline.pkl': 'Feature pipeline (PRIMARY)',
        'final_model.pkl': 'Trained model (CRITICAL)',
        'feature_components/metadata.json': 'Component metadata (FALLBACK)'
    }

    print("CRITICAL FILES ANALYSIS:")
    print("-" * 40)

    for filename, description in critical_files.items():
        if filename in all_files:
            file_info = all_files[filename]
            status = "OK" if file_info['size'] > 0 else "EMPTY"
            print(f"  ✓ {filename}: {status} ({file_info['size']:,} bytes)")
            print(f"    Purpose: {description}")

            # Test file integrity
            if filename.endswith('.pkl'):
                integrity = test_pickle_integrity(file_info['path'])
                print(f"    Integrity: {integrity}")
            elif filename.endswith('.json'):
                integrity = test_json_integrity(file_info['path'])
                print(f"    Integrity: {integrity}")
            print()
        else:
            print(f"  ✗ {filename}: MISSING")
            print(f"    Purpose: {description}")
            print()

    # Analyze feature metadata specifically
    print("FEATURE METADATA ANALYSIS:")
    print("-" * 40)

    feature_metadata = analyze_feature_metadata(model_dir)
    for source, info in feature_metadata.items():
        if info['available']:
            print(f"  {source}: AVAILABLE")
            print(f"    Features: {info['feature_count']}")
            print(f"    Types: {info['feature_types']}")
            if info['sample_features']:
                print(f"    Sample: {info['sample_features'][:3]}")
        else:
            print(f"  {source}: NOT AVAILABLE")
            if info['error']:
                print(f"    Error: {info['error']}")
        print()

    # Generate recommendations
    print("RECOMMENDATIONS:")
    print("-" * 40)

    recommendations = generate_recommendations(all_files, critical_files, feature_metadata)
    for i, rec in enumerate(recommendations, 1):
        print(f"  {i}. {rec}")

    print()
    print("=" * 80)


def test_pickle_integrity(file_path: Path) -> str:
    """Test if a pickle file can be loaded"""
    try:
        with open(file_path, 'rb') as f:
            # Try reading first few bytes
            header = f.read(10)
            if len(header) == 0:
                return "EMPTY FILE"

        # Try loading with joblib first
        try:
            joblib.load(file_path)
            return "OK (joblib)"
        except Exception:
            pass

        # Try loading with pickle
        try:
            with open(file_path, 'rb') as f:
                pickle.load(f)
            return "OK (pickle)"
        except Exception as e:
            return f"CORRUPTED ({type(e).__name__})"

    except Exception as e:
        return f"READ ERROR ({e})"


def test_json_integrity(file_path: Path) -> str:
    """Test if a JSON file can be loaded"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            json.load(f)
        return "OK"
    except json.JSONDecodeError as e:
        return f"INVALID JSON ({e})"
    except Exception as e:
        return f"READ ERROR ({e})"


def analyze_feature_metadata(model_dir: Path) -> dict:
    """Analyze available feature metadata sources"""

    sources = {
        'Primary Metadata': {
            'file': 'feature_names_by_type.json',
            'available': False,
            'feature_count': 0,
            'feature_types': [],
            'sample_features': [],
            'error': None
        },
        'Feature Order': {
            'file': 'final_feature_order.json',
            'available': False,
            'feature_count': 0,
            'feature_types': ['order_based'],
            'sample_features': [],
            'error': None
        },
        'Component Metadata': {
            'file': 'feature_components/metadata.json',
            'available': False,
            'feature_count': 0,
            'feature_types': [],
            'sample_features': [],
            'error': None
        },
        'Training Metadata': {
            'file': 'training_metadata.json',
            'available': False,
            'feature_count': 0,
            'feature_types': ['inferred'],
            'sample_features': [],
            'error': None
        }
    }

    # Check primary metadata
    try:
        primary_path = model_dir / sources['Primary Metadata']['file']
        if primary_path.exists():
            with open(primary_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if 'final_feature_order' in data:
                features = data['final_feature_order']
                sources['Primary Metadata'].update({
                    'available': True,
                    'feature_count': len(features),
                    'feature_types': ['combined'],
                    'sample_features': features[:5] if features else []
                })
            elif 'feature_names_by_type' in data:
                fnames_by_type = data['feature_names_by_type']
                all_features = []
                for ftype, fnames in fnames_by_type.items():
                    if isinstance(fnames, list):
                        all_features.extend(fnames)

                sources['Primary Metadata'].update({
                    'available': True,
                    'feature_count': len(all_features),
                    'feature_types': list(fnames_by_type.keys()),
                    'sample_features': all_features[:5]
                })
    except Exception as e:
        sources['Primary Metadata']['error'] = str(e)

    # Check feature order
    try:
        order_path = model_dir / sources['Feature Order']['file']
        if order_path.exists():
            with open(order_path, 'r', encoding='utf-8') as f:
                features = json.load(f)

            if isinstance(features, list):
                sources['Feature Order'].update({
                    'available': True,
                    'feature_count': len(features),
                    'sample_features': features[:5]
                })
    except Exception as e:
        sources['Feature Order']['error'] = str(e)

    # Check component metadata
    try:
        comp_path = model_dir / sources['Component Metadata']['file']
        if comp_path.exists():
            with open(comp_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if 'feature_names_by_type' in data:
                fnames_by_type = data['feature_names_by_type']
                all_features = []
                for ftype, fnames in fnames_by_type.items():
                    if isinstance(fnames, list):
                        all_features.extend(fnames)

                sources['Component Metadata'].update({
                    'available': True,
                    'feature_count': len(all_features),
                    'feature_types': list(fnames_by_type.keys()),
                    'sample_features': all_features[:5]
                })
    except Exception as e:
        sources['Component Metadata']['error'] = str(e)

    # Check training metadata
    try:
        training_path = model_dir / sources['Training Metadata']['file']
        if training_path.exists():
            with open(training_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if 'expected_features' in data:
                features = data['expected_features']
                if isinstance(features, list):
                    sources['Training Metadata'].update({
                        'available': True,
                        'feature_count': len(features),
                        'sample_features': features[:5]
                    })
    except Exception as e:
        sources['Training Metadata']['error'] = str(e)

    return sources


def generate_recommendations(all_files: dict, critical_files: dict, feature_metadata: dict) -> list:
    """Generate actionable recommendations based on analysis"""

    recommendations = []

    # Check for corrupted pipeline
    if 'feature_pipeline.pkl' in all_files:
        if all_files['feature_pipeline.pkl']['size'] == 0:
            recommendations.append("feature_pipeline.pkl is empty - re-run training with fixed saving")
        else:
            recommendations.append(
                "feature_pipeline.pkl exists but may be corrupted - try the new robust test pipeline")
    else:
        recommendations.append("feature_pipeline.pkl is missing - use component reconstruction or emergency pipeline")

    # Check for feature metadata
    available_metadata = sum(1 for source in feature_metadata.values() if source['available'])
    if available_metadata == 0:
        recommendations.append("CRITICAL: No feature metadata available - cannot determine expected features")
        recommendations.append("Re-run training with the fixed training pipeline that saves metadata properly")
    elif available_metadata == 1:
        recommendations.append("Only one source of feature metadata available - create backup metadata files")

    # Check model files
    model_files = ['final_model.pkl', 'calibrated_ensemble.pkl', 'base_ensemble.pkl']
    available_models = sum(1 for mf in model_files if mf in all_files and all_files[mf]['size'] > 0)

    if available_models == 0:
        recommendations.append("CRITICAL: No model files available - re-run training")
    elif available_models == 1:
        recommendations.append("Only one model file available - training may have partially failed")

    # Feature count consistency
    feature_counts = [source['feature_count'] for source in feature_metadata.values() if source['available']]
    if len(set(feature_counts)) > 1:
        recommendations.append(f"Inconsistent feature counts across metadata sources: {feature_counts}")
        recommendations.append("This suggests pipeline save/load issues during training")

    # Specific fixes
    if any("CORRUPTED" in str(info) for info in all_files.values()):
        recommendations.append("Use the new bulletproof test pipeline that handles corrupted files")

    recommendations.append("Replace test_pipeline.py with the fixed version provided")
    recommendations.append("Run the diagnostic tool after each training to catch issues early")

    return recommendations


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        diagnose_pipeline_files(sys.argv[1])
    else:
        print("Usage: python pipeline_diagnostics.py <model_directory>")
