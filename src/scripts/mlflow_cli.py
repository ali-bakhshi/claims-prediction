# src/scripts/mlflow_cli.py
"""
Comprehensive MLflow management CLI for claims prediction project
Usage: python -m src.scripts.mlflow_cli [command] [options]
"""

import argparse
import mlflow
import pandas as pd
import json
from pathlib import Path
from tabulate import tabulate
from datetime import datetime
import logging

from ..utils.mlflow_manager import MLflowExperimentManager, list_experiments, list_runs, get_best_run
from ..config.settings import Config

logger = logging.getLogger(__name__)


def compare_runs(experiment_name: str, max_results: int = 10, metric: str = "accuracy"):
    """Compare runs within an experiment with enhanced analysis"""

    try:
        # Load default config for MLflow manager
        config = Config.from_yaml("config.yaml")
        mlflow_manager = MLflowExperimentManager(config, experiment_name)

        # Get run comparison
        comparison = mlflow_manager.get_run_comparison(max_results)

        if "error" in comparison:
            print(f"Error getting run comparison: {comparison['error']}")
            return

        if comparison["runs_found"] == 0:
            print(f"No runs found in experiment '{experiment_name}'")
            return

        # Display comparison table
        runs = comparison["comparison"]

        # Prepare data for tabulation
        table_data = []
        headers = ["Run ID", "Run Name", "Status", "Training Type", "Start Time"]

        # Add metric columns that exist
        available_metrics = set()
        for run in runs:
            available_metrics.update([k for k in run.keys() if k not in
                                      ["run_id", "run_name", "status", "training_type", "start_time"]])

        metric_columns = sorted(list(available_metrics))[:5]  # Show top 5 metrics
        headers.extend(metric_columns)

        for run in runs:
            row = [
                run["run_id"],
                run["run_name"],
                run["status"],
                run["training_type"],
                run["start_time"]
            ]

            # Add metric values
            for metric_col in metric_columns:
                value = run.get(metric_col)
                if value is not None:
                    row.append(f"{value:.4f}" if isinstance(value, float) else str(value))
                else:
                    row.append("N/A")

            table_data.append(row)

        print(f"\nRun Comparison for experiment '{experiment_name}':")
        print(f"Total runs found: {comparison['runs_found']}")
        print("\n" + tabulate(table_data, headers=headers, tablefmt='grid'))

        # Show best run details
        if "best_run" in comparison:
            best = comparison["best_run"]
            print(f"\nBest performing run:")
            print(f"  Run ID: {best['run_id']}")
            print(f"  Run Name: {best['run_name']}")
            print(f"  Best {metric}: {best.get(metric, 'N/A')}")

        # Show experiment URL
        if "experiment_url" in comparison:
            print(f"\nView in MLflow UI: {comparison['experiment_url']}")

    except Exception as e:
        print(f"Error comparing runs: {e}")


def analyze_model_performance(experiment_name: str, metric: str = "accuracy"):
    """Analyze model performance trends across runs"""

    try:
        config = Config.from_yaml("config.yaml")
        mlflow_manager = MLflowExperimentManager(config, experiment_name)

        comparison = mlflow_manager.get_run_comparison(max_runs=50)

        if "error" in comparison or comparison["runs_found"] == 0:
            print(f"No data available for analysis in experiment '{experiment_name}'")
            return

        runs = comparison["comparison"]

        # Extract metric values
        metric_values = []
        successful_runs = 0
        failed_runs = 0

        for run in runs:
            if run["status"] == "FINISHED":
                successful_runs += 1
                if metric in run and run[metric] is not None:
                    metric_values.append(run[metric])
            else:
                failed_runs += 1

        print(f"\n=== PERFORMANCE ANALYSIS: {experiment_name} ===")
        print(f"Total runs analyzed: {len(runs)}")
        print(f"Successful runs: {successful_runs}")
        print(f"Failed runs: {failed_runs}")
        print(f"Success rate: {successful_runs / (successful_runs + failed_runs) * 100:.1f}%")

        if metric_values:
            import numpy as np

            print(f"\n{metric.upper()} Statistics:")
            print(f"  Best: {max(metric_values):.4f}")
            print(f"  Worst: {min(metric_values):.4f}")
            print(f"  Average: {np.mean(metric_values):.4f}")
            print(f"  Std Dev: {np.std(metric_values):.4f}")
            print(f"  Runs with data: {len(metric_values)}/{successful_runs}")

            # Performance categories
            excellent = len([v for v in metric_values if v >= 0.9])
            good = len([v for v in metric_values if 0.8 <= v < 0.9])
            fair = len([v for v in metric_values if 0.7 <= v < 0.8])
            poor = len([v for v in metric_values if v < 0.7])

            print(f"\nPerformance Distribution:")
            print(f"  Excellent (≥0.90): {excellent} runs")
            print(f"  Good (0.80-0.89): {good} runs")
            print(f"  Fair (0.70-0.79): {fair} runs")
            print(f"  Poor (<0.70): {poor} runs")

        # Training type analysis
        training_types = {}
        for run in runs:
            t_type = run.get("training_type", "unknown")
            if t_type not in training_types:
                training_types[t_type] = {"runs": 0, "metrics": []}
            training_types[t_type]["runs"] += 1
            if metric in run and run[metric] is not None:
                training_types[t_type]["metrics"].append(run[metric])

        if len(training_types) > 1:
            print(f"\nTraining Type Performance:")
            for t_type, data in training_types.items():
                if data["metrics"]:
                    avg_perf = np.mean(data["metrics"])
                    print(f"  {t_type}: {avg_perf:.4f} avg ({data['runs']} runs)")
                else:
                    print(f"  {t_type}: No metric data ({data['runs']} runs)")

        # Recommendations
        print(f"\nRecommendations:")
        if failed_runs > successful_runs:
            print("  - High failure rate detected. Review error logs and configuration")
        elif not metric_values:
            print("  - No performance metrics found. Ensure metrics are being logged")
        elif np.std(metric_values) > 0.1:
            print("  - High performance variance. Consider hyperparameter tuning")
        elif max(metric_values) < 0.8:
            print("  - Overall performance below expectations. Review data quality and features")
        else:
            print("  - Performance looks stable. Consider deploying best model")

    except Exception as e:
        print(f"Error analyzing performance: {e}")


def cleanup_experiments(dry_run: bool = True, keep_best: int = 5):
    """Clean up experiments with enhanced safety"""

    try:
        experiments = mlflow.search_experiments()
        cleanup_candidates = []

        print(f"=== EXPERIMENT CLEANUP {'(DRY RUN)' if dry_run else '(LIVE)'} ===")

        for exp in experiments:
            runs = mlflow.search_runs([exp.experiment_id])

            # Skip if experiment has recent successful runs
            if not runs.empty:
                recent_successful = runs[
                    (runs['status'] == 'FINISHED') &
                    (runs['start_time'] > pd.Timestamp.now() - pd.Timedelta(days=30))
                    ]

                if len(recent_successful) > 0:
                    print(f"KEEPING: {exp.name} - Has {len(recent_successful)} recent successful runs")
                    continue

            # Mark for cleanup if no successful runs or very old
            if runs.empty:
                cleanup_candidates.append((exp, "No runs"))
            elif (runs['status'] == 'FAILED').all():
                cleanup_candidates.append((exp, "All runs failed"))
            elif runs['start_time'].max() < pd.Timestamp.now() - pd.Timedelta(days=90):
                cleanup_candidates.append((exp, "Very old experiment"))

        print(f"\nCleanup candidates found: {len(cleanup_candidates)}")

        for exp, reason in cleanup_candidates:
            print(f"  - {exp.name} (ID: {exp.experiment_id}): {reason}")

            if not dry_run:
                try:
                    mlflow.delete_experiment(exp.experiment_id)
                    print(f"    DELETED")
                except Exception as e:
                    print(f"    ERROR: {e}")

        if dry_run and cleanup_candidates:
            print(f"\nTo actually delete these experiments, run with --no-dry-run")

    except Exception as e:
        print(f"Error during cleanup: {e}")


def export_experiment_data(experiment_name: str, output_path: str = None):
    """Export experiment data for analysis"""

    try:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if not experiment:
            print(f"Experiment '{experiment_name}' not found")
            return

        runs_df = mlflow.search_runs([experiment.experiment_id])

        if runs_df.empty:
            print(f"No runs found in experiment '{experiment_name}'")
            return

        # Set default output path
        if not output_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"mlflow_export_{experiment_name}_{timestamp}.json"

        # Prepare export data
        export_data = {
            "experiment_info": {
                "name": experiment.name,
                "experiment_id": experiment.experiment_id,
                "artifact_location": experiment.artifact_location,
                "lifecycle_stage": experiment.lifecycle_stage,
                "export_timestamp": datetime.now().isoformat(),
                "total_runs": len(runs_df)
            },
            "runs": []
        }

        # Process each run
        for _, run in runs_df.iterrows():
            run_data = {
                "run_id": run["run_id"],
                "run_name": run.get("tags.mlflow.runName", ""),
                "status": run["status"],
                "start_time": str(run["start_time"]),
                "end_time": str(run["end_time"]) if pd.notna(run["end_time"]) else None,
                "metrics": {},
                "parameters": {},
                "tags": {}
            }

            # Extract metrics
            for col in runs_df.columns:
                if col.startswith("metrics."):
                    metric_name = col.replace("metrics.", "")
                    if pd.notna(run[col]):
                        run_data["metrics"][metric_name] = run[col]
                elif col.startswith("params."):
                    param_name = col.replace("params.", "")
                    if pd.notna(run[col]):
                        run_data["parameters"][param_name] = run[col]
                elif col.startswith("tags."):
                    tag_name = col.replace("tags.", "")
                    if pd.notna(run[col]):
                        run_data["tags"][tag_name] = run[col]

            export_data["runs"].append(run_data)

        # Save export data
        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)

        print(f"Exported {len(runs_df)} runs from experiment '{experiment_name}' to {output_path}")

        # Print summary statistics
        successful_runs = len(runs_df[runs_df['status'] == 'FINISHED'])
        print(f"\nExport Summary:")
        print(f"  Total runs: {len(runs_df)}")
        print(f"  Successful runs: {successful_runs}")
        print(f"  Failed runs: {len(runs_df) - successful_runs}")

        # Show metric summary
        metric_cols = [col for col in runs_df.columns if col.startswith("metrics.")]
        if metric_cols:
            print(f"  Metrics exported: {len(metric_cols)}")
            for col in metric_cols[:5]:  # Show first 5
                metric_name = col.replace("metrics.", "")
                valid_values = runs_df[col].dropna()
                if len(valid_values) > 0:
                    print(f"    {metric_name}: {len(valid_values)} runs, "
                          f"best: {valid_values.max():.4f}")

    except Exception as e:
        print(f"Error exporting experiment data: {e}")


def main():
    """Main CLI interface with comprehensive commands"""

    parser = argparse.ArgumentParser(description='MLflow Management CLI for Claims Prediction')

    # Commands
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # List experiments
    list_exp_parser = subparsers.add_parser('list-experiments', help='List all experiments')

    # List runs
    list_runs_parser = subparsers.add_parser('list-runs', help='List runs in experiment')
    list_runs_parser.add_argument('--experiment', required=True, help='Experiment name')
    list_runs_parser.add_argument('--max-results', type=int, default=10, help='Max results')

    # Compare runs
    compare_parser = subparsers.add_parser('compare-runs', help='Compare runs in experiment')
    compare_parser.add_argument('--experiment', required=True, help='Experiment name')
    compare_parser.add_argument('--max-results', type=int, default=10, help='Max results')
    compare_parser.add_argument('--metric', default='accuracy', help='Metric to focus on')

    # Analyze performance
    analyze_parser = subparsers.add_parser('analyze-performance', help='Analyze model performance')
    analyze_parser.add_argument('--experiment', required=True, help='Experiment name')
    analyze_parser.add_argument('--metric', default='accuracy', help='Metric to analyze')

    # Get best run
    best_parser = subparsers.add_parser('get-best-run', help='Get best run from experiment')
    best_parser.add_argument('--experiment', required=True, help='Experiment name')
    best_parser.add_argument('--metric', default='accuracy', help='Metric for comparison')
    best_parser.add_argument('--higher-better', action='store_true', default=True, help='Higher values are better')

    # Cleanup
    cleanup_parser = subparsers.add_parser('cleanup', help='Clean up old experiments')
    cleanup_parser.add_argument('--no-dry-run', action='store_true', help='Actually delete (not just preview)')
    cleanup_parser.add_argument('--keep-best', type=int, default=5, help='Number of best runs to keep')

    # Export
    export_parser = subparsers.add_parser('export', help='Export experiment data')
    export_parser.add_argument('--experiment', required=True, help='Experiment name')
    export_parser.add_argument('--output', help='Output file path')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    try:
        if args.command == 'list-experiments':
            list_experiments()

        elif args.command == 'list-runs':
            list_runs(args.experiment, args.max_results)

        elif args.command == 'compare-runs':
            compare_runs(args.experiment, args.max_results, args.metric)

        elif args.command == 'analyze-performance':
            analyze_model_performance(args.experiment, args.metric)

        elif args.command == 'get-best-run':
            best_run = get_best_run(args.experiment, args.metric, args.higher_better)
            if best_run:
                print(f"\nBest run in {args.experiment}:")
                print(f"  Run ID: {best_run['run_id']}")
                print(f"  {args.metric}: {best_run['metric_value']:.4f}")
                print(f"  Start time: {best_run['start_time']}")
                print(f"\nKey metrics:")
                for metric, value in best_run['metrics'].items():
                    if isinstance(value, (int, float)):
                        print(f"    {metric}: {value:.4f}")
            else:
                print(f"No runs found in experiment '{args.experiment}' with metric '{args.metric}'")

        elif args.command == 'cleanup':
            cleanup_experiments(dry_run=not args.no_dry_run, keep_best=args.keep_best)

        elif args.command == 'export':
            export_experiment_data(args.experiment, args.output)

    except Exception as e:
        print(f"Command failed: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())