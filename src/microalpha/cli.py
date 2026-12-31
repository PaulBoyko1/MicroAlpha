"""Command-line interface for inspection and baseline research."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from microalpha import __version__
from microalpha.data.lobster import load_lobster_pair
from microalpha.data.synthetic import write_synthetic_fixture
from microalpha.features.book import add_book_features
from microalpha.features.flow import add_event_flow_features, add_top_of_book_ofi
from microalpha.research.experiment import evaluate_logistic_baseline
from microalpha.research.labels import add_forward_midprice_labels
from microalpha.research.splits import expanding_walk_forward


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="microalpha")
    subparsers = parser.add_subparsers(dest="command", required=True)

    synthetic_parser = subparsers.add_parser(
        "synthetic-fixture", help="create deterministic toy LOBSTER-format CSV files"
    )
    synthetic_parser.add_argument("directory", type=Path)

    inspect_parser = subparsers.add_parser("inspect", help="inspect a LOBSTER file pair")
    _add_data_args(inspect_parser)
    inspect_parser.add_argument("--rows", type=int, default=5)

    research_parser = subparsers.add_parser("research", help="run a purged logistic baseline")
    _add_data_args(research_parser)
    research_parser.add_argument("--horizon", type=int, required=True)
    research_parser.add_argument("--neutral-bps", type=float, default=0.0)
    research_parser.add_argument("--min-train", type=int, required=True)
    research_parser.add_argument("--test-size", type=int, required=True)
    research_parser.add_argument("--step-size", type=int)
    research_parser.add_argument(
        "--report-json", type=Path, help="write an exclusive, reproducible JSON research report"
    )
    return parser


def _add_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("message", type=Path)
    parser.add_argument("orderbook", type=Path)
    parser.add_argument("--levels", type=int, default=10)


def _input_fingerprints(message: Path, orderbook: Path) -> dict[str, str]:
    fingerprints: dict[str, str] = {}
    for name, path in (("message", message), ("orderbook", orderbook)):
        with path.open("rb") as source:
            fingerprints[name] = hashlib.file_digest(source, "sha256").hexdigest()
    return fingerprints


def _enrich(message: Path, orderbook: Path, levels: int) -> pd.DataFrame:
    frame = load_lobster_pair(message, orderbook, levels=levels)
    frame = add_book_features(frame, levels=levels)
    frame = add_event_flow_features(frame)
    return add_top_of_book_ofi(frame)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "synthetic-fixture":
        try:
            write_synthetic_fixture(args.directory)
        except FileExistsError:
            parser.error("synthetic fixture directory must not already exist")
        print(f"Created deterministic synthetic fixture (80 rows, 1 level): {args.directory}")
        print("Toy pipeline check only; not real market observations or predictive evidence.")
        return

    fingerprint = None
    if args.command == "research" and args.report_json is not None:
        if args.report_json.exists():
            parser.error("JSON report already exists")
        fingerprint = _input_fingerprints(args.message, args.orderbook)
    frame = _enrich(args.message, args.orderbook, args.levels)
    if args.command == "inspect":
        columns = [
            "time",
            "event_type",
            "midprice",
            "spread_bps",
            "queue_imbalance",
            "microprice_edge_bps",
            f"depth_imbalance_{args.levels}",
            "top_of_book_ofi",
        ]
        print(frame[columns].head(args.rows).to_string(index=False))
        return

    labeled = add_forward_midprice_labels(
        frame,
        horizon_events=args.horizon,
        neutral_bps=args.neutral_bps,
    )
    splits = expanding_walk_forward(
        len(labeled),
        min_train_size=args.min_train,
        test_size=args.test_size,
        step_size=args.step_size,
        purge_size=args.horizon,
        label_horizon=args.horizon,
    )
    features = [
        "spread_bps",
        "queue_imbalance",
        "microprice_edge_bps",
        f"depth_imbalance_{args.levels}",
        "top_of_book_ofi",
        "signed_liquidity_change",
    ]
    metrics = evaluate_logistic_baseline(
        labeled,
        feature_columns=features,
        label_column=f"direction_{args.horizon}e",
        splits=splits,
        label_horizon=args.horizon,
    )
    # Complete-case filtering can remove events from a held-out fold. Show
    # the candidate count and coverage rather than making scores look universal.
    report = metrics.assign(
        train_candidate_rows=[len(split.train) for split in splits],
        test_candidate_rows=[len(split.test) for split in splits],
    )
    report["train_coverage"] = report["train_rows"] / report["train_candidate_rows"]
    report["test_coverage"] = report["test_rows"] / report["test_candidate_rows"]
    print(report.to_string(index=False))
    evaluated = int(report["test_rows"].sum())
    candidates = int(report["test_candidate_rows"].sum())
    print(f"\nheld-out row coverage: {evaluated}/{candidates} ({evaluated / candidates:.2%})")
    unseen = int(report["unseen_test_rows"].sum())
    print(f"held-out rows with labels absent from training: {unseen}/{evaluated}")
    model_correct = int(report["model_correct_rows"].sum())
    majority_correct = int(report["majority_correct_rows"].sum())
    pooled_accuracy = {
        "evaluated_rows": evaluated,
        "model_correct_rows": model_correct,
        "majority_correct_rows": majority_correct,
        "accuracy": model_correct / evaluated,
        "majority_accuracy": majority_correct / evaluated,
    }
    print(f"pooled held-out accuracy: {model_correct}/{evaluated} ({model_correct/evaluated:.2%})")
    print(
        f"pooled majority accuracy: {majority_correct}/{evaluated} "
        f"({majority_correct/evaluated:.2%})"
    )
    print("\nmean metrics (equal-weight folds)")
    scores = metrics[[
        "majority_accuracy", "accuracy", "majority_balanced_accuracy", "balanced_accuracy",
        "majority_macro_f1", "macro_f1",
    ]]
    means = scores.mean()
    print(means.to_string())
    variation = {
        name: {
            "minimum": float(scores[name].min()),
            "maximum": float(scores[name].max()),
            "population_std": float(scores[name].std(ddof=0)) if len(scores) > 1 else None,
        }
        for name in scores.columns
    }
    print("\nobserved fold metric variation (descriptive, not confidence intervals)")
    if len(scores) == 1:
        print("variability unavailable for one fold")
    else:
        print(pd.DataFrame.from_dict(variation, orient="index").to_string())
    if args.report_json is not None:
        if fingerprint != _input_fingerprints(args.message, args.orderbook):
            parser.error("research input changed while generating the report")
        # These are original positional candidate windows, before NaN
        # filtering. Half-open bounds make the purge independently auditable.
        fold_audit = report.assign(
            train_start_row=[int(split.train[0]) for split in splits],
            train_end_row_exclusive=[int(split.train[-1]) + 1 for split in splits],
            test_start_row=[int(split.test[0]) for split in splits],
            test_end_row_exclusive=[int(split.test[-1]) + 1 for split in splits],
            purge_rows=[int(split.test[0]) - int(split.train[-1]) - 1 for split in splits],
        )
        payload = {
            "schema_version": 2,
            "metric_definitions": {
                "macro_f1_label_support": "observed_heldout_labels",
            },
            "package_version": __version__,
            "dependencies": {
                name: version(name) for name in ("numpy", "pandas", "scikit-learn")
            },
            "input_sha256": fingerprint,
            "parameters": {
                "levels": args.levels,
                "horizon": args.horizon,
                "neutral_bps": args.neutral_bps,
                "min_train": args.min_train,
                "test_size": args.test_size,
                "step_size": args.test_size if args.step_size is None else args.step_size,
                "purge_size": args.horizon,
            },
            "feature_columns": features,
            "heldout": {
                "evaluated_rows": evaluated,
                "candidate_rows": candidates,
                "coverage": evaluated / candidates,
                "unseen_label_rows": unseen,
            },
            "pooled_heldout_accuracy": pooled_accuracy,
            "mean_metrics_equal_weight_folds": means.to_dict(),
            "fold_metric_variation": {"fold_count": len(scores), "metrics": variation},
            "folds": fold_audit.to_dict(orient="records"),
        }
        encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        try:
            with args.report_json.open("x", encoding="utf-8", newline="\n") as destination:
                destination.write(encoded)
        except FileExistsError:
            parser.error("JSON report already exists")
        print(f"JSON report: {args.report_json}")
