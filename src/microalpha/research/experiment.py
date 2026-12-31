"""Leakage-aware baseline evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from microalpha.research.splits import WalkForwardSplit


@dataclass(frozen=True)
class FoldMetrics:
    fold: int
    train_rows: int
    test_rows: int
    majority_accuracy: float
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    train_classes: int
    test_classes: int
    unseen_test_rows: int
    majority_balanced_accuracy: float
    majority_macro_f1: float
    model_correct_rows: int
    majority_correct_rows: int


def evaluate_logistic_baseline(
    frame: pd.DataFrame,
    *,
    feature_columns: list[str],
    label_column: str,
    splits: list[WalkForwardSplit],
    label_horizon: int = 0,
) -> pd.DataFrame:
    """Evaluate regularized logistic regression on validated chronological folds.

    For forward labels, supply their event horizon to reject training labels
    whose information reaches the test window. Zero allows contemporaneous labels.
    """
    if isinstance(label_horizon, bool) or not isinstance(label_horizon, int) or label_horizon < 0:
        raise ValueError("label_horizon must be a non-negative integer")
    if not feature_columns:
        raise ValueError("at least one feature column is required")
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("feature columns must be unique")
    if label_column in feature_columns:
        raise ValueError("label column cannot be used as a feature")
    requested = set(feature_columns + [label_column])
    ambiguous = requested.intersection(frame.columns[frame.columns.duplicated(keep=False)])
    if ambiguous:
        raise ValueError(f"selected experiment columns must be unambiguous: {sorted(ambiguous)}")
    missing = requested - set(frame.columns)
    if missing:
        raise ValueError(f"missing experiment columns: {sorted(missing)}")
    if not splits:
        raise ValueError("at least one walk-forward split is required")

    # Validate the entire sequence before fitting any models. Otherwise callers
    # constructing splits directly can double-count or reorder held-out events.
    previous_test_end = -1
    for fold_number, split in enumerate(splits, start=1):
        _validate_split(
            split, n_rows=len(frame), fold_number=fold_number, label_horizon=label_horizon
        )
        if split.test[0] <= previous_test_end:
            raise ValueError(f"fold {fold_number} test windows must be ordered and non-overlapping")
        previous_test_end = int(split.test[-1])

    rows: list[FoldMetrics] = []
    for fold_number, split in enumerate(splits, start=1):
        train = frame.iloc[split.train].dropna(subset=feature_columns + [label_column])
        test = frame.iloc[split.test].dropna(subset=feature_columns + [label_column])
        if train.empty or test.empty:
            raise ValueError(f"fold {fold_number} has no valid rows after NaN filtering")

        x_train = _finite_feature_matrix(train, feature_columns, fold_number, "training")
        y_train = _integer_labels(train[label_column], fold_number, "training")
        x_test = _finite_feature_matrix(test, feature_columns, fold_number, "test")
        y_test = _integer_labels(test[label_column], fold_number, "test")
        classes, counts = np.unique(y_train, return_counts=True)
        if len(classes) < 2:
            raise ValueError(f"fold {fold_number} training labels contain fewer than two classes")
        majority_class = int(classes[np.argmax(counts)])
        majority_pred = np.full_like(y_test, majority_class)

        model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(C=1.0, max_iter=2_000)),
            ]
        )
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        # Both classifiers' macro-F1 use exactly the categories supported by
        # the held-out labels, regardless of which categories are predicted.
        test_labels = np.unique(y_test)
        rows.append(
            FoldMetrics(
                fold=fold_number,
                train_rows=len(train),
                test_rows=len(test),
                majority_accuracy=float(accuracy_score(y_test, majority_pred)),
                accuracy=float(accuracy_score(y_test, predicted)),
                balanced_accuracy=float(balanced_accuracy_score(y_test, predicted)),
                macro_f1=float(f1_score(
                    y_test, predicted, labels=test_labels, average="macro", zero_division=0
                )),
                train_classes=len(classes),
                test_classes=len(test_labels),
                unseen_test_rows=int(np.count_nonzero(~np.isin(y_test, classes))),
                majority_balanced_accuracy=float(balanced_accuracy_score(y_test, majority_pred)),
                majority_macro_f1=float(f1_score(
                    y_test, majority_pred, labels=test_labels, average="macro", zero_division=0
                )),
                model_correct_rows=int(np.count_nonzero(predicted == y_test)),
                majority_correct_rows=int(np.count_nonzero(majority_pred == y_test)),
            )
        )
    return pd.DataFrame([row.__dict__ for row in rows])


def _validate_split(
    split: WalkForwardSplit, *, n_rows: int, fold_number: int, label_horizon: int
) -> None:
    _validate_indices(split.train, name="train", n_rows=n_rows, fold_number=fold_number)
    _validate_indices(split.test, name="test", n_rows=n_rows, fold_number=fold_number)
    if split.train[-1] >= split.test[0]:
        raise ValueError(f"fold {fold_number} train indices must precede test indices")
    # Convert before arithmetic to avoid unsigned or fixed-width overflow.
    if int(split.test[0]) - int(split.train[-1]) - 1 < label_horizon:
        raise ValueError(f"fold {fold_number} purge must be at least label_horizon")


def _validate_indices(
    indices: np.ndarray,
    *,
    name: str,
    n_rows: int,
    fold_number: int,
) -> None:
    if not isinstance(indices, np.ndarray) or indices.ndim != 1 or len(indices) == 0:
        raise ValueError(f"fold {fold_number} {name} indices must be a non-empty 1D array")
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(f"fold {fold_number} {name} indices must be integers")
    if (indices < 0).any() or (indices >= n_rows).any():
        raise ValueError(f"fold {fold_number} {name} indices are out of bounds")
    # Compare directly: subtraction can wrap for unsigned integer indices.
    if not np.all(indices[1:] > indices[:-1]):
        raise ValueError(f"fold {fold_number} {name} indices must be strictly increasing")


def _finite_feature_matrix(
    frame: pd.DataFrame,
    feature_columns: list[str],
    fold_number: int,
    partition: str,
) -> np.ndarray:
    selected = frame[feature_columns]
    if any(_nonreal_dtype(dtype) for dtype in selected.dtypes):
        raise ValueError(f"fold {fold_number} {partition} features must be real numeric values")
    try:
        numeric: pd.DataFrame = selected.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"fold {fold_number} {partition} features must be numeric") from exc
    if any(_nonreal_dtype(dtype) for dtype in numeric.dtypes):
        raise ValueError(f"fold {fold_number} {partition} features must be real numeric values")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"fold {fold_number} {partition} features must be finite")
    return values


def _nonreal_dtype(dtype: np.dtype | pd.api.extensions.ExtensionDtype) -> bool:
    # Real numeric inputs must not silently lose imaginary components or
    # acquire an arbitrary timestamp unit through coercion.
    return (
        pd.api.types.is_complex_dtype(dtype)
        or pd.api.types.is_datetime64_any_dtype(dtype)
        or pd.api.types.is_timedelta64_dtype(dtype)
    )


def _integer_labels(series: pd.Series, fold_number: int, partition: str) -> np.ndarray:
    if _nonreal_dtype(series.dtype):
        raise ValueError(f"fold {fold_number} {partition} labels must be real numeric values")
    try:
        numeric = pd.to_numeric(series, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"fold {fold_number} {partition} labels must be numeric") from exc

    if _nonreal_dtype(numeric.dtype):
        raise ValueError(f"fold {fold_number} {partition} labels must be real numeric values")
    if pd.api.types.is_integer_dtype(numeric.dtype):
        # Preserve integer class IDs exactly instead of passing through float64.
        minimum, maximum = int(numeric.min()), int(numeric.max())
    else:
        values = numeric.to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError(f"fold {fold_number} {partition} labels must be finite integers")
        minimum, maximum = int(values.min()), int(values.max())

    bounds = np.iinfo(np.int64)
    if minimum < bounds.min or maximum > bounds.max:
        raise ValueError(f"fold {fold_number} {partition} labels must fit in int64 range")
    return numeric.to_numpy(dtype=np.int64)
