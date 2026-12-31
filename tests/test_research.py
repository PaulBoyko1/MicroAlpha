import numpy as np
import pandas as pd
import pytest

from microalpha.research.experiment import evaluate_logistic_baseline
from microalpha.research.labels import add_forward_midprice_labels
from microalpha.research.splits import WalkForwardSplit, expanding_walk_forward


def test_grouped_forward_label_does_not_cross_session() -> None:
    frame = pd.DataFrame({"midprice": [100.0, 101.0, 200.0, 201.0], "session": [1, 1, 2, 2]})
    result = add_forward_midprice_labels(frame, horizon_events=1, group_col="session")
    assert np.isnan(result.loc[1, "direction_1e"])
    assert result.loc[2, "direction_1e"] == 1


@pytest.mark.parametrize("midprice", [[0.0, 100.0], [100.0, np.inf]])
def test_forward_labels_reject_invalid_midprices(midprice: list[float]) -> None:
    frame = pd.DataFrame({"midprice": midprice})
    with pytest.raises(ValueError, match="finite and positive"):
        add_forward_midprice_labels(frame, horizon_events=1)


def test_forward_labels_reject_nonfinite_neutral_threshold() -> None:
    frame = pd.DataFrame({"midprice": [100.0, 101.0]})
    with pytest.raises(ValueError, match="finite non-negative"):
        add_forward_midprice_labels(frame, horizon_events=1, neutral_bps=float("nan"))


def test_grouped_forward_labels_require_contiguous_sessions() -> None:
    frame = pd.DataFrame({"midprice": [100.0, 101.0, 200.0], "session": [1, 2, 1]})
    with pytest.raises(ValueError, match="contiguous session blocks"):
        add_forward_midprice_labels(frame, horizon_events=1, group_col="session")


def test_purge_must_cover_label_horizon() -> None:
    with pytest.raises(ValueError, match="at least label_horizon"):
        expanding_walk_forward(
            100, min_train_size=40, test_size=10, purge_size=4, label_horizon=5
        )


def test_walk_forward_rejects_overlapping_or_empty_test_windows() -> None:
    with pytest.raises(ValueError, match="at least test_size"):
        expanding_walk_forward(
            100,
            min_train_size=40,
            test_size=10,
            purge_size=10,
            label_horizon=10,
            step_size=5,
        )
    with pytest.raises(ValueError, match="does not produce"):
        expanding_walk_forward(
            20,
            min_train_size=10,
            test_size=10,
            purge_size=1,
            label_horizon=1,
        )


def test_walk_forward_is_ordered_and_purged() -> None:
    splits = expanding_walk_forward(
        30, min_train_size=10, test_size=5, purge_size=2, label_horizon=2
    )
    assert len(splits) == 3
    assert splits[0].train.tolist() == list(range(10))
    assert splits[0].test.tolist() == list(range(12, 17))


def test_logistic_baseline_returns_fold_metrics() -> None:
    x = np.linspace(-2.0, 2.0, 80)
    frame = pd.DataFrame({"x": x, "y": np.where(x >= 0, 1, -1)})
    splits = expanding_walk_forward(
        80, min_train_size=50, test_size=10, purge_size=1, label_horizon=1
    )
    metrics = evaluate_logistic_baseline(
        frame, feature_columns=["x"], label_column="y", splits=splits
    )
    assert list(metrics.columns) == [
        "fold",
        "train_rows",
        "test_rows",
        "majority_accuracy",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "train_classes",
        "test_classes",
        "unseen_test_rows",
        "majority_balanced_accuracy",
        "majority_macro_f1",
        "model_correct_rows",
        "majority_correct_rows",
    ]
    assert len(metrics) == 2


def test_logistic_baseline_rejects_label_as_feature() -> None:
    frame = pd.DataFrame({"x": [0.0, 1.0], "y": [-1, 1]})
    with pytest.raises(ValueError, match="label column cannot be used"):
        evaluate_logistic_baseline(
            frame,
            feature_columns=["y"],
            label_column="y",
            splits=[],
        )


def test_logistic_baseline_rejects_overlapping_fold_indices() -> None:
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [-1, 1, -1, 1]})
    split = WalkForwardSplit(train=np.array([0, 1, 2]), test=np.array([2, 3]))
    with pytest.raises(ValueError, match="train indices must precede"):
        evaluate_logistic_baseline(
            frame,
            feature_columns=["x"],
            label_column="y",
            splits=[split],
        )


def test_logistic_baseline_rejects_infinite_features() -> None:
    frame = pd.DataFrame(
        {
            "x": [np.inf, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0],
            "y": [-1, -1, -1, 1, 1, 1, -1, 1],
        }
    )
    split = WalkForwardSplit(train=np.arange(0, 6), test=np.arange(6, 8))
    with pytest.raises(ValueError, match="training features must be finite"):
        evaluate_logistic_baseline(
            frame,
            feature_columns=["x"],
            label_column="y",
            splits=[split],
        )


@pytest.mark.parametrize(
    ("first_start", "second_start"),
    [(8, 9), (12, 8)],
)
def test_logistic_baseline_rejects_duplicate_or_reordered_test_rows(
    first_start: int, second_start: int
) -> None:
    frame = pd.DataFrame({"x": np.arange(20), "y": np.tile([-1, 1], 10)})
    splits = [
        WalkForwardSplit(train=np.arange(0, 6), test=np.arange(first_start, first_start + 4)),
        WalkForwardSplit(train=np.arange(0, 6), test=np.arange(second_start, second_start + 4)),
    ]
    with pytest.raises(ValueError, match="non-overlapping"):
        evaluate_logistic_baseline(
            frame,
            feature_columns=["x"],
            label_column="y",
            splits=splits,
        )


@pytest.mark.parametrize("partition", ["train", "test"])
def test_logistic_baseline_rejects_decreasing_unsigned_indices(partition: str) -> None:
    frame = pd.DataFrame({"x": np.arange(20), "y": np.tile([-1, 1], 10)})
    train = np.array([0, 1, 2, 5, 3], dtype=np.uint64)
    test = np.array([4, 6, 7], dtype=np.uint64)
    if partition == "test":
        train = np.array([0, 1, 2], dtype=np.uint64)
        test = np.array([4, 7, 6], dtype=np.uint64)
    split = WalkForwardSplit(train=train, test=test)
    with pytest.raises(ValueError, match=f"{partition} indices must be strictly increasing"):
        evaluate_logistic_baseline(frame, feature_columns=["x"], label_column="y", splits=[split])


def test_logistic_baseline_accepts_increasing_unsigned_indices() -> None:
    frame = pd.DataFrame({"x": np.arange(20), "y": np.tile([-1, 1], 10)})
    split = WalkForwardSplit(
        train=np.arange(6, dtype=np.uint64), test=np.arange(8, 12, dtype=np.uint64)
    )
    metrics = evaluate_logistic_baseline(
        frame, feature_columns=["x"], label_column="y", splits=[split]
    )
    assert metrics.loc[0, "train_rows"] == 6
    assert metrics.loc[0, "test_rows"] == 4


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_evaluation_rejects_training_labels_reaching_test_window(dtype: type) -> None:
    frame = pd.DataFrame({"x": np.arange(20), "y": np.tile([-1, 1], 10)})
    split = WalkForwardSplit(
        train=np.arange(0, 6, dtype=dtype), test=np.arange(7, 12, dtype=dtype)
    )
    with pytest.raises(ValueError, match="purge.*label_horizon"):
        evaluate_logistic_baseline(
            frame, feature_columns=["x"], label_column="y", splits=[split], label_horizon=2
        )


def test_evaluation_accepts_boundary_safe_label_horizon() -> None:
    frame = pd.DataFrame({"x": np.arange(20), "y": np.tile([-1, 1], 10)})
    split = WalkForwardSplit(train=np.arange(0, 6), test=np.arange(8, 12))
    result = evaluate_logistic_baseline(
        frame, feature_columns=["x"], label_column="y", splits=[split], label_horizon=2
    )
    assert result.loc[0, "test_rows"] == 4


@pytest.mark.parametrize("horizon", [-1, True, 1.5])
def test_evaluation_rejects_invalid_label_horizon(horizon: int) -> None:
    frame = pd.DataFrame({"x": np.arange(20), "y": np.tile([-1, 1], 10)})
    split = WalkForwardSplit(train=np.arange(0, 6), test=np.arange(8, 12))
    with pytest.raises(ValueError, match="label_horizon must be a non-negative integer"):
        evaluate_logistic_baseline(
            frame, feature_columns=["x"], label_column="y", splits=[split], label_horizon=horizon
        )


def test_evaluation_preserves_distinct_large_integer_labels() -> None:
    large = 2**53
    frame = pd.DataFrame({"x": np.tile([-1, 1], 10), "y": np.tile([large, large + 1], 10)})
    split = WalkForwardSplit(train=np.arange(10), test=np.arange(10, 20))
    metrics = evaluate_logistic_baseline(
        frame, feature_columns=["x"], label_column="y", splits=[split]
    )
    assert metrics.loc[0, "accuracy"] == pytest.approx(1.0)


@pytest.mark.parametrize("partition", ["training", "test"])
def test_evaluation_rejects_out_of_range_labels(partition: str) -> None:
    labels = np.tile([0, 1], 10).astype(np.uint64)
    labels[0 if partition == "training" else 10] = 2**63
    frame = pd.DataFrame({"x": np.tile([-1, 1], 10), "y": labels})
    split = WalkForwardSplit(train=np.arange(10), test=np.arange(10, 20))
    with pytest.raises(ValueError, match=f"{partition} labels.*int64"):
        evaluate_logistic_baseline(frame, feature_columns=["x"], label_column="y", splits=[split])


@pytest.mark.parametrize(
    "sessions",
    [pd.Series(["A", "B", "A"], dtype="string"), pd.Series([1, 2, 1], dtype="Int64")],
)
def test_grouped_labels_reject_first_session_reappearance_with_nullable_dtype(
    sessions: pd.Series
) -> None:
    frame = pd.DataFrame({"midprice": [100.0, 101.0, 102.0], "session": sessions})
    with pytest.raises(ValueError, match="contiguous session blocks"):
        add_forward_midprice_labels(frame, horizon_events=1, group_col="session")


def test_evaluation_reports_heldout_classes_absent_from_training() -> None:
    frame = pd.DataFrame(
        {
            "x": [-2.0, 2.0, -1.0, 1.0, -2.0, 2.0, 1.0, -1.0],
            "y": [-1, 1, -1, 1, -1, 0, 0, 1],
        }
    )
    split = WalkForwardSplit(train=np.arange(4), test=np.arange(4, 8))
    result = evaluate_logistic_baseline(
        frame, feature_columns=["x"], label_column="y", splits=[split]
    )
    assert result.loc[0, "train_classes"] == 2
    assert result.loc[0, "test_classes"] == 3
    assert result.loc[0, "unseen_test_rows"] == 2
    # Unseen classes must remain in the evaluated denominator.
    assert result.loc[0, "test_rows"] == 4


@pytest.mark.parametrize("future", [99.0, 101.0])
def test_exact_neutral_boundary_remains_neutral(future: float) -> None:
    frame = pd.DataFrame({"midprice": [100.0, future]})
    result = add_forward_midprice_labels(frame, horizon_events=1, neutral_bps=100.0)
    assert result.loc[0, "direction_1e"] == 0
    assert abs(result.loc[0, "forward_return_1e_bps"]) == 100.0


def test_forward_label_rejects_nonrepresentable_return() -> None:
    frame = pd.DataFrame({"midprice": [np.finfo(float).tiny, np.finfo(float).max]})
    with pytest.raises(ValueError, match="forward returns must be finite"):
        add_forward_midprice_labels(frame, horizon_events=1)


@pytest.mark.parametrize(("future", "direction"), [(98.99, -1), (101.01, 1), (100.99, 0)])
def test_neutral_boundary_still_distinguishes_nearby_returns(
    future: float, direction: int
) -> None:
    frame = pd.DataFrame({"midprice": [100.0, future]})
    assert add_forward_midprice_labels(
        frame, horizon_events=1, neutral_bps=100.0
    ).loc[0, "direction_1e"] == direction


@pytest.mark.parametrize("partition", ["training", "test"])
@pytest.mark.parametrize("field", ["features", "labels"])
def test_evaluation_rejects_complex_inputs(partition: str, field: str) -> None:
    x = np.tile([-1.0, 1.0], 10)
    y = np.tile([-1, 1], 10)
    index = 0 if partition == "training" else 10
    if field == "features":
        x = x.astype(object)
        x[index] += 1j
    else:
        y = y.astype(object)
        y[index] += 1j
    frame = pd.DataFrame({"x": x, "y": y})
    split = WalkForwardSplit(train=np.arange(10), test=np.arange(10, 20))
    with pytest.raises(ValueError, match=f"{partition} {field} must be real"):
        evaluate_logistic_baseline(frame, feature_columns=["x"], label_column="y", splits=[split])


def test_evaluation_rejects_datetime_labels_instead_of_encoding_nanoseconds() -> None:
    frame = pd.DataFrame(
        {"x": np.tile([-1, 1], 10),
         "y": pd.to_datetime(np.tile(["2020-01-01", "2020-01-02"], 10))}
    )
    split = WalkForwardSplit(train=np.arange(10), test=np.arange(10, 20))
    with pytest.raises(ValueError, match="labels must be real"):
        evaluate_logistic_baseline(frame, feature_columns=["x"], label_column="y", splits=[split])


def test_majority_baseline_reports_comparable_imbalanced_scores() -> None:
    frame = pd.DataFrame(
        {
            "x": [-2.0, 2.0, -1.0, 1.0, -2.0, -1.0, -3.0, 2.0],
            "y": [-1, 1, -1, -1, -1, -1, -1, 1],
        }
    )
    split = WalkForwardSplit(train=np.arange(4), test=np.arange(4, 8))
    metrics = evaluate_logistic_baseline(
        frame, feature_columns=["x"], label_column="y", splits=[split]
    )
    assert metrics.loc[0, "majority_accuracy"] == pytest.approx(0.75)
    assert metrics.loc[0, "majority_correct_rows"] == 3
    assert metrics.loc[0, "model_correct_rows"] == round(
        metrics.loc[0, "accuracy"] * metrics.loc[0, "test_rows"]
    )
    assert metrics.loc[0, "majority_balanced_accuracy"] == pytest.approx(0.5)
    assert metrics.loc[0, "majority_macro_f1"] == pytest.approx(3 / 7)


def test_macro_f1_uses_same_heldout_label_set_for_both_classifiers() -> None:
    frame = pd.DataFrame(
        {"x": [-2.0, -1.0, -3.0, 2.0, -2.0, 2.0], "y": [-1, -1, -1, 1, 1, 1]}
    )
    split = WalkForwardSplit(train=np.arange(4), test=np.arange(4, 6))
    metrics = evaluate_logistic_baseline(
        frame, feature_columns=["x"], label_column="y", splits=[split]
    )
    # The majority class is absent from test; it must not invent a second
    # supported class when calculating the baseline macro score.
    assert metrics.loc[0, "test_classes"] == 1
    assert metrics.loc[0, "majority_balanced_accuracy"] == pytest.approx(0.0)
    assert metrics.loc[0, "majority_macro_f1"] == pytest.approx(0.0)
    assert metrics.loc[0, "macro_f1"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("duplicate", ["feature", "label"])
def test_evaluation_rejects_ambiguous_selected_columns(duplicate: str) -> None:
    values = np.column_stack([np.tile([-1, 1], 10)] * 3)
    columns = ["x", "x", "y"] if duplicate == "feature" else ["x", "y", "y"]
    frame = pd.DataFrame(values, columns=columns)
    split = WalkForwardSplit(train=np.arange(10), test=np.arange(10, 20))
    with pytest.raises(ValueError, match="selected experiment columns must be unambiguous"):
        evaluate_logistic_baseline(frame, feature_columns=["x"], label_column="y", splits=[split])


def test_evaluation_allows_duplicate_unselected_columns() -> None:
    values = np.column_stack([np.tile([-1, 1], 10)] * 4)
    frame = pd.DataFrame(values, columns=["x", "y", "unused", "unused"])
    split = WalkForwardSplit(train=np.arange(10), test=np.arange(10, 20))
    metrics = evaluate_logistic_baseline(
        frame, feature_columns=["x"], label_column="y", splits=[split]
    )
    assert metrics.loc[0, "test_rows"] == 10
