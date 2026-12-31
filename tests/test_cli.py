import hashlib
import json
import statistics
from pathlib import Path

import pytest

from microalpha import cli
from microalpha.cli import main


def test_research_cli_reports_filtered_held_out_row_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    message = tmp_path / "message.csv"
    book = tmp_path / "book.csv"
    messages: list[str] = []
    books: list[str] = []
    for i in range(40):
        bid = 1_000_000 + i % 2 * 1000
        # A cross-trade event has no signed liquidity change. It should be
        # excluded by complete-case evaluation, not counted as evaluated.
        event = 6 if i == 15 else 1
        messages.append(f"{34200 + i / 10},{event},{i+1},10,{bid},1")
        books.append(f"{bid+200},100,{bid},100")
    message.write_text("\n".join(messages) + "\n")
    book.write_text("\n".join(books) + "\n")
    monkeypatch.setattr(
        "sys.argv",
        [
            "microalpha", "research", str(message), str(book),
            "--levels", "1", "--horizon", "1", "--min-train", "12", "--test-size", "6",
        ],
    )
    main()
    output = capsys.readouterr().out
    assert "test_candidate_rows" in output
    assert "test_coverage" in output
    assert "held-out row coverage: 23/24 (95.83%)" in output


def test_synthetic_fixture_is_deterministic_and_researchable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = [tmp_path / "first", tmp_path / "second"]
    for path in paths:
        monkeypatch.setattr("sys.argv", ["microalpha", "synthetic-fixture", str(path)])
        main()
        assert "synthetic" in capsys.readouterr().out.lower()
    for name in ("message.csv", "book.csv"):
        assert (paths[0] / name).read_bytes() == (paths[1] / name).read_bytes()
        assert len((paths[0] / name).read_text().splitlines()) == 80

    monkeypatch.setattr(
        "sys.argv",
        [
            "microalpha", "research", str(paths[0] / "message.csv"),
            str(paths[0] / "book.csv"), "--levels", "1", "--horizon", "1",
            "--min-train", "20", "--test-size", "10",
        ],
    )
    main()
    assert "held-out row coverage:" in capsys.readouterr().out

    original = (paths[0] / "message.csv").read_bytes()
    monkeypatch.setattr("sys.argv", ["microalpha", "synthetic-fixture", str(paths[0])])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert (paths[0] / "message.csv").read_bytes() == original



def test_research_json_report_is_reproducible_and_non_overwriting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = tmp_path / "toy"
    monkeypatch.setattr("sys.argv", ["microalpha", "synthetic-fixture", str(fixture)])
    main()
    capsys.readouterr()
    message = fixture / "message.csv"
    book = fixture / "book.csv"
    argv = [
        "microalpha", "research", str(message), str(book),
        "--levels", "1", "--horizon", "1", "--min-train", "20", "--test-size", "10",
        "--report-json",
    ]
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    for path in (first, second):
        monkeypatch.setattr("sys.argv", [*argv, str(path)])
        main()
    assert first.read_bytes() == second.read_bytes()
    report = json.loads(first.read_text())
    assert report["schema_version"] == 2
    assert report["metric_definitions"]["macro_f1_label_support"] == "observed_heldout_labels"
    assert report["input_sha256"]["message"] == hashlib.sha256(message.read_bytes()).hexdigest()
    assert report["input_sha256"]["orderbook"] == hashlib.sha256(book.read_bytes()).hexdigest()
    assert report["parameters"]["horizon"] == 1
    assert report["heldout"]["evaluated_rows"] == 47
    assert report["heldout"]["candidate_rows"] == 50
    pooled = report["pooled_heldout_accuracy"]
    assert pooled["evaluated_rows"] == 47
    assert pooled["majority_correct_rows"] == sum(
        fold["majority_correct_rows"] for fold in report["folds"]
    )
    assert pooled["model_correct_rows"] == sum(
        fold["model_correct_rows"] for fold in report["folds"]
    )
    assert pooled["majority_accuracy"] == pytest.approx(pooled["majority_correct_rows"] / 47)
    assert pooled["accuracy"] == pytest.approx(pooled["model_correct_rows"] / 47)
    assert pooled["majority_accuracy"] != pytest.approx(
        report["mean_metrics_equal_weight_folds"]["majority_accuracy"]
    )
    assert report["heldout"]["coverage"] == pytest.approx(0.94)
    assert len(report["folds"]) == 5
    for i, fold in enumerate(report["folds"]):
        train_end = 20 + 10 * i
        assert fold["train_start_row"] == 0
        assert fold["train_end_row_exclusive"] == train_end
        assert fold["test_start_row"] == train_end + 1
        assert fold["test_end_row_exclusive"] == train_end + 11
        assert fold["purge_rows"] == 1
        assert fold["train_candidate_rows"] == train_end
        assert fold["train_coverage"] == pytest.approx(fold["train_rows"] / train_end)
    variation = report["fold_metric_variation"]
    assert variation["fold_count"] == 5
    for name, values in variation["metrics"].items():
        observations = [fold[name] for fold in report["folds"]]
        assert values["minimum"] == min(observations)
        assert values["maximum"] == max(observations)
        assert values["population_std"] == pytest.approx(statistics.pstdev(observations))
    assert report["heldout"]["unseen_label_rows"] == 0
    assert all(fold["train_classes"] == 2 for fold in report["folds"])
    assert all(fold["test_classes"] == 2 for fold in report["folds"])
    assert all(fold["unseen_test_rows"] == 0 for fold in report["folds"])
    assert set(report["mean_metrics_equal_weight_folds"]) == {
        "accuracy", "majority_accuracy", "balanced_accuracy", "macro_f1",
        "majority_balanced_accuracy", "majority_macro_f1",
    }

    original = first.read_bytes()
    monkeypatch.setattr("sys.argv", [*argv, str(first)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert first.read_bytes() == original



def test_report_refuses_source_changes_during_research(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = tmp_path / "toy"
    monkeypatch.setattr("sys.argv", ["microalpha", "synthetic-fixture", str(fixture)])
    main()
    message, book = fixture / "message.csv", fixture / "book.csv"
    destination = tmp_path / "report.json"
    real_enrich = cli._enrich

    def mutate_after_enrich(message_path: Path, book_path: Path, levels: int):
        frame = real_enrich(message_path, book_path, levels)
        with message_path.open("a") as source:
            source.write("\n")
        return frame

    monkeypatch.setattr(cli, "_enrich", mutate_after_enrich)
    monkeypatch.setattr(
        "sys.argv",
        [
            "microalpha", "research", str(message), str(book),
            "--levels", "1", "--horizon", "1", "--min-train", "20", "--test-size", "10",
            "--report-json", str(destination),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert not destination.exists()



def test_single_fold_report_has_no_variability_estimate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = tmp_path / "toy"
    monkeypatch.setattr("sys.argv", ["microalpha", "synthetic-fixture", str(fixture)])
    main()
    capsys.readouterr()
    destination = tmp_path / "single.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "microalpha", "research", str(fixture / "message.csv"), str(fixture / "book.csv"),
            "--levels", "1", "--horizon", "1", "--min-train", "60", "--test-size", "10",
            "--report-json", str(destination),
        ],
    )
    main()
    assert "variability unavailable for one fold" in capsys.readouterr().out
    variation = json.loads(destination.read_text())["fold_metric_variation"]
    assert variation["fold_count"] == 1
    assert all(values["population_std"] is None for values in variation["metrics"].values())
