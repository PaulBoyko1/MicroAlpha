from pathlib import Path

import pytest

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
