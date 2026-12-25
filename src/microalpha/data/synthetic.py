"""Deterministic toy CSV fixtures; not a market simulator or validation dataset."""

from __future__ import annotations

import csv
from pathlib import Path


def write_synthetic_fixture(directory: Path) -> None:
    """Create a new directory containing 80 row-aligned, one-level toy records."""
    directory.mkdir(parents=True, exist_ok=False)
    with (
        (directory / "message.csv").open("x", newline="", encoding="utf-8") as message,
        (directory / "book.csv").open("x", newline="", encoding="utf-8") as book,
    ):
        messages = csv.writer(message, lineterminator="\n")
        books = csv.writer(book, lineterminator="\n")
        for i in range(80):
            bid = 1_000_000 + (i % 4) * 100
            ask = bid + 200
            direction = 1 if i % 2 == 0 else -1
            size = 10 + i % 5
            # Cross-trade rows exercise complete-case filtering.
            event = 6 if i % 17 == 0 else 1
            price = bid if direction == 1 else ask
            messages.writerow([f"{34200 + i / 10:.1f}", event, i + 1, size, price, direction])
            books.writerow([ask, 100 + i % 7, bid, 120 + i % 11])
