# MicroAlpha

**Leakage-aware market microstructure research from raw limit-order-book events to out-of-sample baselines.**

MicroAlpha is a research toolkit for studying whether information visible in a limit order book predicts short-horizon mid-price movement. It starts with LOBSTER-format message/order-book files, validates and normalizes the feed, builds strictly causal microstructure features, creates forward labels, and evaluates simple models with purged chronological walk-forward splits.

The goal is not to ship a retail trading bot. The goal is to make every research claim reproducible, leakage-aware, and increasingly difficult to preserve once spread, fees, latency, and fills are modeled.

## Current capabilities

- strict LOBSTER field, halt, quote-ordering, and occupancy validation
- canonical LOBSTER halt and unoccupied-depth handling
- midprice, spread, queue/depth imbalance, microprice displacement
- event-semantic signed liquidity flow and aggressor trade size
- top-of-book order-flow imbalance (OFI) with optional session resets
- event-horizon forward-return labels with contiguous session boundaries
- expanding walk-forward evaluation with non-overlapping test windows and label purge
- majority and regularized logistic-regression baselines
- CLI commands for inspection and baseline research
- unit tests, Ruff, mypy, coverage, package-build CI

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -e '.[dev]'
pytest
```

Inspect a LOBSTER pair:

```bash
microalpha inspect data/message.csv data/orderbook.csv --levels 10
```

Run a first chronological baseline study:

```bash
microalpha research data/message.csv data/orderbook.csv \
  --levels 10 \
  --horizon 100 \
  --min-train 100000 \
  --test-size 20000 \
  --neutral-bps 0.25
```

MicroAlpha does not bundle market data. LOBSTER data must be obtained separately and used under the provider's terms.

## Research contract

1. Features may use current and past information only.
2. Forward labels are built in a separate stage.
3. Multi-session inputs must use the same contiguous session identifier for stateful features and labels.
4. The purge between train and test must be at least the label horizon, and aggregated test windows must not overlap.
5. Hyperparameters are selected before the final held-out period is examined.
6. Predictive metrics and economic metrics are reported separately.
7. Any PnL result must state spread, fees, latency, queue/fill assumptions, and inventory constraints.
8. Negative findings remain part of the research record.

## Architecture

```text
LOBSTER message + order book
            |
            v
 strict schema / market-state validation
            |
            v
 causal feature engineering
            |
            +------> forward labels (separate stage)
            |
            v
 purged walk-forward folds
            |
            v
 naive + statistical/ML baselines
            |
            v
 execution simulator                 [next]
            |
            v
 C++20 event engine + Python API     [planned]
```

## Roadmap

- [x] hardened LOBSTER adapter
- [x] causal top-of-book/depth features
- [x] event-semantic flow features + OFI
- [x] horizon labels + purge enforcement
- [x] majority/logistic walk-forward baseline runner
- [x] unit tests + CI
- [ ] reproducible public LOBSTER sample study with figures
- [ ] confidence intervals and bootstrap stability analysis
- [ ] wall-clock horizon labels
- [ ] regime analysis: spread / volatility / liquidity
- [ ] discrete-event execution simulator
- [ ] C++20 order-book/event feature engine
- [ ] Python bindings + throughput benchmark

## License

Code is MIT licensed. Market data is not included and remains subject to the data provider's terms.


### Reproducible synthetic smoke study

No market data is needed to test the full CLI on an explicitly synthetic,
deterministic 80-row, one-level toy fixture. Use a new output directory:

```bash
microalpha synthetic-fixture data/raw/toy-smoke
microalpha inspect data/raw/toy-smoke/message.csv data/raw/toy-smoke/book.csv --levels 1
microalpha research data/raw/toy-smoke/message.csv data/raw/toy-smoke/book.csv --levels 1 --horizon 1 --min-train 20 --test-size 10
```

This fixture exercises loading, feature construction, chronological evaluation and
held-out coverage reporting, including deliberately excluded cross-trade events.
It is neither a realistic order-book simulator nor a predictive performance
benchmark. Do not interpret its scores as evidence of real-market performance.
The generator refuses to overwrite existing directories.


Add `--report-json toy-results.json` to the research command to save the
configuration, input SHA-256 fingerprints, dependency versions, fold metrics,
and held-out coverage in a machine-readable report. It refuses to overwrite
an existing file and checks whether input files changed during the run. The
same inputs and software environment produce the same report; it does not
include raw market data or absolute input paths.


Each fold also reports its distinct training and held-out class counts and the
number of held-out rows whose labels were absent from the corresponding
training set. Such rows remain in the score denominator; their count diagnoses
class-support changes that a fitted classifier cannot predict. These counts
are diagnostics, not additional accuracy metrics.


CLI and JSON reports show the observed minimum, maximum and population standard
deviation across the completed folds for each score. With one fold, dispersion
is unavailable (JSON uses null). These descriptive statistics are not
confidence intervals: successive walk-forward folds can be dependent, and
their test row counts may differ.


Training coverage is also recorded for each fold, based on candidate rows
before complete-case filtering. JSON reports include zero-based, half-open
candidate train/test row bounds and the actual purge row count. These offsets
refer to the original loaded row sequence, not to the filtered training or
test matrices, allowing chronology checks without exposing raw data.


The majority-class comparator now reports accuracy, balanced accuracy and
macro-F1 alongside the fitted model. Both macro-F1 scores average exactly
the classes present in each fold's held-out labels, including unseen labels
with zero true-positive recall. This uses one common evaluation support for
both classifiers; compared with earlier reports, macro-F1 may differ when
a prediction includes a class absent from the held-out labels.

JSON schema version 2 explicitly declares this macro-F1 label support.


For ordinary accuracy, reports also aggregate exact correct prediction counts
across evaluated held-out rows. This pooled accuracy weights each event
equally, unlike the explicitly equal-weight fold means, and can differ when
complete-case filtering leaves unequal fold sizes. Pooled metrics are not
reported for macro-F1 or balanced accuracy, which cannot be recovered by
simply weighting the corresponding fold averages.
