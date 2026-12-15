# AURA — Auditable User-Readable Agents

**An explainable, auditable paper-trading research application built with Python and Streamlit.**

AURA reviews historical stock prices using a transparent 20-day/50-day Simple Moving Average (SMA) crossover strategy. Every saved decision preserves its original price history, calculations, explanation, independent safety result, strategy version, and simulated order status in SQLite.

> **Research and demonstration only.** AURA uses historical data and simulated trades. It does not connect to a broker, submit real orders, or use live market data.

## Dashboard Preview

### Overview
![AURA Overview](docs/screenshots/overview.png)

### Market Charts
![Market Charts](docs/screenshots/market-charts.png)

### Decision Explanations
![Decision Explanations](docs/screenshots/decision-explanations.png)

### Safety Center
![Safety Center](docs/screenshots/safety-center.png)

### Evidence Explorer
![Evidence Explorer](docs/screenshots/evidence-explorer.png)

### Historical Replay
![Historical Replay](docs/screenshots/historical-replay.png)

### Evaluation
![Evaluation](docs/screenshots/evaluation.png)

## Architecture

AURA follows a transparent decision and evidence pipeline:

```mermaid
flowchart TD
    A["Historical OHLCV CSV"] --> B["Data Validation & Processing"]
    B --> C["SMA 20 / SMA 50 Strategy"]
    C --> D["BUY / SELL / HOLD Signal"]
    D --> E["Independent Safety Gate"]
    E --> F{"Order Allowed?"}
    F -->|BUY / SELL allowed| G["Simulated Paper Execution"]
    F -->|Blocked or HOLD| H["Record Decision / No Order"]
    G --> I["SQLite Decision & Position Records"]
    H --> I
    I --> J["Evidence Explorer & JSON Export"]
    I --> K["Historical Replay"]
    I --> L["Evaluation Dashboard"]
```

## Key Features

- **Explainable strategy:** Generates BUY, SELL, or HOLD signals using SMA crossover calculations.
- **Independent safety gate:** Checks order value, projected position exposure, available holdings, and input limits.
- **Execution cost modelling:** Supports configurable slippage and execution fees in simulated paper trades.
- **Position accounting:** Tracks paper holdings, cost basis, average cost, market value, and unrealized P&L.
- **Auditable evidence:** Saves original inputs, price history, source hash, calculations, explanation, safety result, and simulated order details.
- **JSON evidence export:** Downloads a read-only evidence bundle for an individual saved decision.
- **Historical replay:** Reconstructs decisions from saved inputs and reports differences or missing evidence.
- **Evaluation:** Measures evidence completeness, replay agreement, safety-test accuracy, and local evidence-write preparation time.

## How the Strategy Works

AURA calculates 20-day and 50-day simple moving averages using closing prices.

- **BUY:** The 20-day SMA crosses from at-or-below to above the 50-day SMA.
- **SELL:** The 20-day SMA crosses from at-or-above to below the 50-day SMA.
- **HOLD:** Neither crossover condition occurs.

A current and prior 50-day average require at least 51 observations through the selected date.

The independent safety gate can block a BUY or SELL without changing the strategy's original signal. Only allowed simulated BUY/SELL decisions update local paper positions. HOLD never creates an order.

## Evaluation Results

The following results were displayed by the AURA Evaluation dashboard during the recorded evaluation run.

| Measurement | Result |
|---|---:|
| Evidence completeness | 100.0% |
| Replay accuracy | 100.0% |
| Safety-test accuracy | 100.0% |
| Mean evidence-write preparation | 27.932 ms |
| Required evidence fields | 24/24 |
| Recorded replay attempts | 4 |
| Saved safety scenario outcomes | 40 |

**Metric interpretation:**

- Evidence completeness measures required evidence fields present in saved decisions.
- Replay accuracy measures the fraction of recorded replay attempts where every comparison matches.
- Safety-test accuracy compares actual safety-gate outcomes against expected scenario results.
- Evidence-write preparation measures local serialization, safety evaluation, and SQLite insert preparation. It is not broker, network, or end-to-end trading latency.

These are recorded evaluation results, not a claim of universal strategy accuracy or future trading performance.

## Automated Tests

The project's automated test suite was run successfully:

```text
55 passed in 2.79s
```

Run the tests yourself:

```bash
uv run python -m pytest -q
```

## Technology Stack

- **Python 3.12+** â€” application and strategy logic
- **Streamlit** â€” interactive dashboard
- **Pandas & NumPy** â€” historical data processing and calculations
- **Plotly** â€” market charts
- **SQLite** â€” persistent decision, evidence, and paper-position records
- **Pytest** â€” automated testing
- **uv** â€” Python dependency and environment management

## Run AURA Locally

### Prerequisites

- Python 3.12 or later
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

### 1. Clone the repository

```bash
git clone https://github.com/code-bhumikagupta/AURA.git
cd AURA
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Start the application

```bash
uv run streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

The SQLite database is created at `data/aura.sqlite3` on first use. Set `AURA_DB_PATH` to use a different local database path.

### 4. Run automated tests

```bash
uv run python -m pytest -q
```

## Try the Sample Data

The sidebar starts with:

`data/SAMPLE_SYNTHETIC_DEMO_NOT_LIVE.csv`

This is generated synthetic demonstration data, not real or live stock prices.

To use your own historical data, select **Upload CSV** in the sidebar.

Required CSV headers:

- `Date`
- `Close`

Optional headers:

- `Symbol` or `Ticker`
- `Volume`

Dates must be unique per symbol and closing prices must be positive. Uploaded files are limited to 10 MB. A missing symbol column is labeled `SAMPLE`.

Regenerate the synthetic demo file:

```bash
uv run python scripts/generate_sample_data.py
```

## Dashboard Pages

| Page | Purpose |
|---|---|
| Overview | Latest signals, paper positions, and saved decisions |
| Market Charts | Closing prices, SMA 20/SMA 50, and optional volume |
| Decision Explanations | Inspect calculations, run the safety gate, and save evidence |
| Safety Center | Review paper positions, gate decisions, and safety scenarios |
| Evidence Explorer | Inspect saved evidence and download JSON bundles |
| Historical Replay | Reconstruct saved decisions and compare results |
| Evaluation | Measure evidence, replay, and safety-test outcomes |

## JSON Decision Evidence

In **Evidence Explorer**, select a saved decision and choose **Download JSON Evidence**.

The exported `aura_decision_<decision_id>.json` is a read-only snapshot containing the saved database row, original inputs and price history, source hash, strategy version, calculations, explanation, safety result, simulated order, and replay attempts already recorded in SQLite.

Exporting does not silently run a new replay. Missing or unparseable evidence is marked unavailable with a reason rather than being replaced with invented values.

## Project Scope

AURA is designed to demonstrate explainable decision-making, independent safety controls, reproducible historical analysis, and auditable paper-trading records.

It is not financial advice, a live trading platform, or a prediction of future market performance.

## Author

**Bhumika Gupta**

GitHub: https://github.com/code-bhumikagupta
Repository: https://github.com/code-bhumikagupta/AURA
