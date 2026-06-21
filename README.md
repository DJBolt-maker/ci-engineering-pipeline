# ⚙️ GitHub CI Engineering Pipeline

> **Automated parameter sweep pipeline for control algorithm validation — matrix testing, regression detection, heatmap artifacts, and AI-generated PR summaries.**

[![CI](https://github.com/DJBolt-maker/github-ci-engineering-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/DJBolt-maker/github-ci-engineering-pipeline/actions)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org)

---

## Overview

This project demonstrates how to build a **production engineering CI pipeline** that goes beyond just running unit tests. On every PR, it:

1. Runs a full **(Kp × Ki × Kd) parameter sweep** of a PID controller against a reference plant
2. Computes step-response metrics (rise time, settling time, overshoot, stability)
3. Compares against a **stored baseline** and flags regressions
4. Uploads **sweep CSV + heatmap plots** as CI artifacts
5. Writes an **AI-generated PR summary** to the GitHub Actions step summary
6. On `main`, automatically **commits an updated baseline**

---

## Architecture

```mermaid
flowchart TD
    A[Push / PR] --> B[Unit Tests\nPython 3.10/3.11/3.12 matrix]
    B --> C[Parameter Sweep Job\nKp × Ki × Kd combinations]
    C --> D[PID Simulation\nRK45-style Euler integration]
    D --> E[Metrics Engine\nRise · Settling · Overshoot · Stable]
    E --> F[Regression Checker\nvs. stored baseline.json]
    F --> G[Artifacts\nCSV + Heatmap PNG]
    F --> H[AI PR Summary\nOpenAI gpt-4o-mini]
    B & C --> I{main branch?}
    I -->|Yes| J[Update Baseline\nauto-commit]
```

---

## Quickstart

```bash
pip install -r requirements.txt

# Run the sweep locally
python run_sweep.py

# Save current results as baseline
python run_sweep.py --save-baseline --baseline baselines/baseline.json

# With AI PR summary (requires OPENAI_API_KEY)
export OPENAI_API_KEY="sk-..."
python run_sweep.py --llm-summary --pr-number 7
```

### Example CI output
```
Running sweep: 36 combinations...
No regressions detected (36 points vs baseline).
Sweep CSV saved to sweep_output/sweep_results.csv
Heatmap saved to sweep_output/sweep_heatmap.png
Sweep complete: 28/36 stable configs.
```

---

## Running Tests

```bash
pytest tests/ -v --cov=src/controls
```

---

## CI Pipeline Stages

| Job | Trigger | Description |
|---|---|---|
| `unit-tests` | Every push/PR | pytest across Python 3.10/3.11/3.12 |
| `parameter-sweep` | After unit tests | Full matrix sweep + regression check |
| `update-baseline` | Push to `main` only | Saves new baseline JSON, auto-commits |

---

## Project Structure

```
github-ci-engineering-pipeline/
├── src/
│   └── controls/
│       ├── __init__.py
│       ├── pid_algorithm.py  # PID simulation + metrics
│       ├── sweep.py          # Parameter sweep + regression
│       └── pr_summary.py     # AI PR comment generator
├── baselines/                # Auto-managed baseline JSON
├── tests/
│   └── test_pipeline.py
├── .github/workflows/ci.yml  # 3-job pipeline
├── run_sweep.py
└── requirements.txt
```

---

*Built by Dan ([@DJBolt-maker](https://github.com/DJBolt-maker)) — Senior Controls & Simulation Engineer. Available for consulting on Fiverr.*
