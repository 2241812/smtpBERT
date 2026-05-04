# CLAUDE.md — smtpBERT Project Context

> Claude reads this file at the start of every session. Keep it current.

## Project Overview

smtpBERT is an AI-powered SMTP phishing detection gateway that uses TinyBERT to classify URLs in incoming emails. It operates as a dual-service Docker container:

- **SMTP Gateway** (port 25) — Receives emails, extracts URLs, runs them through the classifier, and rejects emails containing malicious URLs
- **Dashboard** (port 8000) — Streamlit web UI for monitoring and viewing model results

## Tech Stack

| Layer | Technology |
|-------|-----------|
| SMTP | aiosmtpd 1.4.6 |
| ML Model | TinyBERT (huawei-noah/TinyBERT_General_4L_312D) via HuggingFace Transformers 4.41.2 |
| ML Framework | PyTorch 2.3.1, Datasets 2.20.0, Accelerate 0.31.0 |
| Web UI | Streamlit 1.35.0 |
| Process Mgmt | Supervisor |
| Database | SQLite (URL caching) |
| Container | Python 3.10-slim Docker |

## Architecture

```
Email → SMTP Gateway (port 25)
  → Extract URLs from email body
  → Check SQLite cache for known malicious URLs
  → If not cached, run through classifier (TinyBERT, LR, RF, or XGBoost)
  → Reject (550) if malicious, Accept (250) if safe
  → Cache newly detected malicious URLs
```

## Training Pipeline (Rich TUI + Streamlit Results)

Training runs via `python -m src.models.train_rich` in the terminal. Results are written to `logs/model_comparison/model_comparison.json` and displayed in the Streamlit dashboard.

## Directory Structure

```
smtpBERT/
├── src/
│   ├── app.py              # Streamlit dashboard (results viewer)
│   ├── gateway/
│   │   ├── gateway.py      # SMTP server entry point
│   │   ├── handler.py      # PhishingSMTPHandler
│   │   ├── detector.py      # PhishingDetector (loads models)
│   │   ├── config.py       # Gateway configuration
│   │   ├── database.py     # SQLite URL cache
│   │   └── alerts.py       # Email alerting
│   └── models/
│       ├── __init__.py     # Package exports
│       ├── config.py       # Training configuration
│       ├── model_loader.py # Unified model loader (TinyBERT, LR, RF, XGBoost)
│       ├── train_all.py    # Training orchestrator
│       ├── baseline_models.py  # Classical ML models (LR, RF, XGBoost)
│       ├── tinybert_trainer.py  # TinyBERT fine-tuning
│       ├── callbacks.py    # Training callbacks/progress
│       ├── data.py         # Data loading/tokenization
│       └── viz.py          # Visualization generation
├── data/
│   ├── train_data.csv      # Training dataset (url, label)
│   └── test_data.csv       # Test dataset
├── logs/
│   ├── training.log        # Training output
│   ├── training_progress.json  # Progress for polling
│   └── model_comparison/   # Results (model_comparison.json)
├── phishing_model/         # Trained TinyBERT model
├── models/                 # Trained baseline models (.pkl)
├── raw_sources/            # Source data
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── supervisord.conf
├── gateway_config.json
└── .streamlit/config.toml
```

## 4-Class Classification Labels

| Label | Class |
|-------|-------|
| 0 | Benign |
| 1 | Phishing |
| 2 | Malware |
| 3 | Defacement |

## Coding Standards

- **Python**: Type hints on all function signatures
- **Error handling**: Never silently catch exceptions; always log with `logger.error()`
- **Imports**: Standard library first, then third-party, then local
- **Naming**: snake_case for functions/variables, PascalCase for classes
- **Docstrings**: Add docstrings to all public functions and classes
- **Environment vars**: Use `os.environ.get()` with sensible defaults

## Common Commands

```bash
# Run training (Rich TUI in terminal)
python -m src.models.train_rich

# Run Streamlit dashboard (results viewer)
streamlit run src/app.py

# Run SMTP gateway
python -m src.gateway.gateway

# Build Docker
docker-compose up --build
```

## Workflow: Explore → Plan → Code → Commit

1. **Explore**: Read relevant files first, understand context
2. **Plan**: Describe approach with potential issues before coding
3. **Code**: Implement with tests
4. **Commit**: Only when user explicitly requests