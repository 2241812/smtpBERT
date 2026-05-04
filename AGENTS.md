# smtpBERT — AI-Powered SMTP Phishing Detection Gateway

> This file configures opencode behavior for this project.

## Project Overview

smtpBERT is a dual-service Docker container that uses TinyBERT to classify URLs in incoming emails:
- **SMTP Gateway** (port 25) — Receives emails, extracts URLs, classifies them, rejects malicious ones
- **Dashboard** (port 8000) — Streamlit web UI for viewing model results and testing URLs

## Tech Stack

| Layer | Technology |
|-------|-----------|
| SMTP | aiosmtpd 1.4.6 |
| ML Model | TinyBERT (huawei-noah/TinyBERT_General_4L_312D) via Transformers 4.41.2 |
| ML Framework | PyTorch 2.3.1, Datasets 2.20.0, Accelerate 0.31.0 |
| Web UI | Streamlit 1.35.0 |
| Process Mgmt | Supervisor |
| Database | SQLite (URL caching) |
| Container | Python 3.10-slim Docker |

## 4-Class Classification

| Label | Class |
|-------|-------|
| 0 | Benign |
| 1 | Phishing |
| 2 | Malware |
| 3 | Defacement |

## Directory Structure

```
smtpBERT/
├── src/
│   ├── app.py                 # Streamlit dashboard (2 tabs: Benchmarks + URL Tester)
│   ├── gateway/
│   │   ├── gateway.py         # SMTP server entry point
│   │   ├── handler.py         # SMTP email handler + URL extraction
│   │   ├── detector.py        # PhishingDetector (model inference)
│   │   ├── config.py          # Gateway config (SMTP, alerts, thresholds)
│   │   ├── database.py        # SQLite URL cache
│   │   └── alerts.py          # Email alert sender (Mailgun)
│   └── models/
│       ├── config.py          # Training configuration (hyperparams, paths)
│       ├── data.py            # Data loading + tokenization
│       ├── model_loader.py     # Unified inference (TinyBERT, LR, RF, XGBoost)
│       ├── baseline_models.py  # Classical ML training (LR, RF, XGBoost)
│       ├── tinybert_trainer.py # TinyBERT fine-tuning
│       ├── train_unified.py    # Unified launcher (TUI + Dashboard)
│       ├── callback_server.py  # Flask SSE server for live training updates
│       ├── process_kaggle_data.py  # Data preprocessing
│       ├── callbacks.py        # TrainingMonitor + ProgressCallback
│       ├── viz.py              # Matplotlib visualizations
│       └── train_all.py         # Simple training orchestrator (no TUI)
├── data/                      # Training/test CSVs
├── logs/                      # Runtime logs + model comparison results
├── phishing_model/           # Trained TinyBERT model
├── models/                   # Trained classical ML models (pkl)
├── raw_sources/              # Original Kaggle data
├── requirements.txt
├── Dockerfile
├── supervisord.conf
└── docker-compose.yml
```
```

## Coding Standards

- **Python**: Type hints on all function signatures
- **Docstrings**: Google-style on all public functions/classes
- **Imports**: Standard library → third-party → local (alphabetical within groups)
- **Error handling**: Log with `logger.error()` — never silence exceptions
- **Naming**: `snake_case` for functions/variables, `PascalCase` for classes
- **Max line length**: 120 characters
- **Environment vars**: `os.environ.get()` with defaults

## Workflow

Follow **Explore → Plan → Code → Commit**:
1. Read relevant files first
2. Describe approach before coding
3. Implement with tests
4. Only commit when explicitly asked

## Training Pipeline

Unified launcher with interactive TUI + live dashboard:
```bash
python -m src.models.train_unified
```

This starts:
1. **Interactive TUI** (terminal) — Select models, see progress bars, real-time logs
2. **Callback server** (port 8502) — Receives push updates from training
3. **Streamlit dashboard** (port 8501) — Receives real-time updates via SSE callbacks

Results are displayed in Streamlit dashboard after training completes.

## Common Commands

```bash
# Unified launch: TUI + Dashboard together
python -m src.models.train_unified

# Or run TinyBERT only (no dashboard):
python -m src.models.tinybert_trainer

# Run SMTP gateway
python -m src.gateway.gateway

# Docker
docker-compose up --build
```

## Available Subagents

Use `@agent-name` to invoke specialized agents:
- `@smtp-security-reviewer` — Security audit of email processing code
- `@ml-pipeline-specialist` — Model training and optimization
- `@infrastructure-devops` — Docker and deployment configuration