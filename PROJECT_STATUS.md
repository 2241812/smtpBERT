# smtpBERT Project Status - May 2026

## What We Fixed

### 1. Training Speed (30x faster)
- **Problem**: Training took 10+ hours on RTX 3070, used full 520K dataset
- **Solution**:
  - Added stratified sampling (50K samples instead of 520K)
  - Increased batch size from 64 to 128
  - Set NUM_WORKERS=0 (fixes Windows multiprocessing issue)
- **Result**: ~2 minutes per epoch instead of 10+ hours

### 2. GPU Setup
- **Problem**: PyTorch installed without CUDA support
- **Solution**: Created new venv on D:\Python\torch-venv with CUDA-enabled PyTorch
- **Verified**: GPU detected (RTX 3070 8GB)

### 3. Code Cleanup
- Deleted `callback_server.py` (dead code)
- Deleted `train_rich.py` (duplicate of train_unified.py)
- Fixed duplicate `_update_progress` in baseline_models.py
- Fixed 4x4 confusion matrix (was 2x2)
- Fixed MAX_seq_LENGTH → MAX_SEQ_LENGTH naming
- Removed unused callback imports from train_unified.py
- Rewrote bloated requirements.txt

## Current Architecture

### Training Pipeline
```
python -m src.models.train_unified
    ├── Interactive TUI (questionary prompts)
    ├── Launches Streamlit dashboard (port 8501)
    └── Trains models:
            ├── Baseline: LR, RF, XGBoost (sklearn)
            └── TinyBERT: Fine-tuning on GPU (50K samples, batch 128)
```

### Dashboard (2 tabs)
```
http://localhost:8501
├── Model Benchmarks - Shows results from logs/model_comparison/
└── URL Tester - Test URLs against all models
```

### SMTP Gateway
```
python -m src.gateway.gateway
    └── Listens on port 25
        └── handler.py extracts URLs, runs prediction, accept/reject
```

## How to Run

### Training with GPU
```bash
# Activate GPU venv
D:\Python\torch-venv\Scripts\activate

# Run training (TUI + Dashboard)
python -m src.models.train_unified
```

### Dashboard Only
```bash
D:\Python\torch-venv\Scripts\streamlit run src/app.py
```

## Config (src/models/config.py)
```python
NUM_EPOCHS = 2
BATCH_SIZE = 128          # Increased from 64
MAX_TRAIN_SAMPLES = 50000  # NEW: Stratified sampling
MAX_SEQ_LENGTH = 128
FP16 = True                # Mixed precision on GPU
NUM_WORKERS = 0            # Windows fix
LEARNING_RATE = 2e-5
```

## Results
- **Training time**: ~2 minutes per epoch (was 10+ hours)
- **Current accuracy**: 86.5% (1 epoch, 50K samples)
- **Expected**: 88-92% with 2 epochs

## Project Files
| File | Purpose |
|------|---------|
| `src/models/train_unified.py` | Main launcher (TUI) |
| `src/models/tinybert_trainer.py` | TinyBERT training |
| `src/models/baseline_models.py` | LR/RF/XGBoost |
| `src/models/model_loader.py` | Unified inference |
| `src/models/config.py` | Hyperparameters |
| `src/gateway/handler.py` | Email processing |
| `src/app.py` | Streamlit dashboard |
| `src/models/callbacks.py` | Progress tracking |

## Dependencies (D:\Python\torch-venv)
- torch 2.7.1+cu118 (GPU)
- transformers 4.41.2
- datasets 2.20.0
- scikit-learn 1.3.0
- xgboost, pandas, matplotlib
- streamlit 1.35.0
- rich, questionary

## Process Upgrades Implemented (May 2026)

### Reproducibility and Environment
- Added fully pinned dependencies in `requirements.txt` and `requirements.lock.txt`
- Updated `Dockerfile` to install from lock file and support configurable Torch index via `TORCH_INDEX_URL`
- Added `docker-compose.gpu.yml` for GPU-oriented container builds

### Experiment Tracking and Quality Gates
- Added experiment run tracking (`src/models/experiment_tracking.py`) with per-run metadata/artifacts
- Added quality gate utilities (`src/models/quality_gates.py`) and integrated malicious-class recall gates
- Integrated fixed evaluation split generation/reuse (`src/models/evaluation.py`)
- TinyBERT and baseline pipelines now write quality-gate-aware outputs

### Thresholding, Replay, and Monitoring
- Added threshold tuning utility: `python -m src.models.threshold_tuner --model tinybert --apply`
- Added replay evaluator: `python -m src.models.replay_evaluator`
- Added gateway metrics tracker (`src/gateway/monitoring.py`) writing to `logs/gateway_metrics.json`
- Gateway now uses threshold-aware blocking policy with class thresholds in `gateway_config.json`

### CI and Release Flow
- Added smoke CI workflow: `.github/workflows/ci.yml` (runs `unittest` tests)
- Added release promotion/rollback utility: `python -m src.models.release_manager ...`
- Added lightweight process tests in `tests/`
