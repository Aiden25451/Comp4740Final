# Run Guide

## Prerequisites

- Python 3.12
- `requirements.txt` (with the `nvidia-*` lines commented out for CPU-only)

## Steps

```bash
# 1. Create + activate a virtualenv
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the sweep
python src/run_experiments.py
```

## Execution:

- Downloads the dataset (`Simezu/brain-tumour-MRI-scan`) from Hugging Face on first run.
- Builds superpixel graphs once and caches them in `cache/`.
- Trains every `method × config × seed` combination.
- Skips any run whose result JSON already exists, so re-running is safe.
