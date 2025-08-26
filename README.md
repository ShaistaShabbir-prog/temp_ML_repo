# temp_ML_repo

## Overview
This is a template ML repo with Optuna + LightGBM CLI.

## Structure
```
src/temp_ml/
  __main__.py   # Entrypoint
  cli.py        # CLI commands
  config.py     # Config with pydantic-settings
  logger.py     # Simple logger
tests/          # Pytest tests
docs/           # Documentation
configs/        # Config files
```

## Usage
```bash
python -m temp_ml train --n-trials 10
python -m temp_ml evaluate
```
