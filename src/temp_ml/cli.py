from __future__ import annotations

import json
from pathlib import Path

import joblib
import optuna
import pandas as pd
import typer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
from lightgbm import early_stopping, log_evaluation

from .config import settings
from .logger import get_logger

app = typer.Typer(help='AutoML with Optuna for breast cancer dataset')
logger = get_logger(__name__)

def _load_data():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=list(data.feature_names))
    y = pd.Series(data.target, name='target')
    return X, y

def objective(trial: optuna.Trial, X_train, X_valid, y_train, y_valid) -> float:
    model_type = trial.suggest_categorical('model_type', ['random_forest', 'lgbm'])
    if model_type == 'random_forest':
        n_estimators = trial.suggest_int('n_estimators', 100, 500)
        max_depth = trial.suggest_int('max_depth', 3, 20)
        model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            random_state=42, n_jobs=-1)
        pipe = Pipeline([('scaler', StandardScaler()), ('model', model)])
        pipe.fit(X_train, y_train)
    else:
        num_leaves = trial.suggest_int('num_leaves', 15, 63)
        learning_rate = trial.suggest_float('learning_rate', 1e-3, 0.3, log=True)
        n_estimators = trial.suggest_int('n_estimators', 50, 400)
        model = lgb.LGBMClassifier(
            objective='binary', num_leaves=num_leaves,
            learning_rate=learning_rate, n_estimators=n_estimators,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1, verbosity=-1)
        pipe = Pipeline([('scaler', StandardScaler()), ('model', model)])
        pipe.fit(
            X_train, y_train,
            model__eval_set=[(X_valid, y_valid)],
            model__callbacks=[early_stopping(50, verbose=False), log_evaluation(0)],
        )
    preds = pipe.predict(X_valid)
    return accuracy_score(y_valid, preds)

@app.command()
def train(n_trials: int = 25, out_dir: Path = Path('artifacts')):
    X, y = _load_data()
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=settings.train.test_size,
        random_state=settings.train.random_state,
        stratify=y)
    study = optuna.create_study(direction='maximize', pruner=optuna.pruners.MedianPruner(n_startup_trials=5))
    study.optimize(lambda t: objective(t, X_train, X_valid, y_train, y_valid), n_trials=n_trials)
    logger.info('Best trial: %s', study.best_trial.params)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'best_params.json').write_text(json.dumps(study.best_trial.params, indent=2))
    joblib.dump(study.best_trial, out_dir / 'study.pkl')
    logger.info('Artifacts saved to %s', out_dir)

@app.command()
def evaluate(model_path: Path = Path('artifacts/model.joblib')):
    X, y = _load_data()
    clf = joblib.load(model_path)
    preds = clf.predict(X)
    print(classification_report(y, preds))
