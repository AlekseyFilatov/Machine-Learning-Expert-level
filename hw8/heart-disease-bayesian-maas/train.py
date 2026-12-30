"""Обучение байесовского sklearn.Pipeline в монадическом стиле (Result / Railway-Oriented)."""

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import optuna
import pandas as pd
import skops.io as sio
from sklearn.metrics import brier_score_loss, make_scorer, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from transformers import BayesianLogisticRegression, HeartDiseaseFeatureTransformer

optuna.logging.set_verbosity(optuna.logging.WARNING)

FEATURE_COLUMNS: list[str] = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

T = TypeVar("T")
U = TypeVar("U")
E = TypeVar("E")


# ==============================================================================
# 1. Монада Result (Ok / Err) для композиции шагов пайплайна без исключений
# ==============================================================================
@dataclass(frozen=True)
class Ok[T]:
    value: T

    def bind[U, E](self, func: Callable[[T], "Result[U, E]"]) -> "Result[U, E]":
        return func(self.value)

    def map[U](self, func: Callable[[T], U]) -> "Result[U, Any]":
        return Ok(func(self.value))


@dataclass(frozen=True)
class Err[E]:
    error: E

    def bind[T, U](self, func: Callable[[T], "Result[U, E]"]) -> "Result[U, E]":
        return Err(self.error)

    def map[T, U](self, func: Callable[[T], U]) -> "Result[U, E]":
        return Err(self.error)


type Result[T, E] = Ok[T] | Err[E]


# ==============================================================================
# 2. Иммутабельные контексты состояния между шагами конвейера
# ==============================================================================
@dataclass(frozen=True)
class TrainConfig:
    data_path: str = "data/processed/heart_clean.parquet"
    artifact_path: str = "artifacts/model_pipeline.skops"
    clinical_threshold: float = 0.35
    n_trials: int = 15
    min_roc_auc: float = 0.80
    max_brier_score: float = 0.18
    min_clinical_recall: float = 0.85


@dataclass(frozen=True)
class DatasetSplit:
    config: TrainConfig
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


@dataclass(frozen=True)
class TunedSplit:
    split: DatasetSplit
    best_params: dict[str, float]


@dataclass(frozen=True)
class TrainedArtifact:
    split: DatasetSplit
    pipeline: Pipeline
    metrics: dict[str, float]


# ==============================================================================
# 3. Чистые шаги обучения, каждый из которых возвращает Result[..., list[str]]
# ==============================================================================
def load_and_split_data(config: TrainConfig) -> Result[DatasetSplit, list[str]]:
    path = Path(config.data_path)
    if not path.exists():
        return Err([f"Файл датасета не найден: {config.data_path}. Сначала выполните make prepare."])

    try:
        df = pd.read_parquet(path)
        missing_cols = set(FEATURE_COLUMNS + ["target"]) - set(df.columns)
        if missing_cols:
            return Err([f"В датасете отсутствуют колонки: {sorted(missing_cols)}"])

        X = df[FEATURE_COLUMNS]
        y = df["target"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        return Ok(
            DatasetSplit(
                config=config,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
            )
        )
    except Exception as exc:
        return Err([f"Ошибка чтения или разбиения датасета: {exc}"])


def tune_hyperparameters(split: DatasetSplit) -> Result[TunedSplit, list[str]]:
    try:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        def objective(trial: optuna.Trial) -> float:
            smoothing = trial.suggest_float("smoothing", 1.0, 30.0, log=True)
            prior_sigma = trial.suggest_float("prior_sigma", 0.1, 3.0, log=True)

            pipe = Pipeline(
                steps=[
                    ("features", HeartDiseaseFeatureTransformer(smoothing=smoothing)),
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        BayesianLogisticRegression(prior_sigma=prior_sigma, method="vi", draws=500),
                    ),
                ]
            )
            roc_auc_binary = make_scorer(
                lambda y_true, y_proba: roc_auc_score(y_true, y_proba[:, 1]),
                response_method="predict_proba",
            )
            scores = cross_val_score(pipe, split.X_train, split.y_train, cv=cv, scoring=roc_auc_binary)
            return float(scores.mean())

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
        )
        study.optimize(objective, n_trials=split.config.n_trials)
        print(f"[Optuna TPE] Best CV ROC-AUC={study.best_value:.4f} | Params={study.best_params}")
        return Ok(TunedSplit(split=split, best_params=study.best_params))
    except Exception as exc:
        return Err([f"Ошибка байесовской оптимизации Optuna: {exc}"])


def fit_and_evaluate(tuned: TunedSplit) -> Result[TrainedArtifact, list[str]]:
    try:
        split = tuned.split
        pipeline = Pipeline(
            steps=[
                (
                    "features",
                    HeartDiseaseFeatureTransformer(smoothing=tuned.best_params["smoothing"]),
                ),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    BayesianLogisticRegression(
                        prior_sigma=tuned.best_params["prior_sigma"],
                        method="mcmc",
                        draws=1000,
                    ),
                ),
            ]
        )
        pipeline.fit(split.X_train, split.y_train)

        proba = pipeline.predict_proba(split.X_test)[:, 1]
        if np.isnan(proba).any() or np.isinf(proba).any():
            return Err(["Критический сбой инференса: обнаружены NaN или Inf в вероятностях."])

        preds_clinical = (proba >= split.config.clinical_threshold).astype(int)
        metrics = {
            "roc_auc": float(roc_auc_score(split.y_test, proba)),
            "brier_score": float(brier_score_loss(split.y_test, proba)),
            "clinical_recall": float(recall_score(split.y_test, preds_clinical)),
        }
        return Ok(TrainedArtifact(split=split, pipeline=pipeline, metrics=metrics))
    except Exception as exc:
        return Err([f"Ошибка обучения MCMC-пайплайна: {exc}"])


def validate_quality_gates(trained: TrainedArtifact) -> Result[TrainedArtifact, list[str]]:
    """Накапливает все нарушения Quality Gates вместо падения на первой ошибке."""
    cfg = trained.split.config
    m = trained.metrics
    errors: list[str] = []

    if m["roc_auc"] < cfg.min_roc_auc:
        errors.append(f"ROC-AUC ({m['roc_auc']:.4f}) ниже порога {cfg.min_roc_auc:.2f}")
    if m["brier_score"] > cfg.max_brier_score:
        errors.append(f"Brier Score ({m['brier_score']:.4f}) выше порога {cfg.max_brier_score:.2f}")
    if m["clinical_recall"] < cfg.min_clinical_recall:
        errors.append(f"Clinical Recall ({m['clinical_recall']:.4f}) ниже порога {cfg.min_clinical_recall:.2f}")

    if errors:
        return Err(errors)
    return Ok(trained)


def save_artifact(trained: TrainedArtifact) -> Result[str, list[str]]:
    try:
        out_path = Path(trained.split.config.artifact_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sio.dump(trained.pipeline, out_path)
        m = trained.metrics
        summary = (
            f"[OK] Pipeline сохранен в {out_path} | "
            f"ROC-AUC={m['roc_auc']:.4f}, Recall={m['clinical_recall']:.4f}, Brier={m['brier_score']:.4f}"
        )
        return Ok(summary)
    except Exception as exc:
        return Err([f"Ошибка сериализации артефакта в skops: {exc}"])


# ==============================================================================
# 4. Точка входа: сборка монадической цепочки
# ==============================================================================
def run_training_pipeline(config: TrainConfig | None = None) -> Result[str, list[str]]:
    active_config = config or TrainConfig()
    return (
        load_and_split_data(active_config)
        .bind(tune_hyperparameters)
        .bind(fit_and_evaluate)
        .bind(validate_quality_gates)
        .bind(save_artifact)
    )


if __name__ == "__main__":
    result = run_training_pipeline()
    match result:
        case Ok(message):
            print(message)
            sys.exit(0)
        case Err(errors):
            print("❌ Сборка модели остановлена из-за ошибок:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            sys.exit(1)
