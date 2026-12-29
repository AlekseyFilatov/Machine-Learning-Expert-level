"""Слой (Service / Inference): инкапсуляция загрузки артефакта и клинической логики."""

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import skops.io as sio
from prometheus_client import Counter, Histogram
from sklearn.pipeline import Pipeline

from transformers import BayesianLogisticRegression
from validation import BatchPredictionResponse, ClinicalPredictionResponse

logger = logging.getLogger("heart_disease_service")

# Кастомные ML-метрики для Prometheus / Grafana
PREDICTIONS_COUNTER = Counter(
    "heart_disease_predictions_total",
    "Количество выполненных прогнозов с разбивкой по группам риска",
    labelnames=["risk_category", "target"],
)
UNCERTAINTY_HISTOGRAM = Histogram(
    "heart_disease_epistemic_uncertainty",
    "Распределение эпистемической неопределенности (СКО MCMC-сэмплов)",
    buckets=(0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50),
)
DATA_QUALITY_ALERTS = Counter(
    "heart_disease_data_quality_alerts_total",
    "Счетчик аномальных входных показателей (нулевое давление/холестерин)",
    labelnames=["field"],
)


@dataclass(frozen=True)
class PredictorConfig:
    """Конфигурация порогов принятия решений и правил мониторинга."""

    decision_threshold: float = 0.35
    low_risk_upper_bound: float = 0.25
    high_risk_lower_bound: float = 0.60
    uncertainty_alert_threshold: float = 0.20
    zero_alert_columns: tuple[str, ...] = ("trestbps", "chol")
    trusted_types: tuple[str, ...] = field(
        default=(
            "transformers.HeartDiseaseFeatureTransformer",
            "transformers.BayesianLogisticRegression",
        )
    )

    @classmethod
    def from_env(cls) -> "PredictorConfig":
        return cls(
            decision_threshold=float(os.getenv("DECISION_THRESHOLD", "0.35")),
            low_risk_upper_bound=float(os.getenv("LOW_RISK_UPPER_BOUND", "0.25")),
            high_risk_lower_bound=float(os.getenv("HIGH_RISK_LOWER_BOUND", "0.60")),
            uncertainty_alert_threshold=float(os.getenv("UNCERTAINTY_ALERT_THRESHOLD", "0.20")),
        )


class HeartDiseasePredictor:
    def __init__(self, pipeline: Pipeline, config: PredictorConfig | None = None) -> None:
        self.pipeline = pipeline
        self.config = config or PredictorConfig()

    @classmethod
    def from_skops(
        cls,
        model_path: str,
        config: PredictorConfig | None = None,
    ) -> "HeartDiseasePredictor":
        active_config = config or PredictorConfig()
        untrusted = sio.get_untrusted_types(file=model_path)
        allowed_types = list(set(active_config.trusted_types) | set(untrusted))
        pipeline = sio.load(model_path, trusted=allowed_types)
        return cls(pipeline=pipeline, config=active_config)

    def _classify_risk(self, probability: float) -> str:
        if probability < self.config.low_risk_upper_bound:
            return "LOW"
        if probability < self.config.high_risk_lower_bound:
            return "MODERATE"
        return "HIGH"

    def _check_input_quality(self, features: dict[str, Any]) -> None:
        zero_fields = [col for col in self.config.zero_alert_columns if float(features.get(col, 1.0)) == 0.0]
        if zero_fields:
            for field_name in zero_fields:
                DATA_QUALITY_ALERTS.labels(field=field_name).inc()
            logger.warning(
                json.dumps(
                    {
                        "event": "data_quality_alert",
                        "reason": "zero_physiological_values",
                        "fields": zero_fields,
                    },
                    ensure_ascii=False,
                )
            )

    def _check_uncertainty(self, probability: float, std: float, credible_interval: list[float]) -> None:
        if std > self.config.uncertainty_alert_threshold:
            logger.warning(
                json.dumps(
                    {
                        "event": "high_epistemic_uncertainty",
                        "posterior_probability": probability,
                        "uncertainty_std": std,
                        "credible_interval_95": credible_interval,
                    },
                    ensure_ascii=False,
                )
            )

    def predict_batch(self, batch_features: list[dict[str, Any]]) -> BatchPredictionResponse:
        for item in batch_features:
            self._check_input_quality(item)

        input_df = pd.DataFrame(batch_features)
        X_processed = self.pipeline[:-1].transform(input_df)

        bayesian_clf: BayesianLogisticRegression = self.pipeline.named_steps["classifier"]
        batch_stats = bayesian_clf.predict_with_uncertainty(X_processed)

        predictions: list[ClinicalPredictionResponse] = []
        high_risk_count = 0

        for stats in batch_stats:
            prob = stats["posterior_probability"]
            std = stats["uncertainty_std"]
            ci_95 = stats["credible_interval_95"]

            self._check_uncertainty(probability=prob, std=std, credible_interval=ci_95)

            target = int(prob >= self.config.decision_threshold)
            risk_category = self._classify_risk(prob)
            if risk_category == "HIGH":
                high_risk_count += 1

            PREDICTIONS_COUNTER.labels(risk_category=risk_category, target=str(target)).inc()
            UNCERTAINTY_HISTOGRAM.observe(std)

            predictions.append(
                ClinicalPredictionResponse(
                    target=target,
                    posterior_probability=prob,
                    uncertainty_std=std,
                    credible_interval_95=ci_95,
                    decision_threshold=self.config.decision_threshold,
                    risk_category=risk_category,
                )
            )

        return BatchPredictionResponse(
            predictions=predictions,
            total_processed=len(predictions),
            high_risk_count=high_risk_count,
        )

    def predict(self, features: dict[str, Any]) -> ClinicalPredictionResponse:
        return self.predict_batch([features]).predictions[0]
