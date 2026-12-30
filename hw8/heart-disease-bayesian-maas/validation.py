"""Контракты входных GET-параметров и медицинского ответа API."""

from dataclasses import dataclass

from fastapi import Query
from pydantic import BaseModel, Field


# Pydantic-модель для JSON-тела POST-запроса:
@dataclass
class PatientFeaturesBody(BaseModel):
    age: int = Field(..., ge=18, le=120, examples=[63])
    sex: int = Field(..., ge=0, le=1, examples=[1])
    cp: int = Field(..., ge=0, le=3, examples=[3])
    trestbps: float = Field(..., ge=0.0, le=300.0, examples=[145])
    chol: float = Field(..., ge=0.0, le=700.0, examples=[233])
    fbs: int = Field(..., ge=0, le=1, examples=[1])
    restecg: int = Field(..., ge=0, le=2, examples=[0])
    thalach: float = Field(..., ge=40.0, le=250.0, examples=[150])
    exang: int = Field(..., ge=0, le=1, examples=[0])
    oldpeak: float = Field(..., ge=0.0, le=10.0, examples=[2.3])
    slope: int = Field(..., ge=0, le=2, examples=[0])
    ca: int = Field(..., ge=0, le=4, examples=[0])
    thal: int = Field(..., ge=0, le=3, examples=[1])


@dataclass
class HeartDiseaseQueryParams:
    age: int = Query(..., ge=18, le=120, description="Возраст пациента (лет)")
    sex: int = Query(..., ge=0, le=1, description="Пол (1 = мужской, 0 = женский)")
    cp: int = Query(..., ge=0, le=3, description="Тип боли в груди (0-3)")
    trestbps: float = Query(..., ge=0.0, le=300.0, description="Давление в покое (мм рт. ст.; 0 = пропуск)")
    chol: float = Query(..., ge=0.0, le=700.0, description="Холестерин сыворотки (мг/дл; 0 = пропуск)")
    fbs: int = Query(..., ge=0, le=1, description="Сахар крови натощак > 120 мг/дл (1 = да, 0 = нет)")
    restecg: int = Query(..., ge=0, le=2, description="Результаты ЭКГ в покое (0-2)")
    thalach: float = Query(..., ge=40.0, le=250.0, description="Максимальная достигнутая ЧСС")
    exang: int = Query(..., ge=0, le=1, description="Стенокардия при нагрузке (1 = да, 0 = нет)")
    oldpeak: float = Query(..., ge=0.0, le=10.0, description="Депрессия сегмента ST")
    slope: int = Query(..., ge=0, le=2, description="Наклон пикового сегмента ST (0-2)")
    ca: int = Query(..., ge=0, le=4, description="Количество крупных сосудов (0-4)")
    thal: int = Query(..., ge=0, le=3, description="Талассемия (0-3)")


class ClinicalPredictionResponse(BaseModel):
    target: int = Field(..., description="Целевая переменная (1 = высокий риск патологии, 0 = низкий)")
    posterior_probability: float = Field(..., description="Апостериорная вероятность P(y=1|X)")
    uncertainty_std: float = Field(
        ..., description="Эпистемическая неопределенность (СКО апостериорного распределения)"
    )
    credible_interval_95: list[float] = Field(..., description="95% доверительный интервал (Credible Interval)")
    decision_threshold: float = Field(..., description="Клинический порог отсечения (снижен для защиты от FN)")
    risk_category: str = Field(..., description="Клиническая группа риска: LOW / MODERATE / HIGH")


class BatchPredictionRequest(BaseModel):
    patients: list[PatientFeaturesBody] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Список пациентов для пакетного инференса (от 1 до 500)",
    )


class BatchPredictionResponse(BaseModel):
    predictions: list[ClinicalPredictionResponse]
    total_processed: int
    high_risk_count: int
