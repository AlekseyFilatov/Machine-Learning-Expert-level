import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import app
from service import HeartDiseasePredictor
from transformers import HeartDiseaseFeatureTransformer

MODEL_PATH = "artifacts/model_pipeline.skops"

HEALTHY_PATIENT = {
    "age": 34,
    "sex": 0,
    "cp": 0,
    "trestbps": 115.0,
    "chol": 185.0,
    "fbs": 0,
    "restecg": 0,
    "thalach": 182.0,
    "exang": 0,
    "oldpeak": 0.0,
    "slope": 2,
    "ca": 0,
    "thal": 2,
}

HIGH_RISK_PATIENT = {
    "age": 67,
    "sex": 1,
    "cp": 3,
    "trestbps": 165.0,
    "chol": 310.0,
    "fbs": 1,
    "restecg": 2,
    "thalach": 108.0,
    "exang": 1,
    "oldpeak": 3.8,
    "slope": 0,
    "ca": 3,
    "thal": 3,
}


@pytest.fixture(scope="module")
def predictor() -> HeartDiseasePredictor:
    return HeartDiseasePredictor.from_skops(model_path=MODEL_PATH)


# ==============================================================================
# 1. Тесты трансформера и защита от Data Leakage
# ==============================================================================
def test_transformer_no_data_leakage() -> None:
    df_train = pd.DataFrame([HEALTHY_PATIENT, HIGH_RISK_PATIENT])
    y_train = pd.Series([0, 1])
    tr = HeartDiseaseFeatureTransformer(smoothing=5.0).fit(df_train, y_train)

    df_infer = df_train.iloc[[0]].copy()
    df_infer["trestbps"] = 0.0  # Скрытый медицинский пропуск
    out = tr.transform(df_infer)

    assert out.loc[0, "trestbps"] == pytest.approx(140.0)
    assert "hr_reserve_ratio" in out.columns
    assert "cp" not in out.columns


# ==============================================================================
# 2. Тест паритета сериализации и sanity-проверки вероятностей
# ==============================================================================
def test_serialization_parity_and_sanity(predictor: HeartDiseasePredictor) -> None:
    batch_df = pd.DataFrame([HEALTHY_PATIENT, HIGH_RISK_PATIENT])

    # Прямой вызов sklearn.Pipeline.predict_proba
    proba_matrix = predictor.pipeline.predict_proba(batch_df)
    assert proba_matrix.shape == (2, 2)
    assert not np.isnan(proba_matrix).any()
    assert not np.isinf(proba_matrix).any()
    assert np.allclose(proba_matrix.sum(axis=1), 1.0)

    # Модель не вырождена в константу
    assert np.std(proba_matrix[:, 1]) > 0.05

    # Паритет между pipeline.predict_proba() и сервисной оберткой predict_with_uncertainty()
    res_healthy = predictor.predict(HEALTHY_PATIENT)
    res_sick = predictor.predict(HIGH_RISK_PATIENT)
    assert res_healthy.posterior_probability == pytest.approx(proba_matrix[0, 1], abs=1e-4)
    assert res_sick.posterior_probability == pytest.approx(proba_matrix[1, 1], abs=1e-4)


# ==============================================================================
# 3. Поведенческие тесты (Behavioral Testing: Invariance, Directional, MFT)
# ==============================================================================
def test_behavioral_invariance_column_order(predictor: HeartDiseasePredictor) -> None:
    """Invariance: перестановка ключей во входном словаре не должна менять прогноз."""
    reversed_patient = dict(reversed(list(HIGH_RISK_PATIENT.items())))

    pred_original = predictor.predict(HIGH_RISK_PATIENT)
    pred_reversed = predictor.predict(reversed_patient)

    assert pred_original.posterior_probability == pytest.approx(pred_reversed.posterior_probability, abs=1e-6)
    assert pred_original.target == pred_reversed.target


def test_behavioral_directional_clinical_worsening(predictor: HeartDiseasePredictor) -> None:
    """Directional: в датасете Kaggle target=1 (здоров), поэтому ухудшение показателей снижает P(y=1)."""
    worsened_patient = HEALTHY_PATIENT.copy()
    worsened_patient.update({"oldpeak": 3.5, "exang": 1, "ca": 3, "cp": 3})

    prob_base = predictor.predict(HEALTHY_PATIENT).posterior_probability
    prob_worsened = predictor.predict(worsened_patient).posterior_probability

    assert prob_worsened < prob_base


def test_behavioral_minimum_functionality(predictor: HeartDiseasePredictor) -> None:
    """MFT: эталонно здоровый (target=1) и патологический (target=0) случаи."""
    res_healthy = predictor.predict(HEALTHY_PATIENT)
    res_sick = predictor.predict(HIGH_RISK_PATIENT)

    assert res_healthy.target == 1
    assert res_sick.target == 0


# ==============================================================================
# 4. Нагрузочный тест задержки инференса (Latency SLA)
# ==============================================================================
def test_inference_latency_sla(predictor: HeartDiseasePredictor) -> None:
    """Проверка, что p99 задержки инференса укладывается в 20 мс."""
    # Прогрев
    predictor.predict(HEALTHY_PATIENT)

    latencies_ms: list[float] = []
    for _ in range(100):
        t0 = time.perf_counter()
        predictor.predict(HIGH_RISK_PATIENT)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p99_ms = float(np.percentile(latencies_ms, 99))
    assert p99_ms < 20.0, f"Latency SLA violated: p99={p99_ms:.2f} ms > 20.0 ms"


# ==============================================================================
# 5. Интеграционные тесты FastAPI (GET, POST, Batch, Metrics и валидация)
# ==============================================================================
def test_api_endpoints_and_validation() -> None:
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is True

        # Проверка GET /model-info
        info_resp = client.get("/model-info")
        assert info_resp.status_code == 200
        assert info_resp.json()["posterior_draws"] > 0

        # Проверка GET /predict (по ТЗ)
        get_resp = client.get("/predict", params=HIGH_RISK_PATIENT)
        assert get_resp.status_code == 200
        body = get_resp.json()
        low, high = body["credible_interval_95"]
        assert 0.0 <= low <= body["posterior_probability"] <= high <= 1.0

        # Проверка POST /predict (для продакшена)
        post_resp = client.post("/predict", json=HIGH_RISK_PATIENT)
        assert post_resp.status_code == 200
        assert post_resp.json() == body

        # Проверка пакетного эндпоинта POST /predict/batch
        batch_resp = client.post(
            "/predict/batch",
            json={"patients": [HEALTHY_PATIENT, HIGH_RISK_PATIENT]},
        )
        assert batch_resp.status_code == 200
        batch_data = batch_resp.json()
        assert batch_data["total_processed"] == 2
        assert batch_data["high_risk_count"] == 1
        assert batch_data["predictions"][0]["target"] == 1  # HEALTHY_PATIENT -> 1 (здоров)
        assert batch_data["predictions"][1]["target"] == 0  # HIGH_RISK_PATIENT -> 0 (патология)

        # Проверка экспорта метрик Prometheus (GET /metrics)
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_text = metrics_resp.text
        assert "heart_disease_predictions_total" in metrics_text
        assert "heart_disease_epistemic_uncertainty" in metrics_text
        assert "http_request_duration_seconds" in metrics_text

        # Проверка отсечения невалидных медицинских данных (422)
        bad_params = HEALTHY_PATIENT.copy()
        bad_params["age"] = -10
        assert client.get("/predict", params=bad_params).status_code == 422

        # Проверка защиты batch-эндпоинта от пустого списка (422)
        assert client.post("/predict/batch", json={"patients": []}).status_code == 422
