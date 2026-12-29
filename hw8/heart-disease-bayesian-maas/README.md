# Heart Disease Bayesian Classifier (Model-as-a-Service)

Микросервис предсказания риска сердечно-сосудистых заболеваний на базе **байесовской логистической регрессии (MCMC / PyMC)**, упакованной в воспроизводимый **`sklearn.Pipeline`** (`skops`), **FastAPI** и **Docker**.

---

## Архитектура и разделение на слои

Проект построен по принципу строгого разделения ответственности (Separation of Concerns):

* **ETL-слой (`prepare_data.py`)**: Валидация схемы, очистка дубликатов исходного датасета [Heart Disease (Kaggle)](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset/) и сохранение типизированного датасета в `Parquet` с помощью **Polars**.
* **ML-слой (`transformers.py`, `train.py`)**:
  * Пользовательский трансформер `HeartDiseaseFeatureTransformer`: импутация скрытых нулей по статистикам `train` (защита от *data leakage*), генерация кардиологических индексов (резерв ЧСС по формуле Танака, двойное произведение Робинсона) и байесовское сглаженное кодирование категорий (*Empirical Bayes Shrinkage*).
  * Классификатор `BayesianLogisticRegression`: подбор априорных гиперпараметров через **Optuna (TPE)** и MCMC-сэмплирование весов (**NUTS**, `PyMC`) с легким матричным инференсом на `NumPy` (тяжелый `PyMC` не попадает в финальный Docker-образ).
  * Безопасная сериализация готового `sklearn.Pipeline` в `artifacts/model_pipeline.skops` с белым списком доверенных классов и автоматическими Quality Gates перед сохранением.
* **Сервисный слой (`service.py`)**: Инкапсулирует загрузку модели, клиническую стратификацию риска (`LOW` / `MODERATE` / `HIGH`), алерты качества данных и экспорт ML-метрик в **Prometheus**.
* **Транспортный слой (`app.py`, `validation.py`)**: Тонкий HTTP-интерфейс на **FastAPI** с валидацией входных параметров через `Pydantic`, трассировкой запросов (`X-Request-ID`) и структурированным JSON-логированием.

---

## Байесовский подход и клиническая интерпретация

1. **Учет кодировки датасета**: В оригинальном датасете UCI/Kaggle целевая переменная закодирована как `1 = здоров`, `0 = патология`.
2. **Оценка неопределенности**: Вместо точечного прогноза модель возвращает матожидание апостериорной вероятности $P(y=1 \mid X, \mathcal{D})$, стандартное отклонение (`uncertainty_std`) и **95% доверительный интервал (`credible_interval_95`)** по 2000 сэмплам MCMC.
3. **Асимметричная цена ошибки**: В медицинской диагностике ложноотрицательный пропуск патологии критичнее ложноположительного направления на дообследование, поэтому порог принятия решения сдвинут с `0.50` до клинически обоснованного **`0.35`** (управляется через переменную окружения `DECISION_THRESHOLD`).
4. **Метрики на отложенной тестовой выборке** (после удаления дубликатов):
   * **ROC-AUC**: `0.8907` (CV ROC-AUC: `0.9111`)
   * **Clinical Recall**: `0.9394`
   * **Brier Score**: `0.1425`

---

## Быстрый запуск в Docker (для проверки)

Перейдите в директорию проекта и поднимите контейнер (образ содержит встроенный трехстадийный **Quality Gate**: `Ruff` + `ty` + `Pytest`):

```bash
cd hw_model_as_service
docker compose up -d --build
```

*(Опционально: для запуска вместе с веб-интерфейсом **Prometheus** на порту `9090` используйте `docker compose --profile monitoring up -d --build`).*

Проверка состояния контейнера:
```bash
curl http://localhost:8000/health
```

---

## Тестирование API

1. **Интерактивный Swagger UI**: откройте в браузере **`http://localhost:8000/docs`** — доступны эндпоинты `GET /predict` (по ТЗ), `POST /predict`, `POST /predict/batch`, `GET /model-info` и `GET /metrics`.
2. **Тестовый клиент на Python**:
   ```bash
   python3 test_client.py
   ```
3. **Пример `GET`-запроса через `curl` / Postman**:
   ```bash
   curl -G "http://localhost:8000/predict" \
     --data-urlencode "age=63" \
     --data-urlencode "sex=1" \
     --data-urlencode "cp=3" \
     --data-urlencode "trestbps=145" \
     --data-urlencode "chol=233" \
     --data-urlencode "fbs=1" \
     --data-urlencode "restecg=0" \
     --data-urlencode "thalach=150" \
     --data-urlencode "exang=0" \
     --data-urlencode "oldpeak=2.3" \
     --data-urlencode "slope=0" \
     --data-urlencode "ca=0" \
     --data-urlencode "thal=1"
   ```

Остановка и удаление контейнера:
```bash
docker compose down
```

## Почему «работа в production», а не `git push -f`

| Аспект | Черновой R&D (`git push -f`) | Продакшен-реализация в проекте |
| :--- | :--- | :--- |
| **Зависимости** | Глобальное окружение или невоспроизводимый `pip freeze` | Изолированные группы (`runtime` vs `train`) и кроссплатформенный `uv.lock` |
| **Обработка данных** | Код в ячейках Jupyter Notebook, риск *data leakage* | Валидированный ETL на `Polars` + кастомный `HeartDiseaseFeatureTransformer` внутри `Pipeline` |
| **Артефакт модели** | Небезопасный `pickle` с жесткой привязкой к `__main__` | Безопасная сериализация `skops` с белым списком доверенных классов |
| **Качество и тесты** | Ручной запуск «на глаз» | Автоматические Quality Gates (Ruff, `ty`, поведенческие тесты `pytest`) при сборке Docker |
| **Инфраструктура** | Запуск через `python app.py` на локальной машине | Многостадийный `Dockerfile` (non-root user, `HEALTHCHECK`), `Docker Compose` и метрики Prometheus |
