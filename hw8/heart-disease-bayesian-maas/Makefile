.PHONY: install lock prepare train lint typecheck test quality-gate docker-build docker-run docker-stop smoke-test clean

IMAGE_NAME := heart-bayesian-fastapi
CONTAINER_NAME := heart-bayesian-service
PORT := 8000

install: ## Установить все группы зависимостей (runtime + train + dev) через uv
	uv sync --all-groups

lock: ## Сгенерировать или обновить файл блокировки uv.lock
	uv lock

prepare: ## Валидация схемы и сохранение датасета в Parquet через Polars
	uv run --group train python prepare_data.py

train: prepare ## Подготовить данные, обучить байесовский Pipeline и сохранить model_pipeline.skops
	uv run --group train python train.py

format: ## Автоматически отформатировать код и исправить импорты (Ruff)
	uv run ruff check --fix .
	uv run ruff format .

lint: ## Проверка кода и форматирования линтером Ruff
	uv run ruff check .
	uv run ruff format --check .

typecheck: ## Статическая проверка типов через ty
	uv run ty check .

test: ## Запуск unit- и интеграционных тестов Pytest
	uv run pytest -v

quality-gate: lint typecheck test ## Локальный прогон всех проверок перед сборкой Docker

docker-build: ## Сборка трехстадийного Docker-образа со встроенным Quality Gate
	docker build -t $(IMAGE_NAME) .

docker-run: ## Запуск FastAPI-сервиса в Docker в фоновом режиме
	docker run -d --rm -p $(PORT):$(PORT) --name $(CONTAINER_NAME) $(IMAGE_NAME)

docker-stop: ## Остановка Docker-контейнера
	docker stop $(CONTAINER_NAME) || true

smoke-test: ## Проверка работающего контейнера GET-запросом
	uv run python test_client.py

clean: ## Удаление кэшей и временных файлов (без удаления обученной модели)
	rm -rf .pytest_cache .ruff_cache __pycache__ tests/__pycache__

clean-all: clean ## Полная очистка, включая артефакты модели и обработанные данные
	rm -rf artifacts/*.skops data/processed/*.parquet

up: ## Собрать и запустить сервис через Docker Compose
	docker compose up -d --build

down: ## Остановить и удалить контейнеры Docker Compose
	docker compose down