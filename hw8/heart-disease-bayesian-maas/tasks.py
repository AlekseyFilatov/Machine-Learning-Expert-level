"""Python Task Runner (invoke) — удобная обертка над конвейером ML и Docker."""

from invoke import Context, task


@task
def prepare(ctx: Context) -> None:
    """Подготовить и типизировать датасет через Polars."""
    ctx.run("make prepare", pty=True)


@task
def train(ctx: Context) -> None:
    """Запустить Optuna + MCMC обучение и Quality Gates."""
    ctx.run("make train", pty=True)


@task
def check(ctx: Context) -> None:
    """Прогнать полный Quality Gate (Ruff + ty + Pytest)."""
    ctx.run("make format && make quality-gate", pty=True)


@task
def build(ctx: Context) -> None:
    """Собрать Docker-образ через Docker Compose."""
    ctx.run("docker compose build", pty=True)


@task
def up(ctx: Context, monitoring: bool = False) -> None:
    """Перезапустить сервис (с флагом --monitoring поднимет также Prometheus)."""
    ctx.run("docker compose down", pty=True)
    profile = "--profile monitoring " if monitoring else ""
    ctx.run(f"docker compose {profile}up -d", pty=True)


@task
def health(ctx: Context) -> None:
    """Проверить /health и /model-info работающего контейнера."""
    ctx.run("curl -s http://localhost:8000/health && echo", pty=True)
    ctx.run("curl -s http://localhost:8000/model-info && echo", pty=True)


@task
def smoke(ctx: Context) -> None:
    """Прогнать тестовый GET-запрос к /predict."""
    ctx.run("make smoke-test", pty=True)


@task(pre=[check, build, up])
def deploy_local(ctx: Context) -> None:
    """Полный конвейер: проверка кода -> сборка образа -> запуск контейнера -> smoke-тест."""
    ctx.run("sleep 2", pty=True)
    health(ctx)
    smoke(ctx)
