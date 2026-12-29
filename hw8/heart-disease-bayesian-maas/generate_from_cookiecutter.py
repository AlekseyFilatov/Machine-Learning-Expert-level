"""Скрипт развертывания каркаса нового ML-сервиса из локального шаблона Cookiecutter."""

from pathlib import Path

from cookiecutter.main import cookiecutter

if __name__ == "__main__":
    template_dir = Path(__file__).parent / "cookiecutter-template"
    cookiecutter(str(template_dir), no_input=True)
    print("Новый проект успешно сгенерирован из шаблона Cookiecutter.")
