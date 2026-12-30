import shutil
import subprocess


def main() -> None:
    if shutil.which("uv"):
        subprocess.run(["uv", "python", "install", "{{ cookiecutter.python_version }}"], check=False)
        subprocess.run(["uv", "lock"], check=True)
        subprocess.run(["uv", "sync", "--all-groups"], check=True)
    else:
        print("⚠️ 'uv' не найден. Установите его и выполните: make lock && make install")


if __name__ == "__main__":
    main()
