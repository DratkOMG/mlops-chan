"""Сравнить пять сборок в изолированном контексте с синтетическими данными."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from src.config import resolve

FULL = "python:3.11@sha256:451ded09f0f625f8e484ce55d0652460361878e613687bd20609d83e1f3d888e"


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, encoding="utf-8").strip()


def build(path, name, recipe, ignore):
    (path / "Dockerfile").write_text(recipe, encoding="utf-8")
    (path / ".dockerignore").write_text(ignore, encoding="utf-8")
    tag = "churn-measure:" + name
    docker("build", "-q", "-t", tag, str(path))
    size = docker("image", "ls", "--filter", "reference=" + tag, "--format", "{{.Size}}")
    content = docker("image", "inspect", tag, "--format", "{{.Size}}")
    print(name, size, content, flush=True)


def main():
    recipe = resolve("docker/Dockerfile").read_text(encoding="utf-8")
    ignore = resolve(".dockerignore").read_text(encoding="utf-8")
    slim = recipe.split()[1]
    # Для сравнения включаем библиотеку построения графиков в зависимости эксперимента.
    extra = recipe.replace("-r requirements-service.txt", "-r requirements-service.txt matplotlib==3.10.9")
    deps = extra.split("FROM dependencies AS compact")[0]
    single = """
FROM {base}
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
COPY --from=dependencies /deps /usr/local/lib/python3.11/site-packages/
COPY . .
RUN python -m src.data.generate && python -m src.data.prepare && python -m src.train --no-mlflow
USER nobody
CMD ["python", "-m", "uvicorn", "src.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
"""
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=resolve(".")).decode()
        for name in tracked.rstrip("\0").split("\0"):
            dest = path / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(resolve(name), dest)
        # Не копируем окружение разработчика, .git и локальные настройки удалённых хранилищ.
        for file in ("raw/churn.csv", "processed/train.csv", "processed/test.csv", "processed/val.csv"):
            dest = path / "data" / file
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(resolve("data/" + file), dest)
        build(path, "initial", deps + single.format(base=FULL), "")
        build(path, "ignored", deps + single.format(base=FULL), ignore)
        build(path, "slim", deps + single.format(base=slim), ignore)
        build(path, "multistage", extra, ignore)
        build(path, "service", recipe, ignore)


if __name__ == "__main__":
    main()
