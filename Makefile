PY ?= python
COMPOSE = docker compose -f docker/docker-compose.yml
.PHONY: help install check data prepare train eval validate pipeline test lint experiments drift retrain up down serve build run up-lite down-lite docker-build docker-run

help:
	@echo "install check data prepare train validate eval pipeline test lint experiments drift retrain up down serve build run up-lite down-lite docker-build docker-run"
install:
	$(PY) -m pip install -r requirements.lock.txt
check:
	$(PY) -m src.smoke_check
data:
	$(PY) -m src.data.generate
prepare:
	$(PY) -m src.data.prepare
train:
	$(PY) -m src.train
eval:
	$(PY) -m src.evaluate
validate:
	$(PY) -m src.data.validate
pipeline:
	dvc repro
test:
	$(PY) -m pytest
lint:
	ruff check src tests scripts
	ruff format --check src tests scripts
experiments:
	$(PY) -m scripts.experiments
drift:
	$(PY) -m src.data.generate --drift --n 5000 --out data/raw/fresh.csv
	$(PY) -m src.monitoring.drift
retrain:
	$(PY) -m src.flows.demo
up:
	$(COMPOSE) up --build -d --wait
down:
	$(COMPOSE) down
serve:
	$(PY) -m uvicorn src.service.app:app --host 127.0.0.1 --port 8000
up-lite:
	docker compose -f docker/compose.lite.yml up --build -d --wait
down-lite:
	docker compose -f docker/compose.lite.yml down
docker-build: build
docker-run: run
build:
	docker build -f docker/Dockerfile -t churn-service:local .
run:
	docker run --rm -p 127.0.0.1:8000:8000 churn-service:local
