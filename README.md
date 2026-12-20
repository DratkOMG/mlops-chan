# Прогноз оттока абонентов

[![CI](https://github.com/DratkOMG/mlops-chan/actions/workflows/ci.yml/badge.svg)](https://github.com/DratkOMG/mlops-chan/actions/workflows/ci.yml)

FastAPI оценивает риск ухода клиента по десяти характеристикам договора, платежей и использования услуг. Цель проекта — помочь оператору выбрать клиентов для контакта и проследить, на каких данных и с какой моделью сделан прогноз.

| Тест, 4 000 клиентов | ROC-AUC | Average precision | F1 | Порог |
|---|---:|---:|---:|---:|
| Логистическая регрессия | 0,8073 | 0,5275 | 0,5298 | 0,2588821 |

## Запуск одной командой

В корне свежего клона с Docker Desktop в режиме Linux или с Docker Engine и Compose 2.24+ выполните команду ниже. При первом запуске нужен интернет для загрузки зависимостей.

```bash
docker compose -f docker/docker-compose.yml up --build -d --wait
```

Сборка создаёт модель из синтетических данных. Пустой реестр наполняется автоматически. Пароли создаются один раз и сохраняются в локальных томах. Изменяемые значения описаны в [.env.example](.env.example). Для остановки с сохранением данных используйте `docker compose -f docker/docker-compose.yml down`.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary @examples/request.json
```

В Windows PowerShell используйте `curl.exe`. Для [примера](examples/request.json) на выбранной модели получили вероятность 0,904916 и класс 1. В поле model_version видна версия из реестра или идентификатор локальной копии.

[Swagger](http://127.0.0.1:8000/docs) · [MLflow](http://127.0.0.1:5001) · [Grafana](http://127.0.0.1:3000/d/churn-service) · [Prometheus](http://127.0.0.1:9090/targets)

## Архитектура

```mermaid
flowchart LR
    inputs[Генератор] --> dvc[Пайплайн DVC]
    dvc --> metrics[Отчёты и тесты]
    dvc --> runs[Эксперименты]
    runs --> registry[MLflow Registry]
    registry --> db[(PostgreSQL)]
    registry --> store[(MinIO)]
    registry --> api[FastAPI]
    local[Модель в образе] --> api
    api --> prom[Prometheus] --> gf[Grafana]
    inputs --> drift[Evidently]
    drift --> flow[Prefect] --> registry
```

[Схема портов, томов и сборки](docs/deployment.md) описывает резервное поведение при остановке MLflow. Сервисы слушают только localhost. Не подключайте недоверенное хранилище моделей к загрузчику joblib.

## Окружение разработчика

Используется Python 3.11. В PowerShell создайте окружение через `py -3.11 -m venv .venv` и активируйте его командой `.\.venv\Scripts\Activate.ps1`. На Linux используйте `python3.11 -m venv .venv` и `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.lock.txt
python -m src.smoke_check
pre-commit install
pre-commit run --all-files
python -m pytest --cov=src --cov-report=term-missing
```

Файлы requirements.txt и requirements-dev.txt задают прямые зависимости. Lock-файл фиксирует версии для Python 3.11 в Linux и Windows. Цели [Makefile](Makefile) дублируют команды, Make необязателен. Тесты строят маленькие модели в памяти без доступа к персональному MinIO. В первом полном запуске 52 теста прошли за 3,16 с, покрытие src составило 50%. Юнит-тесты проверяют в том числе утечку цели, перестановку строк и влияние обращения в поддержку. Сетевые вызовы и запуск внешних систем проверяются отдельно на действующем стенде.

## Данные и пайплайн

[Паспорт данных](data/README.md) · [Граф зависимостей](dvc.yaml) · [Проверка данных](reports/validation.json)

На новой машине без доступа к авторскому хранилищу достаточно `dvc repro`. Входные данные создаются генератором, внешние наборы не нужны. Для получения точных сохранённых версий используется отдельный учебный MinIO для DVC на порту 9100, отличный от хранилища артефактов MLflow на 9000.

1. На компьютере с созданным контейнером выполните `docker start mlops-churn-dvc`, если он остановлен. Для нового клона на том же компьютере скопируйте только локальный файл `.dvc/config.local` из исходной рабочей копии. Не добавляйте его в Git. На другой машине нужны доступ к соответствующему бакету и собственная конфигурация.
2. Убедитесь, что локально указаны четыре параметра remote minio — url (`s3://mlops/churn`), endpointurl (`http://127.0.0.1:9100`), access_key_id и secret_access_key. Устанавливайте каждый через `dvc remote modify --local minio ИМЯ ЗНАЧЕНИЕ`.
3. Выполните `dvc pull`, затем `dvc status -c -r minio`. В отдельном тестовом клоне можно переключиться на `78eb067`, выполнить `dvc pull` и проверить 5 000 строк. В `d47c93d` их 20 000. Вернитесь на main и повторите `dvc pull`.
4. Запустите `dvc repro` дважды. При неизменных входах стадии пропускаются. Для сравнения версий используйте `dvc metrics diff`.

**generate → prepare → validate → train → evaluate.** Если удалить src/features.py из deps обучения, DVC может взять старую модель при изменившихся преобразованиях. Команда завершится успешно и оставит некорректный результат. В Git хранятся указатели .dvc старых версий и текущий dvc.lock. Без них из истории кода невозможно узнать, какой объект взять из MinIO. Сами CSV и модели хранятся вне Git, чтобы не раздувать историю большими копиями.

## Выбор модели и эксперименты

Сравнили три алгоритма в [12 запусках](reports/SWEEP.md). У логистической регрессии с C=0,01 максимальная валидационная ROC-AUC 0,809335. Подбор порога на валидации поднял F1 с 0,360 до 0,543. Подробности и снимок MLflow собраны в [журнале экспериментов](reports/EXPERIMENTS.md). Хеш кода связывает запуск с реализацией, data_md5 различает выгрузки при одном коде. Воспроизведение DVC использует режим --no-mlflow.

Укажите `$env:MLFLOW_TRACKING_URI="http://127.0.0.1:5001"` в PowerShell или `export MLFLOW_TRACKING_URI=http://127.0.0.1:5001` в Bash. Для заполнения **собственного учебного** реестра выполните следующие команды. Флаг --register-demo переключает алиасы и демонстрирует откат. Без флага будут сохранены только запуски.

```bash
python -m scripts.experiments --register-demo
python -m scripts.leaderboard
curl -fsS -X POST http://127.0.0.1:8000/reload
```

[Топ-5](reports/LEADERBOARD.md) · [Порядок смены модели](docs/model-promotion.md) · [Карточка модели и риски](docs/model-card.md) · [Архитектурные решения](docs/adr/)

## Контракт и мониторинг

[Описание API](docs/api.md) содержит форматы одиночного запроса, батча, объяснения и перезагрузки. Ошибочные данные дают 422, отсутствие готовой модели даёт 503. В измерении с локальным Uvicorn 100 последовательных запросов заняли 736,477 мс против 10,449 мс на один батч. Медианы по пяти сериям приведены в [отчёте](reports/benchmark.json). Батч делит накладные расходы HTTP и преобразования данных между всеми строками.

Prometheus опрашивает /metrics. На дашборде отображаются интенсивность запросов, p95, ошибки, варианты модели и остаток бюджета ошибок. [SLO](docs/slo.md) · [Действия при тревоге](docs/runbook.md) · [Проверка алерта](reports/prometheus-alert.json)

![Проверка дашборда под нагрузкой](reports/dashboard.png)

Для проверки данных после `dvc repro` выполните `make drift` или [две команды Python](docs/drift.md). На смещённом срезе изменились 4 из 10 признаков, ROC-AUC снизилась до 0,7875. [Отчёт Evidently](reports/drift.html) открывается локально. Для демонстрации [трёх исходов переобучения](docs/retraining.md) запустите `python -m src.flows.demo` с временным реестром.

## Релизы

[Результаты CI и замеры кэша](reports/CI.md) · [Релизы на GitHub](https://github.com/DratkOMG/mlops-chan/releases)

С версии 1.1.0 маршрут GET /model/info возвращает текущие версии, порог и признаки. С учётом проверки этого контракта в GitHub Actions прошли 53 теста.

CI проверяет код, воспроизводимость и образ. Тег вида vX.Y.Z запускает CD, проверку прогноза, публикацию приватного образа в GHCR и прикрепление SBOM к релизу. [Процедура выпуска и отката](docs/deployment.md) описывает доступ и семантику версий.

Проект основан на [учебном шаблоне курса](https://github.com/alsu124/mlops-deploy-course/tree/main/template). [Сценарий демонстрации](docs/demo.md) рассчитан на семь минут.
