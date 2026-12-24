# Проверки и публикация в GitHub Actions

## Версия 1.1.1

В [PR №3](https://github.com/DratkOMG/mlops-chan/pull/3) прошли [три проверки CI](https://github.com/DratkOMG/mlops-chan/actions/runs/50644041570). Результаты малого прогона DVC опубликованы в [комментарии к PR](https://github.com/DratkOMG/mlops-chan/pull/3#issuecomment-7889409409).

После слияния в `main` на коммите `efce0f8` повторно прошли [quality, pipeline и image](https://github.com/DratkOMG/mlops-chan/actions/runs/50644431394). За 2,90 с прошёл 61 тест, покрытие `src` составило 50%. [CD](https://github.com/DratkOMG/mlops-chan/actions/runs/50644683996) опубликовал образ `ghcr.io/dratkomg/mlops-chan:1.1.1` и добавил `sbom.spdx.json` к [релизу v1.1.1](https://github.com/DratkOMG/mlops-chan/releases/tag/v1.1.1).

## Версия 1.1.0

[Совместимое расширение API в PR №1](https://github.com/DratkOMG/mlops-chan/pull/1) добавило GET /model/info. Ответ содержит версию приложения и модели, порог и порядок признаков. Этот маршрут расширяет контракт без изменения существующих запросов. Поэтому выбрана MINOR-версия 1.1.0.

[Проверка 1af06e7](https://github.com/DratkOMG/mlops-chan/actions/runs/50640462655) запущена вручную в GitHub Actions на ветке PR. Успешны все три задания. В quality прошли 53 теста. В pipeline ROC-AUC на отложенных 800 строках составила 0,8081, F1 — 0,5455. [Комментарий с результатами](https://github.com/DratkOMG/mlops-chan/pull/1#issuecomment-7888890769) создан workflow. В image проверены пользователь, размер, загрузка модели и предсказание.

## Эффект кэширования

Время шага установки Python-зависимостей по меткам времени заданий на одинаковом lock-файле.

| Задание | [Первый прогон](https://github.com/DratkOMG/mlops-chan/actions/runs/50640224931) | [После восстановления кэша](https://github.com/DratkOMG/mlops-chan/actions/runs/50640462655) |
|---|---:|---:|
| quality | 62 с | 54 с |
| pipeline | 69 с | 48 с |

Кэш pip помогает повторно использовать скачанные пакеты. Установка в чистый Python выполняется каждый раз. В первом прогоне тесты и DVC прошли, а проверка образа получила сброс соединения при старте. После исправления скрипт ждёт healthy от Docker и проверяет HTTP-ответы. Разницу времени полной сборки нельзя приписывать только кэшу.

## Контролируемый отказ

[PR №2](https://github.com/DratkOMG/mlops-chan/pull/2) закрыт без слияния. В отдельной ветке намеренно изменены два условия.

- [Поведенческий тест](https://github.com/DratkOMG/mlops-chan/actions/runs/50640227870/job/156258535479) потребовал, чтобы риск для двухлетнего контракта превышал риск для помесячного. Значения 0,1458 и 0,2561 соответственно нарушили это условие, и тест завершился с ошибкой.
- [Пайплайн](https://github.com/DratkOMG/mlops-chan/actions/runs/50640227870/job/156258535283) остановился на этапе evaluate при завышенном пороге ROC-AUC 0,99. [Сборка образа](https://github.com/DratkOMG/mlops-chan/actions/runs/50640227870/job/156258535585) также остановилась на проверке качества.

На снимке показаны строки двух журналов GitHub Actions, сохранённые локально. Полные журналы открываются по ссылкам выше.

![Остановка теста и проверки ROC-AUC в CI](ci-failure.png)

## Настройки ветки

При попытке настроить защиту `main` для закрытого репозитория GitHub вернул HTTP 403. Ошибки видны в Actions, автоматическая блокировка слияния при сбое проверки не включена.

## Первая поставка

[Успешная публикация v1.0.0](https://github.com/DratkOMG/mlops-chan/actions/runs/50640465845) использовала исходный тег и исправленную проверку готовности. В [релизе](https://github.com/DratkOMG/mlops-chan/releases/tag/v1.0.0) приложен состав образа в формате SPDX.
