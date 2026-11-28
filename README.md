# Лабораторная работа №4: обезличивание медицинского текста

Учебная реализация распознавания персональных сущностей в **синтетических** русскоязычных записях. Основа для сравнения: [BERT-based medical text de-identification](https://github.com/abrarmajeedi/BERT-based-medical-text-de-identification). Исходные ноутбуки сохранены в корне, а первоначальные инструкции доступны в исходном репозитории. Исходный проект использует MIMIC-III; текущий учебный сценарий не читает этот корпус и не требует реальных медицинских данных.

## Состояние работы

Первый практический пункт выполнен: схема восьми классов, генератор, групповой split, символьные диапазоны, токены, BIO-метки и быстрые проверки. Правила пункта 4.1 и их метрики добавлены отдельным коммитом. SciBERT и RuBERT обучены и оценены на одном синтетическом корпусе; ограничения указаны в отчёте.

## Пункт 3. Синтетический корпус

Требуется Python 3.10 или новее. В терминале VS Code из корня репозитория:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
python -m lab04.build_data --output data --seed 2026
```

Команда создаёт [data/synthetic_records.jsonl](data/synthetic_records.jsonl) и [data/manifest.json](data/manifest.json). Результат: 160 записей, включая 32 отрицательные; 32 сущности каждого из восьми классов; разбиение train/val/test = 112/24/24 без пересечения групп. Подробности полей, происхождения и ограничений указаны в [паспорте данных](data/README.md). Позиции сущностей считаются в символах Python (граница конца не включена).

В репозиторий нельзя добавлять реальные медицинские записи, идентификаторы, секреты и веса моделей. Синтетические метрики не доказывают качество на реальных текстах.

## Пункт 4.1. Базовые правила

Из корня репозитория после генерации корпуса:

~~~powershell
$env:PYTHONPATH = "src"
python -m lab04.evaluate --data data/synthetic_records.jsonl --output reports/regex-test.json
~~~

Правила распознают почту, телефон и учебный номер полиса. Строгие метрики на тестовой части и ограничения записаны в [reports/lab04-report.md](reports/lab04-report.md).
## Пункт 4.2. SciBERT

Используйте Python 3.12 в локальном окружении .venv. На этом компьютере создать его и установить точные версии можно так:

~~~powershell
& "C:\Users\Admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r configs/scibert-freeze.txt
~~~

~~~powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m lab04.scibert --config configs/scibert.json --data data/synthetic_records.jsonl --output reports/scibert-test.json --checkpoint runs/scibert/classifier.pt
~~~

Загружается только опубликованная модель SciBERT; данные остаются локальными. Веса выходной головы и кэш модели хранятся в исключённых из Git папках runs и .cache. Поклассовые метрики и ограничения — в [отчёте](reports/lab04-report.md).
## Пункт 5. RuBERT

Полное дообучение русскоязычного RuBERT запускается из того же локального окружения .venv:

~~~powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m lab04.rubert --config configs/rubert.json --data data/synthetic_records.jsonl --output reports/rubert-test.json --checkpoint runs/rubert/full.pt
~~~

Конфигурация находится в configs/rubert.json, результаты и сравнение с правилами и SciBERT — в [отчёте](reports/lab04-report.md). Checkpoint остаётся только локально в runs; для восстановления повторите команду. F1 = 1.0 относится только к этому синтетическому тесту.