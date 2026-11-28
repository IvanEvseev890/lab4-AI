# Лабораторная работа №4: обезличивание медицинского текста

Учебная цепочка распознавания персональных сущностей в синтетических русскоязычных записях. Исходный [проект обезличивания](https://github.com/abrarmajeedi/BERT-based-medical-text-de-identification) сохранён как источник идеи SciBERT; его ноутбуки требуют MIMIC-III и не используются в безопасном сценарии этой лабораторной.

## Что выполнено

Генератор создаёт 160 синтетических записей, восемь классов сущностей, символьные границы, токены и BIO-метки. Есть групповой train/val/test, проверки разметки, регулярные выражения и две обученные модели. SciBERT и RuBERT заново полностью дообучены по 25 эпох с одинаковым пакетом 4 и одинаковыми остальными настройками опыта. Итоговые метрики, поклассовая таблица, версии, ограничения и история предыдущих запусков — в [отчёте](reports/lab04-report.md).

## Воспроизведение в VS Code

Рабочий каталог: корень этого репозитория. На этом компьютере Python 3.12 из Codex runtime создаёт локальное окружение так:

~~~powershell
& "C:\Users\Admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r configs/scibert-freeze.txt
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m lab04.build_data --output data --seed 2026
.\.venv\Scripts\python.exe -m lab04.evaluate --data data/synthetic_records.jsonl --output reports/regex-test.json
.\.venv\Scripts\python.exe -m lab04.scibert --config configs/scibert.json --data data/synthetic_records.jsonl --output reports/scibert-test.json --checkpoint runs/scibert/full-25ep.pt
.\.venv\Scripts\python.exe -m lab04.rubert --config configs/rubert.json --data data/synthetic_records.jsonl --output reports/rubert-test.json --checkpoint runs/rubert/full-25ep.pt
~~~

На другой машине подойдёт Python 3.12 с теми же зависимостями. Обе модели получают опубликованные веса из Hugging Face и обучаются локально; тексты во внешний сервис вывода не передаются. На CPU обучение с проверкой заняло около 11 минут для SciBERT и 15 минут для RuBERT без времени скачивания. Команды выполняются последовательно.

## Данные и результаты

[Паспорт синтетического корпуса](data/README.md) описывает происхождение, поля, разбиение и ограничения. Файл data/synthetic_records.jsonl и манифест создаются детерминированно при seed 2026. Точные конфигурации моделей находятся в configs/scibert.json и configs/rubert.json. Результаты запусков — в reports/regex-test.json, reports/scibert-test.json и reports/rubert-test.json. Прежние 3-эпоховые результаты и конфигурации сохранены в каталогах reports/archive и configs/archive.

Веса моделей находятся только локально в runs, кэш — в .cache, окружение — в .venv; все три каталога исключены из Git. В репозиторий нельзя добавлять реальные медицинские записи, персональные данные, закрытые наборы, ключи и пароли. Идеальные метрики на текущих шаблонах не доказывают качество и безопасность на реальных медицинских документах.
