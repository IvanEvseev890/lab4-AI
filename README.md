# Лабораторная работа №4: обезличивание медицинского текста

Рабочая папка: C:\Users\Admin\Desktop\lab4-AI. Ветка: lab/04-ner. Учебная цепочка распознавания персональных сущностей в коротких синтетических русскоязычных записях. Исходный [проект обезличивания](https://github.com/abrarmajeedi/BERT-based-medical-text-de-identification) сохранён как источник архитектурной идеи SciBERT; его ноутбуки с MIMIC-III здесь не запускались.

## Состояние работы

Генератор создаёт 160 записей: 128 положительных и 32 отрицательные, по 32 сущности каждого из восьми классов. Символьные позиции, токены и BIO-метки записаны в JSONL; группы синтетических пациентов и буквальные шаблоны разделены между train, val и test. Это исправляет прежнее пересечение шаблонов, из-за которого оценка моделей была завышена. Подробности и ограничения — в [паспорте данных](data/README.md) и [паспорте моделей](reports/model-card.md).

Правила, SciBERT и RuBERT проверены на исправленном тесте. Обе нейросети полностью обучены по 25 эпох с одинаковым пакетом 4. Строгий микро-F1 сущностей: правила 0.400, SciBERT 0.811, RuBERT 0.988. У SciBERT 10 пропусков, в том числе пять имён и пять мест; у RuBERT нет пропусков на этом небольшом синтетическом тесте, но есть одно ложное срабатывание. Полная поклассовая таблица, хеши, среда, интервалы и история — в [отчёте](reports/lab04-report.md).

## Воспроизведение в VS Code

Открыть эту папку как рабочую. На этом компьютере локальное окружение Python 3.12 создаётся так:

~~~powershell
& "C:\Users\Admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r configs/scibert-freeze.txt
$env:PYTHONPATH = "src"
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe -m lab04.build_data --output data --seed 2026
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m lab04.evaluate --data data/synthetic_records.jsonl --output reports/regex-test.json
.\.venv\Scripts\python.exe -m lab04.scibert --config configs/scibert.json --data data/synthetic_records.jsonl --output reports/scibert-test.json --checkpoint runs/scibert/full-25ep-template-split.pt
.\.venv\Scripts\python.exe -m lab04.rubert --config configs/rubert.json --data data/synthetic_records.jsonl --output reports/rubert-test.json --checkpoint runs/rubert/full-25ep-template-split.pt
~~~

На другом компьютере подойдёт Python 3.12 с указанными зависимостями. Исходные опубликованные веса загружаются из Hugging Face; синтетические тексты обрабатываются локально. На этом CPU обучение с проверкой заняло 631.8 с для SciBERT и 802.0 с для RuBERT без предварительного скачивания весов. Команды моделей выполняются последовательно.

Конфигурации — [SciBERT](configs/scibert.json) и [RuBERT](configs/rubert.json); машинные результаты — [правила](reports/regex-test.json), [SciBERT](reports/scibert-test.json), [RuBERT](reports/rubert-test.json). Прежние результаты сохранены в [архиве](reports/archive). Веса моделей находятся локально в runs, кэш — в .cache, окружение — в .venv; все три каталога исключены из Git.

## Разбор ошибок и маскирование

[Галерея](reports/error-gallery.md) содержит 12 фактических ошибок на синтетических test и val. [Примеры до и после маскирования](reports/masking-examples.json) созданы по эталонным диапазонам. Функция в src/lab04/mask.py объединяет перекрытия в [СКРЫТО], проверяет позиции и делает замены справа налево. [Диагностика](reports/diagnostics.json) фиксирует разбиение редкого слова и отказ при длинном входе; команды повторного запуска приведены в [отчёте](reports/lab04-report.md). После изменений прошло 18 автоматических тестов; покрытие шести обязательных проверок приведено в отчёте.

## Угрозы и границы

[Паспорт угроз](reports/threat-model.md) описывает повторную идентификацию, утечки через локальные и опубликованные артефакты, сдвиг предметной области, идентификаторы вне схемы, ручную проверку, отказ от автоматического выпуска, доступ, хранение и удаление. Текущая система предназначена только для синтетической учебной проверки; правила обработки реальных записей здесь не утверждены.
В репозиторий нельзя добавлять реальные медицинские записи, персональные данные, закрытые наборы, ключи и пароли. Высокие метрики на синтетическом корпусе не подтверждают качество и безопасность на реальных медицинских документах.