"""Build a masked gallery of actual synthetic validation and test errors."""

import argparse
import hashlib
import json
from pathlib import Path

from .build_data import load_corpus
from .mask import mask_text

# These are verified error records from saved evaluations, not invented predictions.
CASES = (
    ("regex", "test", "SYN-007-name_date_test", "missed", "ИМЯ",
     "Правила не покрывают имя; чувствительный фрагмент остался бы в тексте."),
    ("regex", "test", "SYN-010-name_date_test", "missed", "ДАТА",
     "Дата вне трёх классов регулярных выражений."),
    ("regex", "test", "SYN-016-id_place_test", "missed", "ИДЕНТИФИКАТОР",
     "Новое выражение вокруг полиса не подходит под правило; RuBERT нашёл этот класс на тесте."),
    ("regex", "test", "SYN-029-org_age_test", "missed", "ВОЗРАСТ",
     "Число с единицей возраста не входит в покрытие правил."),
    ("scibert", "test", "SYN-007-name_date_test", "missed", "ИМЯ",
     "SciBERT не нашёл имя в новой тестовой формулировке."),
    ("scibert", "test", "SYN-010-id_place_test", "boundary", "МЕСТО",
     "Модель выделила лишь знак точки внутри места; строгая оценка считает это FP и FN."),
    ("scibert", "test", "SYN-016-id_place_test", "missed", "МЕСТО",
     "Модель пропустила место с редким топонимом; разбиение на подтокены разобрано ниже."),
    ("scibert", "test", "NEG-005-negative_test_1", "extra", "ИДЕНТИФИКАТОР",
     "Ложное срабатывание на дефисе технического маркера CD-87; 87 не обозначает возраст."),
    ("rubert", "test", "NEG-005-negative_test_2", "extra", "ИДЕНТИФИКАТОР",
     "Номер прибора ошибочно распознан как персональный идентификатор."),
    ("scibert", "val", "SYN-017-name_date_val", "wrong_type", "ИМЯ",
     "Часть имени ошибочно размечена как МЕСТО; пример взят из проверочной, а не тестовой части."),
    ("scibert", "val", "SYN-024-id_place_val", "boundary", "ИДЕНТИФИКАТОР",
     "Выделен только суффикс учебного номера; полная граница идентификатора потеряна."),
    ("rubert", "val", "NEG-006-negative_val_0", "extra", "ИДЕНТИФИКАТОР",
     "Часть лабораторного термина ИЛ-6 ошибочно принята за идентификатор."),
)

REASON = {
    "missed": "пропуск",
    "boundary": "неверная граница",
    "wrong_type": "неверный тип",
    "extra": "ложное срабатывание",
}
SYSTEM = {"regex": "Правила", "scibert": "SciBERT", "rubert": "RuBERT"}


def build_gallery(data_path, report_dir):
    corpus = {record["id"]: record for record in load_corpus(data_path)}
    data_sha = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    results = {}
    for system, split, *_ in CASES:
        key = (system, split)
        if key not in results:
            name = f"{system}-{split}.json"
            result = json.loads((Path(report_dir) / name).read_text(encoding="utf-8"))
            if result["data_sha256"] != data_sha:
                raise ValueError(f"Corpus hash differs in {name}")
            results[key] = result

    lines = [
        "# Галерея обезличенных ошибок",
        "",
        "Ниже ровно 12 наблюдавшихся ошибок на полностью синтетическом корпусе: "
        "девять из тестовой и три из проверочной части. Каждая запись найдена "
        "в сохранённом результате соответствующей системы. Для публикации скрыты все эталонные и ошибочно предсказанные диапазоны. Галерея показывает "
        "замаскированный фрагмент; исходные синтетические записи и точные "
        "символьные позиции хранятся в корпусе и машинных результатах.",
        "",
    ]
    for index, (system, split, record_id, reason, kind, note) in enumerate(CASES, 1):
        record = corpus[record_id]
        if record["split"] != split or not record_id.startswith(("SYN-", "NEG-")):
            raise ValueError(f"Unexpected record in {record_id}")
        matches = [
            error for error in results[(system, split)]["errors"]
            if error["record_id"] == record_id
            and error["reason"] == reason
            and error.get("gold", error.get("predicted"))["type"] == kind
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one saved error for {record_id} / {kind}")
        error = matches[0]
        spans = [*record["entities"]]
        if "predicted" in error:
            spans.append(error["predicted"])
        masked = mask_text(record["text"], spans)
        for span in record["entities"]:
            if span["text"] in masked and len(span["text"]) > 1:
                raise ValueError(f"Gold value remains in gallery for {record_id}")
        if "predicted" in error:
            predicted = error["predicted"]
            if predicted["text"] in masked and len(predicted["text"]) > 1:
                raise ValueError(f"Predicted value remains in gallery for {record_id}")
        masked = masked.replace("\n", "<br>").replace("|", "\\|")
        gold_label = f"[{error['gold']['type']}]" if "gold" in error else "нет"
        predicted_label = (f"[{error['predicted']['type']}]"
                           if "predicted" in error else "нет")
        lines.extend([
            f"## {index}. {SYSTEM[system]} — {REASON[reason]} ({split})",
            "",
            f"Запись: {record_id}. Замаскированный текст: {masked}",
            "",
            f"Эталон: {gold_label}; предсказание: {predicted_label}. {note}",
            "",
        ])

    lines.extend([
        "## Диагностика причин и границ",
        "",
        "- Редкий топоним «Петрозаводск» в пункте 7 разбивается закреплённым "
        "токенизатором SciBERT на 10 подтокенов, а токенизатором RuBERT — на один. "
        "Это наблюдение совместимо с ошибками SciBERT на местах, но само по себе "
        "не доказывает их причину.",
        "- Неоднозначное число 87 в отрицательной записи CD-87 не является возрастом; "
        "пункт 8 показывает ложное срабатывание на техническом маркере.",
        "- В пункте 3 правила пропустили формат учебного полиса, тогда как RuBERT "
        "нашёл все пять тестовых идентификаторов. Правило и модель дают разные "
        "решения на одной схеме.",
        "- Длинная синтетическая проба из 10 повторов отрицательной записи содержит "
        "160 словных токенов, 282 подтокена SciBERT и 162 подтокена RuBERT при окне 96. Подготовка "
        "выдаёт ValueError о потере слов. Это отдельная стресс-проверка, "
        "не наблюдавшаяся ошибка на коротком тестовом корпусе.",
        "- Пункт 12 — фактическое ложное срабатывание RuBERT на лабораторном "
        "термине из проверочной части. Анализ проверочной части влияет на выбор "
        "контрольной точки; тестовые метрики от этого не пересчитывались.",
        "",
        "Машинные числа этой диагностики сохраняются в reports/diagnostics.json. Галерея не является доказательством безопасного обезличивания реальных "
        "записей. Маскирование применяется к известным диапазонам; "
        "необнаруженный идентификатор остаётся риском.",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/synthetic_records.jsonl")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--output", default="reports/error-gallery.md")
    args = parser.parse_args()
    content = build_gallery(args.data, args.reports)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")
    print(f"Saved {len(CASES)} observed masked errors to {output}")


if __name__ == "__main__":
    main()