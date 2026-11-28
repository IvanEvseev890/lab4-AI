"""Deterministic synthetic corpus; no source clinical records are read."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from .schema import bio_labels, tokenize, validate_spans

SEED = 2026
PLACEHOLDER_RE = re.compile(r"\{([A-Z]+)\}")
NAMES = (
    "Иванов Иван", "Петровой Анны-\nМарии", "Сидоров П. А.",
    "Смирновой Елены", "Кузнецов Артём", "Орловой Марии",
    "Зайцев Максим", "Мироновой Ольги", "Соколова Ирина",
    "Морозова Дмитрия", "Волкова Наталья", "Фёдорова Алексея",
    "Громова Вера", "Белого Романа", "Лебедева Софья", "Новикова Кирилла",
    "Егорова Алёна", "Григорьева Никиты", "Комарова Юлия",
    "Алексеевой Дарьи", "Михайлов Арсений", "Денисовой Ксении",
    "Баранов Илья", "Филипповой Татьяны", "Ковалёв Егор",
    "Павловой Оксаны", "Макаров Степан", "Борисовой Полины",
    "Васильев Антон", "Титовой Надежды", "Крылов Игорь",
    "Сергеевой Ларисы",
)
PLACES = ("г. Петрозаводск", "г. Тверь", "пос. Учебный", "г. Казань")
TEMPLATES = {
    "train": (
        (("name_date_train_a", "Пациент {NAME} поступил {DATE}."),
         ("name_date_train_b", "Выписка для {NAME} оформлена {DATE}.")),
        (("contact_train_a", "Для учебной связи указан {PHONE}, адрес {EMAIL}."),
         ("contact_train_b", "Контакты: {EMAIL}; телефон {PHONE}.")),
        (("id_place_train_a", "Полис {ID} зарегистрирован в {PLACE}."),
         ("id_place_train_b", "Адрес региона: {PLACE}; номер {ID}.")),
        (("org_age_train_a", "Организация {ORG}; возраст пациента {AGE}."),
         ("org_age_train_b", "Пациенту {AGE}, направление из {ORG}.")),
    ),
    "val": (
        (("name_date_val", "В журнале запись от {DATE}: {NAME}."),),
        (("contact_val", "Уведомление направить на {EMAIL}. Обратный звонок: {PHONE}."),),
        (("id_place_val", "Документ с номером {ID} получен из {PLACE}."),),
        (("org_age_val", "Справка от {ORG}: возраст — {AGE}."),),
    ),
    "test": (
        (("name_date_test", "Карточка осмотра — {NAME}; дата визита {DATE}."),),
        (("contact_test", "Связь после осмотра: {PHONE} / {EMAIL}."),),
        (("id_place_test", "Место обслуживания — {PLACE}. Идентификатор полиса: {ID}."),),
        (("org_age_test", "Из {ORG} поступили сведения; указано {AGE}."),),
    ),
}
NEGATIVE_TEMPLATES = {
    "train": (
        "Температура 37,2 °C, жалоб на боль нет.",
        "Пульс 87 в минуту, сатурация 98 %.",
        "Назначен контроль через 12 часов после осмотра.",
        "Показатель ТЕСТ-0000 относится к прибору, а не к полису.",
    ),
    "val": (
        "В анализе обнаружен белок ИЛ-6; повторить тест.",
        "Снижение показателя на 5-7 единиц клинически незначимо.",
        "Отрицательный результат: 0000 клеток в поле зрения.",
        "Образец № 17 передан в учебную лабораторию.",
    ),
    "test": (
        "Через 24 часа без новых жалоб; дата протокола не указана.",
        "Маркер CD-87 относится к анализу, не к возрасту.",
        "Номер прибора ТЕСТ-0000 не является номером полиса.",
        "Лабораторный показатель 90 условных единиц стабилен.",
    ),
}
TYPE_BY_PLACEHOLDER = {
    "NAME": "ИМЯ", "DATE": "ДАТА", "PHONE": "ТЕЛЕФОН",
    "EMAIL": "ПОЧТА", "ID": "ИДЕНТИФИКАТОР", "PLACE": "МЕСТО",
    "ORG": "ОРГАНИЗАЦИЯ", "AGE": "ВОЗРАСТ",
}


def render(template, values):
    parts, spans, cursor = [], [], 0
    for match in PLACEHOLDER_RE.finditer(template):
        literal = template[cursor:match.start()]
        parts.append(literal)
        value = values[match.group(1)]
        start = sum(map(len, parts))
        parts.append(value)
        spans.append({"start": start, "end": start + len(value),
                      "type": TYPE_BY_PLACEHOLDER[match.group(1)], "text": value})
        cursor = match.end()
    parts.append(template[cursor:])
    text = "".join(parts)
    spans.sort(key=lambda span: span["start"])
    return text, spans


def make_record(group_id, split, template_id, text, spans):
    validate_spans(text, spans)
    tokens = tokenize(text)
    labels = bio_labels(tokens, spans)
    return {"id": f"{group_id}-{template_id}", "group_id": group_id,
            "split": split, "template_id": template_id, "text": text,
            "entities": spans, "tokens": tokens, "bio_labels": labels}


def generate(seed=SEED):
    rng = random.Random(seed)
    positive_groups = list(range(32))
    negative_groups = list(range(8))
    rng.shuffle(positive_groups)
    rng.shuffle(negative_groups)
    positive_split = {i: ("train" if position < 22 else "val" if position < 27 else "test")
                      for position, i in enumerate(positive_groups)}
    negative_split = {i: ("train" if position < 6 else "val" if position == 6 else "test")
                      for position, i in enumerate(negative_groups)}
    records = []
    for i in range(32):
        group_id = f"SYN-{i:03d}"
        values = {
            "NAME": NAMES[i % len(NAMES)],
            "DATE": f"{1 + i % 28:02d}.{1 + i % 12:02d}.2026",
            "PHONE": f"+7 (000) 000-{i // 10:02d}-{i % 10:02d}",
            "EMAIL": f"student{i:03d}@example.org",
            "ID": f"ТЕСТ-{i:04d}",
            "PLACE": PLACES[i % len(PLACES)],
            "ORG": f"ГБУЗ «Учебная больница №{1 + i % 4}»",
            "AGE": f"{67 + i % 25} лет",
        }
        split = positive_split[i]
        for pair in range(4):
            variants = TEMPLATES[split][pair]
            template_id, template = variants[i % len(variants)]
            text, spans = render(template, values)
            records.append(make_record(group_id, split, template_id, text, spans))
    for i in range(8):
        group_id = f"NEG-{i:03d}"
        split = negative_split[i]
        for j, template in enumerate(NEGATIVE_TEMPLATES[split]):
            text = template + f" Контрольный показатель {i * 4 + j + 1}."
            records.append(make_record(group_id, split,
                                       f"negative_{split}_{j}", text, []))
    return records


def write_corpus(output_dir, seed=SEED):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = generate(seed)
    with (output_dir / "synthetic_records.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    counts = Counter(span["type"] for record in records for span in record["entities"])
    manifest = {"seed": seed, "record_count": len(records),
                "negative_count": sum(not record["entities"] for record in records),
                "entity_counts": dict(sorted(counts.items())),
                "split_counts": dict(sorted(Counter(r["split"] for r in records).items())),
                "group_split_rule": "synthetic patient/group; 22/5/5 positive and 6/1/1 negative groups",
                "template_split_rule": "disjoint literal templates and template IDs across train, val and test",
                "template_ids_by_split": {
                    part: sorted({record["template_id"] for record in records if record["split"] == part})
                    for part in ("train", "val", "test")
                },
                "source": "fully synthetic templates in src/lab04/build_data.py"}
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_corpus(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    print(json.dumps(write_corpus(args.output, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
