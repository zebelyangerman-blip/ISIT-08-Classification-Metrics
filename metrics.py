"""Три задания по метрикам бинарной классификации из ЭИОС."""

import csv
import json
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ConfusionCounts:
    """Положительный класс 1 означает «клиент ушёл»."""

    tp: int
    fp: int
    tn: int
    fn: int


def confusion_counts(y_true, y_pred):
    """Посчитать TP, FP, TN, FN, проверив бинарные метки и размеры."""
    actual, predicted = list(y_true), list(y_pred)
    if not actual:
        raise ValueError("Выборка не должна быть пустой.")
    if len(actual) != len(predicted):
        raise ValueError("Число фактических и предсказанных меток должно совпадать.")
    if any(label not in (0, 1) for label in actual + predicted):
        raise ValueError("Допустимы только бинарные метки 0 и 1.")
    return ConfusionCounts(
        tp=sum(a == 1 and p == 1 for a, p in zip(actual, predicted)),
        fp=sum(a == 0 and p == 1 for a, p in zip(actual, predicted)),
        tn=sum(a == 0 and p == 0 for a, p in zip(actual, predicted)),
        fn=sum(a == 1 and p == 0 for a, p in zip(actual, predicted)),
    )


def exact_metrics(counts):
    """Вернуть точные дроби; None означает неопределённое отношение 0/0."""
    def divide(numerator, denominator):
        return Fraction(numerator, denominator) if denominator else None

    tp, fp, tn, fn = counts.tp, counts.fp, counts.tn, counts.fn
    if any(not isinstance(n, int) or n < 0 for n in (tp, fp, tn, fn)):
        raise ValueError("Элементы матрицы ошибок должны быть неотрицательными целыми.")
    if tp + fp + tn + fn == 0:
        raise ValueError("Матрица ошибок не должна быть пустой.")
    return {
        "accuracy": divide(tp + tn, tp + fp + tn + fn),
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
    }


def load_predictions(path=ROOT / "data" / "predictions.csv"):
    """Прочитать пять строк исходной таблицы без изменения их значений."""
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return [
        {key: int(row[key]) for key in ("client_id", "y_true", "y_pred")}
        for row in rows
    ]


def main():
    rows = load_predictions()
    actual = [row["y_true"] for row in rows]
    predicted = [row["y_pred"] for row in rows]
    counts = confusion_counts(actual, predicted)
    values = exact_metrics(counts)
    print("Модуль 7. Метрики качества классификации")
    print("Положительный класс: 1 — клиент ушёл.")
    print("Клиент | Факт | Прогноз | Исход")
    for row in rows:
        pair = (row["y_true"], row["y_pred"])
        outcome = {(1, 1): "TP", (0, 1): "FP", (0, 0): "TN", (1, 0): "FN"}[pair]
        print(f'{row["client_id"]:6} | {pair[0]:4} | {pair[1]:7} | {outcome}')
    print(f"TP={counts.tp}; FP={counts.fp}; TN={counts.tn}; FN={counts.fn}")
    for label, value in values.items():
        print(f"{label}: {value} = {float(value):.6f} = {float(value):.2%}")
    print("Задание 1: верно классифицированы 4 клиента из 5.")
    print("Задание 2: найдены оба ушедших клиента; клиенту № 4 предложена лишняя скидка.")
    print("Задание 3: F1=4/5. Она совпала с Accuracy только для этой таблицы.")

    # Независимое сопоставление с библиотечной реализацией.
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    reference = {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, pos_label=1),
        "recall": recall_score(actual, predicted, pos_label=1),
        "f1": f1_score(actual, predicted, pos_label=1),
    }
    for name, expected in reference.items():
        assert abs(float(values[name]) - expected) < 1e-12
    print("Все четыре результата совпали с scikit-learn.")
    result = {
        "source": "Таблица задания «Метрики качества классификации» из ЭИОС",
        "positive_class": 1,
        "rows": rows,
        "confusion_counts": asdict(counts),
        "exact": {name: str(value) for name, value in values.items()},
        "values": {name: float(value) for name, value in values.items()},
        "sklearn_match": True,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
