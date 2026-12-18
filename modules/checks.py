import json

import pandas as pd

from modules.config import CLASSIFIERS, ROOT

INPUT = ROOT / "research"
DATA = INPUT / "data"
REF = INPUT / "reference"
OUT = ROOT / "results" / "checks"
PARTS = ["train", "val", "test"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(name, table):
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")


def compare(actual, expected, keys):
    a = actual.set_index(keys).sort_index()
    b = expected.set_index(keys).sort_index()
    require(a.index.is_unique and b.index.is_unique, f"Дубликаты ключей {keys}")
    require(a.index.equals(b.index), f"Не совпадают ключи {keys}")
    pd.testing.assert_frame_equal(
        a[b.columns], b, check_dtype=False, atol=1e-10, rtol=1e-10
    )


def runs():
    for task in ("brand", "color", "vcor"):
        for spec in CLASSIFIERS.values():
            yield task, spec["runs"][task]


def split_table(name):
    rows = pd.read_csv(DATA / f"{name}_split.csv", dtype=str)
    require(set(rows.split) == set(PARTS), name)
    require(rows.path.is_unique and not rows.isna().any().any(), name)
    viewer = pd.read_csv(ROOT / "data" / f"{name}_split.csv", dtype=str)
    compare(rows[rows.split == "test"], viewer, ["path"])
    return rows


def check_exclusions(name, rows, excluded, labels):
    pairs = pd.read_csv(DATA / f"{name}_pairs.csv")
    require(set(pairs.path) == set(excluded.path), "Состав исключённых пар")
    require(not set(rows.path) & set(excluded.path), "Исключённый файл в выборке")
    merged = pairs.merge(excluded, on="path", validate="one_to_one")
    groups = merged.groupby("pair")
    require(groups.size().eq(2).all(), "Неполная пара")
    conflicts = groups[labels].nunique().gt(1).any(axis=1)
    merged["conflict"] = merged.pair.map(conflicts)
    save(name + "_duplicates", merged)
    return {"pairs": len(conflicts), "conflicts": int(conflicts.sum()),
            "consistent": int((~conflicts).sum()), "excluded": len(merged)}


def counts(rows, label):
    table = pd.crosstab(rows[label], rows.split)[PARTS]
    table["total"] = table.sum(axis=1)
    return table.reset_index()


#функция построения матрицы ошибок и расчёта показателей по классам
def classification(truth, predicted, labels):
    require(len(truth) > 0 and truth.index.equals(predicted.index), "Состав пар")
    require(truth.isin(labels).all() and predicted.isin(labels).all(), "Метки")
    matrix = pd.crosstab(truth, predicted).reindex(
        index=labels, columns=labels, fill_value=0
    )
    scores = []
    for label in labels:
        hits = int(matrix.at[label, label])
        total = int(matrix.loc[label].sum())
        guesses = int(matrix[label].sum())
        scores.append(dict(label=label, total=total, correct=hits,
                           precision=hits / guesses if guesses else float("nan"),
                           recall=hits / total if total else 0,
                           f1=2 * hits / (total + guesses) if total + guesses else 0))
    detail = pd.DataFrame(scores)
    return matrix, detail, detail.f1.mean()
