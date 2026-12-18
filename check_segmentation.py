import json

import pandas as pd

from modules.checks import (
    INPUT, REF, ROOT, classification, compare, read, require, runs, save, split_table,
)

DATA = INPUT / "segmentation"


#функция проверки выбора рамки автомобиля по её площади
def masks(dataset):
    info = read(DATA / f"{dataset}.json")
    images = pd.read_csv(DATA / f"{dataset}.csv")
    rows = split_table(dataset)
    test = rows[rows.split == "test"]
    require(images.path.tolist() == test.path.tolist(), dataset)
    for row in images.itertuples():
        boxes = json.loads(row.boxes)
        require(len(boxes) == row.count, row.path)
        if not boxes:
            require(row.status == "missing" and pd.isna(row.mask), row.path)
            continue
        areas = [(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in boxes]
        require(areas.count(max(areas)) == 1 and areas.index(max(areas)) == row.index,
                f"{row.path}: выбор рамки")
        require(row.status == "ok" and 0 < row.fraction <= 1, row.path)
    require(len(images) == info["total"] and images.status.eq("ok").sum() == info["accepted"]
            and images["count"].gt(1).sum() == info["multiple"], dataset)
    return images.set_index("path").sort_index()


#функция сравнения ответов до и после удаления фона
def evaluate(task, name, images):
    rows = pd.read_csv(DATA / f"{name}.csv").set_index("path").sort_index()
    compare(rows.reset_index(), images[["count", "status"]].reset_index(), ["path"])
    file = INPUT / "classification" / name / "predictions.jsonl"
    original = pd.read_json(file, lines=True, dtype=False).set_index("path").sort_index()
    require(rows.source.notna().all() and original.index.equals(rows.index)
            and rows.truth.eq(original.truth).all()
            and rows.archived.eq(original.prediction).all(), name)
    require(rows.masked.notna().eq(rows.status.eq("ok")).all(), name)
    pairs = rows[rows.status == "ok"]
    labels = read(ROOT / "results" / "classification" / name / "classes.json")
    before = pairs.source == pairs.truth
    after = pairs.masked == pairs.truth
    correct_before, correct_after = int(before.sum()), int(after.sum())
    improved = int((~before & after).sum())
    worsened = int((before & ~after).sum())
    require(correct_before + improved - worsened == correct_after, name)
    return dict(task=task, model=name.split("_", 1)[1], total=len(rows),
                paired=len(pairs), missing=len(rows) - len(pairs),
                archived_changes=(rows.archived != rows.source).sum(),
                source_correct=correct_before, masked_correct=correct_after,
                improved=improved, worsened=worsened,
                source_acc=before.mean(), masked_acc=after.mean(),
                source_f1=classification(pairs.truth, pairs.source, labels)[2],
                masked_f1=classification(pairs.truth, pairs.masked, labels)[2])


def main():
    cars, vcor = masks("cars"), masks("vcor")
    results = [evaluate(task, name, vcor if task == "vcor" else cars)
               for task, name in runs()]
    table = pd.DataFrame(results)
    expected = pd.read_csv(REF / "comparison.csv").drop(
        columns=["source_seconds", "masked_seconds"]
    )
    compare(table, expected, ["task", "model"])
    save("segmentation", table)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
