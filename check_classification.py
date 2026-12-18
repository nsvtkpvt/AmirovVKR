import numpy as np
import pandas as pd

from modules.checks import (
    INPUT, REF, ROOT, classification, compare, read, require, runs, save, split_table,
)


#функция выбора эпохи с наименьшими потерями на валидационной выборке
def checkpoint(folder):
    epochs = pd.DataFrame(read(folder / "epochs.json"))
    require(epochs.epoch.tolist() == list(range(1, 26)), "Интервал эпох")
    require(np.isfinite(epochs[["val_loss", "val_acc", "seconds"]]).all().all(), folder)
    best = epochs.loc[epochs.val_loss.idxmin()]
    maximum = epochs.val_acc.max()
    ties = epochs.loc[epochs.val_acc == maximum, "epoch"]
    return dict(best=int(best.epoch), loss=best.val_loss, val_at_best=best.val_acc,
                maximum=maximum, max_epochs=", ".join(ties.astype(str)),
                seconds=epochs.seconds.sum())


#функция сверки ответов классификатора с разметкой тестовых снимков
def evaluate(task, name):
    folder = INPUT / "classification" / name
    config = read(folder / "settings.json")
    model = config["model"]
    require(name == f"{task}_{model}" and task == config["task"], name)
    dataset = "vcor" if task == "vcor" else "cars"
    rows = split_table(dataset)
    require(config["dataset"] == dataset and rows.split.value_counts().to_dict()
            == config["counts"], name)
    label = "brand" if task == "brand" else "color_group"
    classes = read(ROOT / "results" / "classification" / name / "classes.json")
    require(sorted(rows[label].unique()) == classes, name)
    test = rows[rows.split == "test"].set_index("path")
    answers = pd.read_json(folder / "predictions.jsonl", lines=True, dtype=False)
    require(answers.run.eq(name).all() and answers.split.eq("test").all(), name)
    answers = answers.set_index("path").sort_index()
    require(answers.index.is_unique, f"{name}: повторный ответ")
    test = test.sort_index()
    require(answers.index.equals(test.index) and answers.truth.eq(test[label]).all(),
            f"{name}: фото или эталонная метка")
    matrix, detail, macro = classification(answers.truth, answers.prediction, classes)
    ref = read(REF / f"{name}.json")
    selected = checkpoint(folder)
    require(selected["best"] == ref["best_epoch"], f"{name}: эпоха")
    require(matrix.values.tolist() == ref["test"]["confusion"], f"{name}: матрица")
    correct = answers.truth == answers.prediction
    save(name + "_matrix", matrix.reset_index())
    if dataset == "cars":
        by_model = test.assign(correct=correct).groupby(["brand", "model"])
        summary = by_model.correct.agg(["size", "sum", "mean"])
        summary.columns = ["total", "correct", "accuracy"]
        summary["errors"] = summary.total - summary.correct
        save(name + "_cars", summary.reset_index())
    detail["train"] = detail.label.map(rows[rows.split == "train"][label].value_counts())
    detail["task"] = task
    detail["model"] = model
    result = dict(task=task, model=model, total=len(test), correct=int(correct.sum()),
                  accuracy=correct.mean(), macro_f1=macro, **selected,
                  test_seconds=ref["test_seconds"])
    return result, detail.rename(columns={"total": "test"})


def main():
    summary, details, settings = [], [], []
    for task, name in runs():
        result, detail = evaluate(task, name)
        summary.append(result)
        details.append(detail)
        folder = INPUT / "classification" / name
        config = read(folder / "settings.json")
        config.pop("counts")
        settings.append({**config, **read(folder / "environment.json")})
    table = pd.DataFrame(summary)
    compare(table, pd.read_csv(REF / "summary.csv"), ["task", "model"])
    scores = pd.concat(details)
    compare(scores, pd.read_csv(REF / "class_metrics.csv"), ["task", "model", "label"])
    save("classification", table)
    save("class_metrics", scores)
    save("settings", pd.DataFrame(settings))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
