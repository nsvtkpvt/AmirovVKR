from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from modules import vehicles
from modules.checks import OUT, compare, require, save


#функция проверки типа транспорта по ответам классификаторов ImageNet
def main():
    answers = pd.read_csv(vehicles.OUTPUT / "predictions.csv")
    require(set(answers.model) == set(vehicles.CONFIG["models"]), "Модели ImageNet")
    expected = pd.DataFrame(
        [(image, ann, label, *box) for image, ann, label, box, _ in vehicles.objects()],
        columns=["image_id", "annotation", "truth", "left", "top", "right", "bottom"]
    )
    predicted = answers["index"].map(vehicles.TYPES).fillna("other")
    require(predicted.eq(answers.prediction).all(), "Группировка ImageNet")
    require(answers["index"].isin(range(1000)).all(), "Индекс ImageNet")
    answers["prediction"] = predicted
    for model, rows in answers.groupby("model", sort=False):
        compare(rows, expected, ["annotation"])
    keys = {"metrics": ["model", "label"], "matrix": ["model", "truth"],
            "summary": ["model"]}
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as folder:
        vehicles.summarize(answers.to_dict("records"), Path(folder))
        for name, columns in keys.items():
            table = pd.read_csv(Path(folder) / f"{name}.csv")
            compare(table, pd.read_csv(vehicles.OUTPUT / f"{name}.csv"), columns)
            save("imagenet_" + name, table)
    groups = pd.Series(vehicles.TYPES).rename_axis("index").reset_index(name="type")
    save("imagenet_groups", groups)


if __name__ == "__main__":
    main()
