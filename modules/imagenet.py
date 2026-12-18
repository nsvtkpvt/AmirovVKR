import json
from functools import lru_cache

from modules.config import DATASETS, UI, local_path, read_json
from modules.predict import open_photo
from modules.vehicles import TYPES

META = read_json("results/imagenet/metadata.json")
TEXT = read_json("results/imagenet/ui.json")
FOLDERS = {name: local_path(DATASETS[name]["path"]) for name in ("MAD-Cars", "VCoR")}


def key(dataset, path):
    return path.relative_to(FOLDERS[dataset]).as_posix()


@lru_cache(maxsize=1)
def records():
    answers = {}
    with local_path("results/imagenet/predictions.jsonl").open(encoding="utf-8-sig") as file:
        for line in file:
            row = json.loads(line)
            path = row["path"]
            if row["split"] != "test" or path in answers:
                raise ValueError(path)
            answers[path] = row["ids"], row["scores"]
    return answers


#функция вывода одного или пяти ответов каждой сети на фотографию
def frame(dataset, path, five):
    ids, scores = records()[key(dataset, path)]
    models, names = META["models"], META["names"]
    rows = []
    if five:
        columns = ["#", *models]
        for rank in range(5):
            values = [f"{labels[idx[rank]]}  {score[rank]:.1%}"
                      for labels, idx, score in zip(names, ids, scores, strict=True)]
            rows.append([rank + 1, *values])
    else:
        columns = UI["vehiclecols"][:-1]
        for model, labels, idx, score in zip(models, names, ids, scores, strict=True):
            kind = TYPES.get(idx[0], "other")
            rows.append([model, labels[idx[0]], f"{score[0]:.1%}", UI[kind]])
    return [open_photo(path)], {}, rows, columns
