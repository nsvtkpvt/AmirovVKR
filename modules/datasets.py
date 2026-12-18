import csv
from functools import lru_cache

from modules.config import DATASETS, NAMES, UI, local_path

EXT = {".jpg", ".jpeg", ".png", ".webp"}


def files(folder):
    photos = (p for p in folder.iterdir() if p.suffix.lower() in EXT and p.is_file())
    return sorted(photos, key=lambda p: p.name.lower())


#функция получения списка фотографий и доступных меток выбранного набора
@lru_cache(maxsize=len(DATASETS))
def read_index(name):
    spec = DATASETS[name]
    folder = local_path(spec["path"])
    labels = {}
    if spec["type"] == "csv":
        with local_path(spec["index"]).open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row["split"] != spec["split"]:
                    continue
                path = (folder / row["path"]).resolve()
                if not path.is_relative_to(folder) or path in labels or not path.is_file():
                    raise ValueError(row["path"])
                labels[path] = " · ".join(
                    NAMES[row[key]] for key in ("brand", "color_group") if key in row
                )
        paths = list(labels)
    else:
        paths = files(folder)
    if not paths:
        raise ValueError(f"{name}: {UI['noimages']}")
    return paths, labels
