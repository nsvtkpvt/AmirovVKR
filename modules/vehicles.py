import csv
from collections import Counter
from math import floor, ceil

from modules.config import local_path, read_json
from modules.coco_data import DATA, VEHICLES, load_coco

CONFIG = read_json("vehicles.json")
OUTPUT = local_path(CONFIG["results"])
GROUPS = CONFIG["groups"]
TYPES = {i: name for name, ids in GROUPS.items() for i in ids}
if set(GROUPS) != set(VEHICLES) or len(TYPES) != sum(map(len, GROUPS.values())):
    raise ValueError("Invalid vehicle groups")


def box(bounds, width, height):
    x, y, w, h = bounds
    left, top = max(0, floor(x)), max(0, floor(y))
    right, bottom = min(width, ceil(x+w)), min(height, ceil(y+h))
    if w <= 0 or h <= 0 or left >= right or top >= bottom:
        raise ValueError(bounds)
    return left, top, right, bottom


#функция отбора отдельных объектов COCO без групповых областей
def objects():
    coco, ids, names = load_coco()
    for image_id in ids:
        info = coco.imgs[image_id]
        for ann in sorted(coco.imgToAnns[image_id], key=lambda a: a["id"]):
            if ann["category_id"] not in names or ann["iscrowd"]:
                continue
            bounds = box(ann["bbox"], info["width"], info["height"])
            yield image_id, ann["id"], names[ann["category_id"]], bounds, DATA / info["file_name"]


#функция расчёта показателей по типам транспорта
def metrics(rows):
    counts = Counter((r["truth"], r["prediction"]) for r in rows)
    per_class = []
    for label in VEHICLES:
        hits = counts[label, label]
        total = sum(v for (a, b), v in counts.items() if a == label)
        guessed = sum(v for (a, b), v in counts.items() if b == label)
        per_class.append(dict(label=label, total=total, predicted=guessed, correct=hits,
                              precision=hits/guessed if guessed else None, recall=hits/total,
                              f1=2*hits/(total+guessed)))
    return per_class, counts


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, folder):
    summary, matrix, details = [], [], []
    for model in CONFIG["models"]:
        selected = [r for r in rows if r["model"] == model]
        scores, counts = metrics(selected)
        correct = sum(s["correct"] for s in scores)
        other = sum(r["prediction"] == "other" for r in selected)
        summary.append(dict(model=model, total=len(selected), correct=correct, other=other,
                            accuracy=correct/len(selected), macro_f1=sum(s["f1"] for s in scores)/4))
        for s in scores:
            details.append(dict(model=model, **s))
            label = s["label"]
            matrix.append(dict(model=model, truth=label,
                               **{k:counts[label,k] for k in VEHICLES+["other"]}))
    write_csv(folder/"metrics.csv", details)
    write_csv(folder/"matrix.csv", matrix)
    write_csv(folder/"summary.csv", summary)
    for result in summary:
        print(result)

