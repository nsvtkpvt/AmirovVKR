from functools import lru_cache

import numpy as np
from PIL import Image

from modules.config import NAMES, UI
from modules.maskview import extract, isolate
from modules.predict import Photo, open_photo


def display(answer):
    label, score = answer
    return f"{NAMES[label]} {score:.0%}"


#функция проверки уверенности классификатора при определении марки
def brand_label(answer, minimum):
    if answer[1] < minimum / 100:
        return f"{UI['reject']} ({display(answer)})"
    return display(answer)


def filtered(rows, threshold):
    return [row for row in rows if row["score"] >= threshold / 100]


def objects_for_selection(panels):
    return [(name, i) for name, items in panels.items() for i in range(1, len(items)+1)]


def scene_ids(scenes, errors, group):
    if group == "errors":
        return sorted(errors)
    if group == "mixed":
        return [i for i in scenes if scenes[i]["mixed"]]
    return [i for i in scenes if group == "all" or scenes[i]["scene"] == group]


@lru_cache(maxsize=1)
def picture(path, modified):
    return Photo(open_photo(path))


@lru_cache(maxsize=1)
def masked(photo, threshold):
    reason, mask, count = extract(photo.image, threshold)
    if mask is None:
        return reason, [photo.image], count, None
    cut = Image.fromarray(isolate(np.asarray(photo.image), mask))
    return reason, [photo.image, Image.fromarray(mask), cut], count, Photo(cut)


def classify_one(photo, box, model, tasks, minimum):
    result = [model]
    for task in tasks:
        answer = photo.answer(box, task, model)
        result.append(brand_label(answer, minimum) if task == "brand" else display(answer))
    return result


#функция обработки снимка в выбранном режиме и подготовки строк таблицы
def analyze(path, mode, detectors, models, tasks, threshold, minimum, target):
    photo = picture(path, path.stat().st_mtime_ns)
    panels = {}
    images = [photo.image]
    info = ""
    box = None
    after = None
    if mode == "segment":
        reason, images, count, after = masked(photo, threshold)
        info = UI[reason].format(count=count)
        if after is None:
            return images, panels, [], info
    if mode == "detect":
        for name in detectors:
            panels[name] = filtered(photo.objects(name), threshold)
        if target is None:
            rows = [[name, str(i), UI[obj["kind"]], f"{obj['score']:.1%}"]
                    for name, objects in panels.items() for i, obj in enumerate(objects, 1)]
            return images, panels, rows, UI["pick"] if rows else UI["none"]
        name, number = target
        obj = panels[name][number-1]
        info = f"{name} #{number}   ·   {UI[obj['kind']]} {obj['score']:.1%}"
        if obj["kind"] != "car":
            return images, panels, [], info + UI["typeonly"]
        box = tuple(obj["box"])
    rows = []
    for model in models:
        row = classify_one(photo, box, model, tasks, minimum)
        if after is not None:
            row.extend(classify_one(after, None, model, tasks, minimum)[1:])
        rows.append(row)
    return images, panels, rows, info
