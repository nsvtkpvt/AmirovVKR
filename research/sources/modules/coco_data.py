from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "COCO"
RESULTS = ROOT / "results" / "detection"
OUTPUT = ROOT / "results" / "evaluation"

ANNOTATIONS = DATA / "annotations" / "instances_val2017.json"

MODELS = ["yolo26l", "rtdetr-l", "fasterrcnn"]

VEHICLES = ["car", "motorcycle", "bus", "truck"]

CONFIDENCE = 0.25
IOU = 0.50


def load_coco():
    coco = COCO(str(ANNOTATIONS))
    ids = sorted(coco.getImgIds())
    categories = coco.loadCats(coco.getCatIds(catNms=VEHICLES))
    names = {item["id"]: item["name"] for item in categories}
    if len(ids) != 5000 or set(names.values()) != set(VEHICLES):
        raise ValueError("Expected COCO val2017 with all four vehicle categories")
    return coco, ids, names


def get_scenes(coco, image_ids, category_ids):
    scenes = {}
    for image_id in image_ids:
        ids = coco.getAnnIds(imgIds=[image_id], catIds=category_ids)
        objects = coco.loadAnns(ids)
        if not objects:
            scene = "empty"
        elif any(item["iscrowd"] for item in objects):
            scene = "crowd"
        elif len(objects) == 1:
            scene = "single"
        else:
            scene = "multiple"
        kinds = {item["category_id"] for item in objects}
        scenes[image_id] = {"scene": scene, "mixed": len(kinds) > 1}
    return scenes


def match_boxes(coco, predictions, category_ids, single_threshold):
    evaluation = COCOeval(coco, coco.loadRes(predictions), "bbox")
    evaluation.params.imgIds = sorted(coco.getImgIds())
    evaluation.params.catIds = sorted(category_ids)
    if single_threshold:
        evaluation.params.iouThrs = np.array([IOU])
    evaluation.evaluate()
    return evaluation


def match_at_50(coco, name, category_ids):
    path = RESULTS / f"{name}.json"
    return match_boxes(coco, str(path), category_ids, single_threshold=True)


def all_sizes(evaluation):
    # COCO повторяет результаты отдельно для разных диапазонов площади.
    area = evaluation.params.areaRng[0]
    for item in evaluation.evalImgs:
        if item is not None and item["aRng"] == area:
            yield item


def calculate_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan

    denominator = 2 * tp + fp + fn

    f1 = 2 * tp / denominator if denominator else np.nan

    return {"TP": tp, "FP": fp, "FN": fn, "Precision": precision, "Recall": recall, "F1": f1}
