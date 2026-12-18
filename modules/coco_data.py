from modules.config import COCO_DATA, ROOT, local_path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

DATA = local_path(COCO_DATA["path"])
RESULTS = ROOT / "results" / "detection"
OUTPUT = ROOT / "results" / "evaluation"
ANNOTATIONS = local_path(COCO_DATA["annotations"])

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


#функция группировки кадров по количеству и типам транспортных средств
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


def match_at_50(coco, name, category_ids):
    path = RESULTS / f"{name}.json"
    evaluation = COCOeval(coco, coco.loadRes(str(path)), "bbox")
    evaluation.params.imgIds = sorted(coco.getImgIds())
    evaluation.params.catIds = sorted(category_ids)
    evaluation.params.iouThrs = np.array([IOU])
    evaluation.evaluate()
    return evaluation


def all_sizes(evaluation):
    # COCO повторяет результаты отдельно для разных диапазонов площади.
    area = evaluation.params.areaRng[0]
    for item in evaluation.evalImgs:
        if item is not None and item["aRng"] == area:
            yield item
