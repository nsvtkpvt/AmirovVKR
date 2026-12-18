import json
import os
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "False"
os.environ["YOLO_OFFLINE"] = "True"
ROOT = Path(__file__).resolve().parents[1]


#функция проверки пути к файлу внутри папки программы
def local_path(value):
    path = Path(value)
    target = (ROOT / path).resolve()
    if path.anchor or not target.is_relative_to(ROOT):
        raise ValueError(f"Expected a relative project path: {value}")
    return target


def read_json(path):
    return json.loads(local_path(path).read_text(encoding="utf-8-sig"))


TASKS = {"brand", "color", "vcor"}


def fields(item, keys):
    expected = set(keys.split())
    if not isinstance(item, dict) or set(item) != expected:
        raise ValueError(f"Expected fields: {keys}")
    for key, value in item.items():
        if isinstance(value, str) and not value.strip():
            raise ValueError(f"Empty field: {key}")


#функция проверки настроек нейронных сетей
def validate_models(config):
    fields(config, "detectors classifiers segmentation")
    for group in ("detectors", "classifiers"):
        if not isinstance(config[group], dict) or not config[group]:
            raise ValueError(group)
    for name, spec in config["detectors"].items():
        fields(spec, "type weights")
        if spec["type"] not in ("yolo", "rtdetr", "fasterrcnn"):
            raise ValueError(name)
        local_path(spec["weights"])
    for name, spec in config["classifiers"].items():
        yolo = spec.get("type") == "yolo"
        fields(spec, "type size runs base" if yolo else "type size runs")
        if spec["type"] not in ("yolo", "resnet50", "inception"):
            raise ValueError(name)
        if type(spec["size"]) is not int or spec["size"] < 1:
            raise ValueError(name)
        if yolo:
            local_path(spec["base"])
        fields(spec["runs"], "brand color vcor")
        for run in spec["runs"].values():
            if Path(run).name != run or run == "..":
                raise ValueError(run)
    mask = config["segmentation"]
    fields(mask, "name weights size car_id")
    local_path(mask["weights"])
    for key, minimum in (("size", 1), ("car_id", 0)):
        if type(mask[key]) is not int or mask[key] < minimum:
            raise ValueError(key)


def validate_sources(config):
    fields(config, "examples datasets")
    local_path(config["examples"])
    extra = {"folder": "", "csv": "index split", "coco": "annotations initial_id predictions"}
    for name, spec in config["datasets"].items():
        kind = spec["type"]
        if kind not in extra:
            raise ValueError(name)
        fields(spec, "type path tasks " + extra[kind])
        tasks = spec["tasks"]
        if not isinstance(tasks, list) or not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= TASKS:
            raise ValueError(f"Invalid tasks: {name}")
        if not local_path(spec["path"]).is_dir():
            raise FileNotFoundError(spec["path"])
        if kind == "csv":
            local_path(spec["index"])
        if kind == "coco":
            local_path(spec["annotations"])
            if type(spec["initial_id"]) is not int or spec["initial_id"] < 0:
                raise ValueError(name)
            for run in spec["predictions"].values():
                if not run or Path(run).name != run:
                    raise ValueError(run)


models = read_json("models.json")
sources = read_json("datasets.json")
validate_models(models)
validate_sources(sources)
DETECTORS = models["detectors"]
CLASSIFIERS = models["classifiers"]
SEGMENTATION = models["segmentation"]
EXAMPLE = local_path(sources["examples"])
DATASETS = sources["datasets"]
COCO_NAME, = [name for name, spec in DATASETS.items() if spec["type"] == "coco"]
COCO_DATA = DATASETS[COCO_NAME]
UI = read_json("modules/ui.json")
NAMES = read_json("modules/labels.json")
