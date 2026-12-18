from functools import lru_cache
from math import ceil

import torch
from PIL import Image, ImageOps
from torchvision.models import inception_v3, resnet50
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
)
from torchvision.transforms.functional import normalize, to_tensor
from ultralytics import RTDETR, YOLO
from ultralytics.nn.tasks import ClassificationModel

from modules.config import CLASSIFIERS, DETECTORS, NAMES, local_path, read_json

TYPES = ("car", "truck", "bus", "motorcycle")


def yolo_classifier(path, count):
    model = YOLO(str(path.resolve(strict=True))).model.float()
    ClassificationModel.reshape_outputs(model, count)
    return model


def open_photo(path):
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@lru_cache(maxsize=len(DETECTORS))
def detector(name):
    spec = DETECTORS[name]
    weights = local_path(spec["weights"]).resolve(strict=True)
    if spec["type"] == "yolo":
        return YOLO(str(weights))
    if spec["type"] == "rtdetr":
        return RTDETR(str(weights))
    if spec["type"] == "fasterrcnn":
        model = fasterrcnn_resnet50_fpn_v2(
            weights=None, weights_backbone=None,
            box_score_thresh=0.001, box_detections_per_img=300
        )
        model.load_state_dict(state(weights))
        return model.eval()
    raise ValueError(spec["type"])


#функция обнаружения транспортных средств на фотографии
@torch.inference_mode()
def detect(image, name):
    model = detector(name)
    if DETECTORS[name]["type"] == "fasterrcnn":
        out = model([to_tensor(image)])[0]
        names = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"]
        boxes, scores, labels = out["boxes"], out["scores"], out["labels"]
    else:
        result = model.predict(image, device="cpu", imgsz=640, conf=0.001,
                               max_det=300, save=False, verbose=False)[0]
        names = result.names
        boxes, scores, labels = result.boxes.xyxy, result.boxes.conf, result.boxes.cls

    for box, score, label in zip(boxes.tolist(), scores.tolist(), labels.tolist(), strict=True):
        kind = names[int(label)]
        if kind in TYPES:
            yield kind, score, box


#функция загрузки весов классификатора и списка классов
@lru_cache(maxsize=sum(len(item["runs"]) for item in CLASSIFIERS.values()))
def classifier(task, name):
    spec = CLASSIFIERS[name]
    run = spec["runs"][task]
    classes = read_json(f"results/classification/{run}/classes.json")
    if not classes or len(set(classes)) != len(classes) or not set(classes) <= NAMES.keys():
        raise ValueError(f"Invalid classes: {run}")
    if spec["type"] == "resnet50":
        model = resnet50(weights=None, num_classes=len(classes))
    elif spec["type"] == "inception":
        model = inception_v3(weights=None, aux_logits=False, init_weights=False,
                             transform_input=True, num_classes=len(classes))
    elif spec["type"] == "yolo":
        model = yolo_classifier(local_path(spec["base"]), len(classes))
    else:
        raise ValueError(spec["type"])
    model.load_state_dict(state(local_path(f"models/trained/{run}/best.pth")))
    return model.eval(), classes


#функция изменения размера снимка и преобразования его в тензор
def prepare(image, size, is_yolo):
    tensor = to_tensor(image.resize((size, size), Image.Resampling.BILINEAR))
    if not is_yolo:
        tensor = normalize(tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    return tensor.unsqueeze(0)


#функция выбора наиболее вероятного класса
@torch.inference_mode()
def classify(tensor, task, name):
    model, classes = classifier(task, name)
    is_yolo = CLASSIFIERS[name]["type"] == "yolo"
    result = model(tensor)
    probabilities = result[0] if is_yolo else result.softmax(1)
    confidence, index = probabilities[0].max(0)
    return classes[index.item()], confidence.item()


class Photo:
    def __init__(self, image):
        self.image = image
        self.boxes = {}
        self.answers = {}
        self.inputs = {}

    def objects(self, detector_name):
        if detector_name not in self.boxes:
            self.boxes[detector_name] = [
                dict(kind=kind, score=score, box=box)
                for kind, score, box in detect(self.image, detector_name)
            ]
        return self.boxes[detector_name]

    #функция подготовки всего снимка или вырезки по рамке для классификации
    def input_for(self, box, name):
        spec = CLASSIFIERS[name]
        size = spec["size"]
        is_yolo = spec["type"] == "yolo"
        key = box, size, is_yolo
        if key not in self.inputs:
            image = self.image
            if box is not None:
                x, y, right, bottom = box
                image = image.crop((int(x), int(y), min(image.width, ceil(right)),
                                    min(image.height, ceil(bottom))))
            self.inputs[key] = prepare(image, size, is_yolo)
        return self.inputs[key]

    def answer(self, box, task, model):
        key = box, task, model
        if key not in self.answers:
            self.answers[key] = classify(self.input_for(box, model), task, model)
        return self.answers[key]
