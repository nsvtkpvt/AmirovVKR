import os

import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights

os.environ["YOLO_AUTOINSTALL"] = "False"
from ultralytics import YOLO, RTDETR
from modules.coco_data import ROOT

MODELS = ROOT / "models" / "pretrained"
DEVICE = "cuda:0"
IMAGE_SIZE = 640
WEIGHTS = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT


def load_model(name, options):
    if name == "yolo26l":
        return YOLO(str((MODELS / "yolo26l.pt").resolve(strict=True)))
    if name == "rtdetr-l":
        return RTDETR(str((MODELS / "rtdetr-l.pt").resolve(strict=True)))
    if name != "fasterrcnn":
        raise ValueError(f"Unknown model: {name}")

    model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, **options)
    path = MODELS / "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(DEVICE).eval()
