import argparse
from collections import Counter
from pathlib import Path

from modules.vehicles import CONFIG, TYPES, objects, summarize, write_csv
from modules.config import local_path
import torch
from PIL import Image
from torchvision.models import resnet50, inception_v3, ResNet50_Weights, Inception_V3_Weights
from ultralytics import YOLO


def load(model, path, device):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().to(device)


#функция вырезания объектов по разметке COCO и объединения их в пакеты
def batches(items):
    previous = None
    batch = []
    for image_id, ann, label, coords, path in items:
        if path != previous:
            with Image.open(path) as source:
                image = source.convert("RGB")
            previous = path
        batch.append((dict(image_id=image_id, annotation=ann, truth=label,
                           left=coords[0], top=coords[1], right=coords[2], bottom=coords[3]), image.crop(coords)))
        if len(batch) == 32:
            yield batch
            batch = []
    if batch:
        yield batch


#функция определения типа транспорта на вырезках из кадров COCO
@torch.inference_mode()
def run(folder, device):
    torch.set_num_threads(4)
    items = list(objects())
    if Counter(r[2] for r in items) != dict(car=1918, motorcycle=367, bus=283, truck=414):
        raise ValueError("Unexpected COCO counts")
    if len({r[1] for r in items}) != len(items):
        raise ValueError("Repeated annotation")
    if folder.exists():
        raise FileExistsError(folder)
    paths = {name:local_path(p) for name,p in CONFIG["models"].items()}
    res = load(resnet50(weights=None), paths["ResNet-50"], device)
    inc = load(inception_v3(weights=None, transform_input=True, init_weights=False),
               paths["Inception-v3"], device)
    yolo = YOLO(str(paths["YOLO11s-cls"].resolve(strict=True)))
    rw, iw = ResNet50_Weights.IMAGENET1K_V2, Inception_V3_Weights.IMAGENET1K_V1
    labels = rw.meta["categories"]
    if labels != iw.meta["categories"] or any(labels[i].replace(" ", "_") != yolo.names[i] for i in TYPES):
        raise ValueError("Class order mismatch")
    rows = []
    for step, batch in enumerate(batches(items)):
        photos = [p for _,p in batch]
        scores = {}
        for name,model,transform in [("ResNet-50",res,rw.transforms()),("Inception-v3",inc,iw.transforms())]:
            tensor = torch.stack([transform(img) for img in photos]).to(device)
            scores[name] = model(tensor).softmax(1)
        answers = yolo.predict(photos, imgsz=224, device=device, verbose=False, save=False, augment=False)
        scores["YOLO11s-cls"] = torch.stack([r.probs.data for r in answers])
        for name, probs in scores.items():
            if probs.shape != (len(batch),1000) or not torch.isfinite(probs).all():
                raise ValueError(name)
            values, ids = probs.max(1)
            for (record,_),key,value in zip(batch,ids.tolist(),values.tolist(),strict=True):
                rows.append(dict(**record,model=name,index=key,imagenet=labels[key],
                                 score=value,prediction=TYPES[key] if key in TYPES else "other"))
        if step % 10 == 0:
            print(len(rows)//3, "/",len(items),flush=True)
    folder.mkdir(parents=True)
    write_csv(folder/"predictions.csv",rows)
    summarize(rows, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True, choices=["cpu","cuda:0"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.device)

