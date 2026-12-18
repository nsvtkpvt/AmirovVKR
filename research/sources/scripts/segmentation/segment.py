import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

os.environ["YOLO_AUTOINSTALL"] = "False"
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/segmentation"
WEIGHTS = ROOT / "models/pretrained/yolo26l-seg.pt"
CONF = 0.25
SIZE = 640
BATCH = 6


def largest(boxes):
    if not len(boxes):
        return None
    widths, heights = (np.asarray(boxes)[:, 2:] - np.asarray(boxes)[:, :2]).T
    if not np.isfinite(boxes).all() or min(widths) <= 0 or min(heights) <= 0:
        raise ValueError("Invalid box")
    areas = widths * heights
    winners = np.flatnonzero(areas == areas.max())
    return int(winners[0]) if len(winners) == 1 else None


def read_image(path):
    with Image.open(ROOT / "data" / path) as source:
        return np.asarray(ImageOps.exif_transpose(source).convert("RGB"))


# https://docs.ultralytics.com/guides/isolating-segmentation-objects/
def isolate(image, mask):
    if image.shape[:2] != mask.shape or mask.dtype != np.uint8 or not mask.any():
        raise ValueError("Invalid mask")
    return cv2.bitwise_and(image, image, mask=mask)


def paths(dataset, split):
    with (ROOT / "data" / f"{dataset}_split.csv").open(encoding="utf-8") as file:
        selected = [r["path"] for r in csv.DictReader(file) if r["split"] == split]
    if not selected or len(selected) != len(set(selected)):
        raise ValueError(dataset)
    return selected


def record(result, path, number, folder):
    boxes = result.boxes.xyxy.cpu().numpy()
    idx = largest(boxes)
    row = dict(path=path, count=len(boxes), status="missing" if not len(boxes) else "tie",
               mask="", index="", score="", fraction="", boxes=json.dumps(boxes.tolist()))
    if idx is not None:
        mask = result.masks.data[idx].cpu().numpy().astype(np.uint8) * 255
        if mask.shape != result.orig_shape or not mask.any():
            raise ValueError(path)
        name = f"{number:05}.png"
        if not cv2.imwrite(str(folder / name), mask, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(name)
        row.update(status="ok", mask=name, index=idx, score=float(result.boxes.conf[idx]),
                   fraction=np.count_nonzero(mask) / mask.size)
    return row


def segment(model, dataset, split):
    files = paths(dataset, split)
    folder = OUT / split / dataset
    folder.mkdir(parents=True, exist_ok=False)
    fields = ["path", "count", "status", "mask", "index", "score", "fraction", "boxes"]
    start = perf_counter()
    count = accepted = multiple = 0
    with (folder / "images.csv").open("x", encoding="utf-8", newline="") as file, ThreadPoolExecutor(4) as pool:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for batch in batched(files, BATCH):
            images = [cv2.cvtColor(a, cv2.COLOR_RGB2BGR) for a in pool.map(read_image, batch)]
            results = model.predict(images, classes=[2], conf=CONF, imgsz=SIZE, rect=False, device=0,
                                    retina_masks=True, save=False, verbose=False)
            for path, result in zip(batch, results, strict=True):
                row = record(result, path, count, folder)
                writer.writerow(row)
                accepted += row["status"] == "ok"
                multiple += row["count"] > 1
                count += 1
            if count % 300 == 0 or count == len(files):
                file.flush()
                print(split, dataset, count, len(files), accepted, multiple, round(perf_counter()-start, 1), flush=True)
    stats = dict(dataset=dataset, split=split, total=count, accepted=accepted, multiple=multiple,
                 seconds=perf_counter()-start, weights=WEIGHTS.name, confidence=CONF, size=SIZE, batch=BATCH,
                 gpu=torch.cuda.get_device_name(0), torch=torch.__version__, ultralytics=ultralytics.__version__)
    (folder / "run.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    split = sys.argv[1]
    if split not in ("val", "test"):
        raise ValueError(split)
    cv2.setNumThreads(1)
    net = YOLO(str(WEIGHTS.resolve(strict=True)))
    if net.task != "segment" or net.names[2] != "car":
        raise ValueError("Expected COCO car segmentation")
    for data in ("cars", "vcor"):
        segment(net, data, split)
