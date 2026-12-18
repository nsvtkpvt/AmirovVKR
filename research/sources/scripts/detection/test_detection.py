import sys
from pathlib import Path

import csv
import json
import subprocess

from time import perf_counter

import torch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modules.coco_data import DATA, RESULTS, MODELS as DETECTORS, load_coco
from modules.detectors import DEVICE, IMAGE_SIZE, WEIGHTS, load_model

CONFIDENCE = 0.001
MAX_DETECTIONS = 300
WARMUP = 10


# Распознавание объектов

def predict(model, name, image, transform):
    if name == "fasterrcnn":
        tensor = transform(image).to(DEVICE)

        result = model([tensor])[0]

        boxes = result["boxes"].cpu().tolist()
        scores = result["scores"].cpu().tolist()
        labels = result["labels"].cpu().tolist()

    else:
        result = model.predict(
            source=image,
            device=0,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            max_det=MAX_DETECTIONS,
            quantize=32,
            verbose=False,
            save=False
        )[0]

        detections = result.boxes.cpu()

        boxes = detections.xyxy.tolist()
        scores = detections.conf.tolist()
        labels = detections.cls.tolist()

    return boxes, scores, labels


# Загрузка изображения

def load_image(info):
    path = DATA / "val2017" / info["file_name"]

    with Image.open(path) as source:
        image = source.convert("RGB")

    return image


# Преобразование результатов в формат COCO

def format_predictions(image_id, output, names, categories):
    boxes, scores, labels = output

    predictions = []

    for box, score, label in zip(boxes, scores, labels, strict=True):
        category = names[int(label)]

        if category not in categories:
            continue

        x1, y1, x2, y2 = box

        predictions.append({
            "image_id": image_id,
            "category_id": categories[category],
            "bbox": [
                x1,
                y1,
                x2 - x1,
                y2 - y1
            ],
            "score": score
        })

    return predictions


# Основной эксперимент

@torch.inference_mode()
def run_test(name):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    RESULTS.mkdir(parents=True, exist_ok=True)

    predictions_path = RESULTS / f"{name}.json"
    statistics_path = RESULTS / f"{name}.csv"

    if predictions_path.exists() or statistics_path.exists():
        raise FileExistsError(f"Results already exist: {name}")

    print("\nModel:", name)
    print("GPU:", torch.cuda.get_device_name(0))

    coco, image_ids, labels = load_coco()
    images = coco.loadImgs(image_ids)
    categories = {label: key for key, label in labels.items()}
    model = load_model(name, {"box_score_thresh": CONFIDENCE, "box_detections_per_img": MAX_DETECTIONS})

    transform = WEIGHTS.transforms()

    if name == "fasterrcnn":
        names = WEIGHTS.meta["categories"]
    else:
        names = model.names

    predictions = []
    statistics = []

    # Прогрев модели
    print("Warmup...")

    for info in images[:WARMUP]:
        image = load_image(info)
        predict(model, name, image, transform)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    print("Testing...")

    total = len(images)
    start_total = perf_counter()

    for index, info in enumerate(images, 1):
        image = load_image(info)

        torch.cuda.synchronize()
        start = perf_counter()

        output = predict(model, name, image, transform)

        torch.cuda.synchronize()

        elapsed = (perf_counter() - start) * 1000

        objects = format_predictions(info["id"], output, names, categories)

        predictions.extend(objects)

        statistics.append({
            "image_id": info["id"],
            "time_ms": elapsed,
            "detections": len(objects)
        })

        if index % 100 == 0:
            duration = perf_counter() - start_total

            remaining = (duration / index * (total - index) / 60)

            print(
                f"{index}/{total} "
                f"({index / total:.1%}) | "
                f"{remaining:.1f} min",
                flush=True
            )

    total_time = perf_counter() - start_total

    memory = torch.cuda.max_memory_allocated() / 1024**2

    average = sum(item["time_ms"] for item in statistics) / total

    fps = 1000 / average

    # Сохранение результатов
    with predictions_path.open("x", encoding="utf-8") as file:
        json.dump(predictions, file, indent=4)

    with statistics_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["image_id", "time_ms", "detections"])

        writer.writeheader()
        writer.writerows(statistics)

    summary = {
        "model": name,
        "gpu": torch.cuda.get_device_name(0),
        "images": total,
        "confidence": CONFIDENCE,
        "warmup": WARMUP,
        "mean_time_ms": average,
        "fps": fps,
        "peak_allocated_mib": memory,
        "total_time_seconds": total_time
    }

    summary_path = RESULTS / f"{name}_summary.json"

    with summary_path.open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nCompleted:", name)
    print(f"Average: {average:.2f} ms")
    print(f"FPS: {fps:.2f}")
    print(f"Peak memory: {memory:.2f} MiB")
    print(f"Total time: {total_time / 60:.2f} min")


# Последовательный запуск моделей

if __name__ == "__main__":
    if len(sys.argv) == 1:
        for detector in DETECTORS:
            subprocess.run([sys.executable, __file__, detector], check=True)

    elif len(sys.argv) == 2:
        run_test(sys.argv[1])

    else:
        raise ValueError("Invalid arguments")
