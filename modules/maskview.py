from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO

from modules.config import SEGMENTATION, local_path


#функция поиска единственной рамки с наибольшей площадью
def largest(boxes):
    if not len(boxes):
        return None
    widths, heights = (np.asarray(boxes)[:, 2:] - np.asarray(boxes)[:, :2]).T
    if not np.isfinite(boxes).all() or min(widths) <= 0 or min(heights) <= 0:
        raise ValueError("Invalid box")
    areas = widths * heights
    winners = np.flatnonzero(areas == areas.max())
    return int(winners[0]) if len(winners) == 1 else None


# https://docs.ultralytics.com/guides/isolating-segmentation-objects/
def isolate(image, mask):
    if image.shape[:2] != mask.shape or mask.dtype != np.uint8 or not mask.any():
        raise ValueError("Invalid mask")
    return cv2.bitwise_and(image, image, mask=mask)


@lru_cache(maxsize=1)
def segmenter():
    model = YOLO(str(local_path(SEGMENTATION["weights"]).resolve(strict=True)))
    if model.task != "segment" or model.names[SEGMENTATION["car_id"]] != "car":
        raise ValueError("Expected COCO car segmentation")
    return model


#функция получения маски выбранного автомобиля
def extract(photo, threshold):
    image = cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2BGR)
    result = segmenter().predict(image, classes=[SEGMENTATION["car_id"]],
                                 conf=threshold / 100, imgsz=SEGMENTATION["size"], rect=False,
                                 retina_masks=True, device="cpu", save=False, verbose=False)[0]
    boxes = result.boxes.xyxy.cpu().numpy()
    index = largest(boxes)
    if index is None:
        return ("tie" if len(boxes) else "missing"), None, len(boxes)
    mask = result.masks.data[index].cpu().numpy().astype(np.uint8) * 255
    return "ok", mask, len(boxes)


def draw_masks(grid, images, captions):
    grid.delete("all")
    grid.photos = []
    width = grid.winfo_width() // 3
    height = grid.winfo_height()
    if width < 50 or height < 70:
        return
    for i, caption in enumerate(captions):
        x = i * width + width // 2
        grid.create_text(x, 24, text=caption, fill="white", font=("Segoe UI", 11, "bold"))
        if i < len(images):
            image = images[i].copy()
            image.thumbnail((width - 10, height - 58))
            rendered = ImageTk.PhotoImage(image)
            grid.photos.append(rendered)
            grid.create_image(x, (height + 40) // 2, image=rendered)
