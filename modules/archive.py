import csv
from functools import lru_cache

from PIL import Image, ImageDraw, ImageTk
from modules.config import COCO_DATA, UI
from modules.engine import scene_ids
from modules.drawing import draw_labels
from modules.coco_data import DATA, OUTPUT, load_coco, get_scenes, match_at_50
from modules.errors import check_results, extract_objects


@lru_cache(maxsize=1)
def load():
    coco, ids, names = load_coco()
    scenes = get_scenes(coco, ids, list(names))
    with (OUTPUT / "overall.csv").open(encoding="utf-8-sig", newline="") as file:
        reference = {row["model"]: row for row in csv.DictReader(file)}
    results = {}
    errors = set()
    for title, model in COCO_DATA["predictions"].items():
        evaluation = match_at_50(coco, model, list(names))
        items = extract_objects(evaluation, names)
        check_results(model, items, reference)
        results[title] = items
        errors.update(i for i, rows in items.items() if any(r["status"] != "TP" for r in rows))
        del evaluation
    return coco, names, scenes, errors, results


#функция чтения разметки и сохранённых рамок детекторов для одного кадра COCO
def frame(group, position, requested):
    coco, names, scenes, errors, results = load()
    ids = scene_ids(scenes, errors, group)
    if requested is not None:
        if requested not in ids:
            raise ValueError(UI["noid"])
        position = ids.index(requested)
    position %= len(ids)
    i = ids[position]
    path = DATA / coco.imgs[i]["file_name"]
    with Image.open(path) as source:
        image = source.convert("RGB")
    gt = []
    for a in coco.loadAnns(coco.getAnnIds(imgIds=[i], catIds=list(names))):
        gt.append(dict(status="G" if a["iscrowd"] else "GT",
                       category=names[a["category_id"]], bbox=a["bbox"], score=None))
    panels = {"COCO": gt}
    rows = []
    for name in results:
        items = results[name].get(i, [])
        panels[name] = items
        rows.append([name] + [sum(r["status"] == k for r in items) for k in ("TP", "FP", "FN")])
    return image, panels, rows, path, position, len(ids)


def draw(grid, image, panels):
    grid.delete("all")
    grid.photos = []
    rows = (len(panels) + 1) // 2
    width, height = grid.winfo_width() // 2, grid.winfo_height() // rows
    if width < 50 or height < 60:
        return
    colors = {"TP": "#42ffad", "FP": "#ff6468", "FN": "#ffd93d", "GT": "#62eaff", "G": "#e6b2ff"}
    for index, (title, items) in enumerate(panels.items()):
        panel = image.copy()
        panel.thumbnail((width-8, height-31))
        pen = ImageDraw.Draw(panel)
        scale = panel.width / image.width
        tags = []
        for item in items:
            x, y, w, h = [v*scale for v in item["bbox"]]
            code = item["status"]
            color = colors[code]
            pen.rectangle((x, y, x+w, y+h), outline=color, width=2)
            tag = code+" "+item["category"]
            if item["score"] is not None:
                tag += f" {item['score']:.2f}"
            tags.append((x, y, tag, color))
        shown = len(draw_labels(panel, tags))
        if shown < len(tags):
            title += f"  [{shown}/{len(tags)}]"
        p = ImageTk.PhotoImage(panel)
        grid.photos.append(p)
        cx = width*(index%2)+width // 2
        cy = height*(index // 2)
        grid.create_text(cx, cy+13, text=title, fill="white", font=("Segoe UI", 10, "bold"))
        grid.create_image(cx, cy+height // 2+12, image=p)
