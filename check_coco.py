from collections import Counter

import pandas as pd

from modules.checks import REF, require, save
from modules.coco_data import get_scenes, load_coco


#функция подсчёта кадров и объектов по разметке COCO
def main():
    coco, images, categories = load_coco()
    ids = list(categories)
    objects = coco.loadAnns(coco.getAnnIds(catIds=ids, iscrowd=False))
    totals = Counter(categories[obj["category_id"]] for obj in objects)
    scenes = get_scenes(coco, images, ids)
    groups = Counter(row["scene"] for row in scenes.values())
    mixed = Counter(row["scene"] for row in scenes.values() if row["mixed"])
    require(set(mixed) <= {"multiple", "crowd"}, "Смешанная сцена")
    for row in pd.read_csv(REF / "scenes.csv").itertuples():
        count = sum(mixed.values()) if row.scene == "mixed" else groups[row.scene]
        require(count == row.images, f"COCO: {row.scene}")
    for row in pd.read_csv(REF / "classes.csv").itertuples():
        require(totals[row.category] == row.TP + row.FN, f"COCO: {row.category}")
    summary = dict(images=len(images), with_vehicles=len(images) - groups["empty"],
                   without_crowd=groups["single"] + groups["multiple"],
                   mixed=sum(mixed.values()), mixed_multiple=mixed["multiple"],
                   mixed_crowd=mixed["crowd"], objects=len(objects), **groups, **totals)
    save("coco_scenes", pd.DataFrame.from_dict(scenes, orient="index")
         .rename_axis("image_id").reset_index())
    save("coco", pd.DataFrame([summary]))
    print("COCO", summary)


if __name__ == "__main__":
    main()
