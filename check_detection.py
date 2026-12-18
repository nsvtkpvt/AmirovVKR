import numpy as np
import pandas as pd
from pycocotools.cocoeval import COCOeval

from modules.checks import INPUT, REF, compare, read, require, save
from modules.coco_data import (
    CONFIDENCE, IOU, OUTPUT, RESULTS, all_sizes, get_scenes, load_coco,
)
from modules.config import COCO_DATA


#функция расчёта точности, полноты и F1 по числу TP, FP и FN
def metrics(tp, fp, fn):
    return dict(TP=tp, FP=fp, FN=fn,
                Precision=tp / (tp + fp) if tp + fp else np.nan,
                Recall=tp / (tp + fn) if tp + fn else np.nan,
                F1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan)


def collect(ev, names):
    index = np.flatnonzero(np.isclose(ev.params.iouThrs, IOU)).item()
    scores, hits, rows = [], [], []
    for item in all_sizes(ev):
        valid = ~item["dtIgnore"][index]
        score = np.asarray(item["dtScores"])[valid]
        matched = item["dtMatches"][index, valid] > 0
        scores.extend(score)
        hits.extend(matched)
        tp = int((matched & (score >= CONFIDENCE)).sum())
        fp = int((~matched & (score >= CONFIDENCE)).sum())
        total = int((item["gtIgnore"] == 0).sum())
        rows.append(dict(image_id=item["image_id"], category=names[item["category_id"]],
                         TP=tp, FP=fp, FN=total - tp))
    return np.array(scores), np.array(hits), pd.DataFrame(rows)


def totals(rows):
    return metrics(int(rows.TP.sum()), int(rows.FP.sum()), int(rows.FN.sum()))


#функция оценки сохранённых рамок детектора по разметке COCO
def analyze(name, coco, images, names, scenes):
    times = pd.read_csv(INPUT / "detection" / f"{name}.csv").sort_values("image_id")
    info = read(INPUT / "detection" / f"{name}_summary.json")
    require(info["model"] == name and info["images"] == len(images), name)
    require(times.image_id.tolist() == images and times.time_ms.gt(0).all(), name)
    results = coco.loadRes(str(RESULTS / f"{name}.json"))
    require([len(results.imgToAnns[i]) for i in images] == times.detections.tolist(),
            f"{name}: число прогнозов по кадрам")
    ev = COCOeval(coco, results, "bbox")
    ev.params.catIds = sorted(names)
    ev.params.imgIds = images
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    scores, hits, rows = collect(ev, names)
    save(name + "_details", rows)
    gt = int(rows.TP.sum() + rows.FN.sum())
    require(gt == len(coco.getAnnIds(catIds=list(names), iscrowd=False)), name)
    curve = []
    for i in range(1, 100):
        keep = scores >= i / 100
        tp = int(hits[keep].sum())
        curve.append(dict(model=name, confidence=i / 100,
                          **metrics(tp, int(keep.sum()) - tp, gt - tp)))
    classes = []
    for j, key in enumerate(ev.params.catIds):
        p = ev.eval["precision"][:, :, j, 0, -1]
        classes.append(dict(model=name, category=names[key], AP50=p[0][p[0] >= 0].mean(),
                            AP50_95=p[p >= 0].mean(),
                            **totals(rows[rows.category == names[key]])))
    groups = []
    for group in ["single", "multiple", "crowd", "empty", "mixed"]:
        ids = [i for i, s in scenes.items() if s["scene"] == group
               or (group == "mixed" and s["mixed"])]
        subset = rows[rows.image_id.isin(ids)]
        groups.append(dict(model=name, scene=group, images=len(ids),
                           images_with_FP=subset[subset.FP > 0].image_id.nunique(),
                           **totals(subset)))
    ms = times.time_ms
    summary = dict(model=name, **totals(rows), mAP50=ev.stats[1], mAP50_95=ev.stats[0],
                   mean_ms=ms.mean(), median_ms=ms.median(), p95_ms=ms.quantile(0.95),
                   FPS=1000 / ms.mean(), memory_MiB=info["peak_allocated_mib"],
                   warmup=info["warmup"], min_score=info["confidence"],
                   max_per_class=ev.params.maxDets[-1], recall_levels=len(ev.params.recThrs),
                   iou_levels=len(ev.params.iouThrs), threshold=CONFIDENCE, iou=IOU)
    return summary, curve, classes, groups


def main():
    coco, images, names = load_coco()
    scenes = get_scenes(coco, images, list(names))
    overall, curves, classes, groups = [], [], [], []
    for model in COCO_DATA["predictions"].values():
        summary, curve, per_class, per_scene = analyze(model, coco, images, names, scenes)
        overall.append(summary)
        curves.extend(curve)
        classes.extend(per_class)
        groups.extend(per_scene)
    table = pd.DataFrame(overall)
    compare(table, pd.read_csv(OUTPUT / "overall.csv"), ["model"])
    save("detection", table)
    curve = pd.DataFrame(curves)
    best = curve.loc[curve.groupby("model").F1.idxmax()]
    for filename, rows, keys in [
        ("confidence_full", curve, ["model", "confidence"]),
        ("confidence_best", best, ["model"]),
        ("classes", pd.DataFrame(classes), ["model", "category"]),
        ("scenes", pd.DataFrame(groups), ["model", "scene"]),
    ]:
        compare(rows, pd.read_csv(REF / f"{filename}.csv"), keys)
        save(filename, rows)
    print(table.iloc[:, :13].to_string(index=False))
    print(best.to_string(index=False))


if __name__ == "__main__":
    main()
