from collections import Counter, defaultdict

from modules.coco_data import CONFIDENCE, all_sizes


#функция определения верных обнаружений, ложных срабатываний и пропусков
def extract_objects(evaluation, categories):
    objects = defaultdict(list)

    for item in all_sizes(evaluation):
        image_id = item["image_id"]
        category = categories[item["category_id"]]

        matched = set()

        for index, detection_id in enumerate(item["dtIds"]):
            score = item["dtScores"][index]

            if score < CONFIDENCE:
                continue

            if item["dtIgnore"][0][index]:
                continue

            match = int(item["dtMatches"][0][index])

            detection = evaluation.cocoDt.anns[detection_id]

            if match > 0:
                status = "TP"
                matched.add(match)
            else:
                status = "FP"

            objects[image_id].append({
                "bbox": detection["bbox"],
                "category": category,
                "status": status,
                "score": score
            })

        # Поиск пропущенных объектов
        for index, ground_id in enumerate(item["gtIds"]):
            if item["gtIgnore"][index]:
                continue

            if ground_id in matched:
                continue

            annotation = evaluation.cocoGt.anns[ground_id]

            objects[image_id].append({
                "bbox": annotation["bbox"],
                "category": category,
                "status": "FN",
                "score": None
            })

    return objects


# Проверка количества ошибок

def check_results(name, objects, reference):
    counts = Counter(item["status"] for group in objects.values() for item in group)

    for status in ["TP", "FP", "FN"]:
        expected = int(reference[name][status])

        if counts[status] != expected:
            raise ValueError(f"Mismatch: {name} {status}")
