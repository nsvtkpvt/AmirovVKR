import pandas as pd

from modules.checks import OUT, require

MODELS = {"resnet50": "ResNet-50", "inception": "Inception-v3", "yolo11s": "YOLO11s-cls"}
TASKS = {"brand": "Марка MAD-Cars", "color": "Цвет MAD-Cars", "vcor": "Цвет VCoR"}
DETECTORS = {"yolo26l": "YOLO26l", "rtdetr-l": "RT-DETR-l", "fasterrcnn": "Faster R-CNN"}


def percent(value):
    if pd.isna(value):
        return "Не определена"
    return f"{100 * value:.2f}".replace(".", ",")


def load(name):
    return pd.read_csv(OUT / f"{name}.csv")


def show(rows, columns):
    table = pd.DataFrame(rows, columns=columns.split("|"))
    print()
    print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}".replace(".", ",")))


#функция формирования таблиц о составе выборок
def datasets():
    mad = load("mad").iloc[0]
    vcor = load("vcor_split").set_index("split").retained
    sizes = {"COCO val2017": load("coco").images.iloc[0], "MAD-Cars": mad.retained,
             "VCoR": vcor.total}
    images = pd.DataFrame(sizes.items(), columns=["Набор", "Изображений"])
    brands = load("mad_brands")[["brand", "models", "cars"]]
    brands.loc[len(brands)] = ["Всего", brands.models.sum(), brands.cars.sum()]
    colors = pd.read_csv(OUT / "mad_rgb.csv", dtype=str)
    splits = pd.DataFrame([
        ["MAD-Cars", mad.train, mad.val, mad.test, mad.retained],
        ["VCoR", vcor.train, vcor.val, vcor.test, vcor.total],
    ], columns=["Набор", "train", "val", "test", "Всего"])
    for table in (images, load("colors"), brands, colors, splits):
        print()
        print(table.to_string(index=False, na_rep=""))


#функция формирования таблиц с результатами детекции
def detection():
    data = load("detection").set_index("model").loc[list(DETECTORS)]
    scores = load("confidence_full").set_index(["model", "confidence"])
    best = load("confidence_best").set_index("model")
    columns = "Показатель|" + "|".join(DETECTORS.values())
    rows = [[key, *data[key]] for key in ["TP", "FP", "FN"]]
    for key in ["Precision", "Recall", "F1", "mAP50", "mAP50_95"]:
        rows.append([key + ", %", *data[key].map(percent)])
    show(rows, columns)
    thresholds = []
    for model, title in DETECTORS.items():
        f1 = [percent(scores.at[(model, t), "F1"]) for t in (0.25, 0.50, 0.99)]
        thresholds.append([title, *f1, percent(scores.at[(model, 0.99), "Precision"]),
                           best.at[model, "confidence"], percent(best.at[model, "F1"])])
    show(thresholds, "Детектор|F1 0,25 %|F1 0,50 %|F1 0,99 %|Precision 0,99 %|Порог|F1 max %")
    times = {"mean_ms": "Среднее, мс", "median_ms": "Медиана, мс",
             "p95_ms": "95-й процентиль, мс", "FPS": "Кадров в секунду"}
    show([[label, *data[key]] for key, label in times.items()], columns)


#функция формирования таблиц с результатами классификации
def classifiers():
    data = load("classification").set_index(["task", "model"])
    pairs = load("segmentation").set_index(["task", "model"])
    epochs, tests, masks, accuracy, changes = [], [], [], [], []
    for task, title in TASKS.items():
        sizes = pairs.loc[task, ["total", "missing", "paired"]].drop_duplicates()
        require(len(sizes) == 1, title)
        masks.append([title, *sizes.iloc[0]])
        for model, name in MODELS.items():
            row = data.loc[(task, model)]
            pair = pairs.loc[(task, model)]
            loss = f"{row.loss:.4f}".replace(".", ",")
            epochs.append([title, name, row.best, loss, percent(row.val_at_best),
                           row.max_epochs, percent(row.maximum)])
            tests.append([title, name, row.total, row.correct, percent(row.accuracy),
                          percent(row.macro_f1)])
            accuracy.append([title, name, percent(pair.source_acc), percent(pair.masked_acc),
                             percent(pair.source_f1), percent(pair.masked_f1)])
            changes.append([title, name, int(pair.paired), int(pair.source_correct),
                            int(pair.improved), int(pair.worsened), int(pair.masked_correct)])
    show(epochs, "Задача|Сеть|Эпоха|Потери|Accuracy %|Эпохи max|Max Accuracy %")
    show(tests, "Задача|Сеть|Тест|Верно|Accuracy %|Macro-F1 %")
    vehicles = load("imagenet_summary")
    for col in ["accuracy", "macro_f1"]:
        vehicles[col] = vehicles[col].map(percent)
    show(vehicles.values.tolist(), "Сеть|Вырезки|Верно|Прочее|Accuracy %|Macro-F1 %")
    show(masks, "Задача|Тест|Без маски|Пар")
    show(accuracy, "Задача|Сеть|Acc до %|Acc после %|Macro-F1 до %|Macro-F1 после %")
    show(changes, "Задача|Сеть|Пар|Верно до|Исправлено|Новых ошибок|Верно после")


#функция сравнения показателей при разных способах обработки фона
def background():
    modes = ["source", "black", "white", "gray", "blur", "crop"]
    header = ("Задача и набор данных|Сеть|Исходный снимок|Чёрный фон|Белый фон|"
              "Серый фон|Размытие фона|Вырезка")
    scores = load("background/summary").set_index(["run", "mode"])
    require(len(scores) == len(TASKS) * len(MODELS) * len(modes)
            and scores.index.is_unique, "Background series")
    for metric in ("accuracy", "macro_f1"):
        rows = []
        for task, title in TASKS.items():
            for model, name in MODELS.items():
                run = f"{task}_{model}"
                values = [percent(scores.at[(run, mode), metric]) for mode in modes]
                rows.append([title, name, *values])
        print(f"\n{metric} (%)")
        show(rows, header)


def show_tables():
    datasets()
    detection()
    classifiers()
    background()
