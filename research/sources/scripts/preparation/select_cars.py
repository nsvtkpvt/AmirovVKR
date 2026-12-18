from pathlib import Path

import pandas as pd


DATA = Path(__file__).resolve().parents[2] / "data"
SEED = 42

russian_brands = ["vaz", "uaz", "gaz"]

foreign_brands = [
    "kia", "toyota", "hyundai", "volkswagen",
    "nissan", "ford", "skoda", "renault",
    "chevrolet", "mazda", "mitsubishi", "opel"
]

vaz_models = ["2107", "2114", "2170", "granta", "vesta", "2121"]

colors = {
    "000000": "black",
    "ffffff": "white",
    "9c9999": "gray",
    "cacecb": "silver",
    "926547": "brown",
    "ffefd5": "beige",
    "ff0000": "red",
    "cc0033": "burgundy",
    "ff9966": "orange",
    "ffcc00": "yellow",
    "fde910": "yellow",
    "34ba2b": "green",
    "0000ff": "blue",
    "0088ff": "light_blue",
    "9966cc": "purple",
    "ffc0cb": "pink"
}


def select(data):
    df = pd.read_csv(data / "mad.csv", dtype=str, encoding="utf-8-sig")

    df = df.dropna().copy()

    for column in ["brand", "model", "color"]:
        df[column] = df[column].str.lower().str.strip()

    df["brand"] = df["brand"].replace({"lada": "vaz"})

    df = df[df["model"] != ""]


    # Отбор марок и моделей
    df = df[df["brand"].isin(russian_brands + foreign_brands)]

    df = df[(df["brand"] != "vaz") | df["model"].isin(vaz_models)].copy()


    # Распределение по цветовым категориям
    unknown_colors = set(df["color"].unique()) - set(colors)

    if unknown_colors:
        raise ValueError(f"Unknown colors: {unknown_colors}")

    df["color_group"] = df["color"].map(colors)


    # Исключение противоречивой разметки
    labels = df.groupby("car_id")[["brand", "model", "color_group"]].nunique()

    valid_ids = labels[(labels == 1).all(axis=1)].index

    df = df[df["car_id"].isin(valid_ids)]


    # Выбор одного случайного ракурса
    cars = df.sample(frac=1, random_state=SEED)
    cars = cars.drop_duplicates("car_id")


    # Для каждой иностранной модели оставляем половину машин с округлением вверх.
    russian = cars[cars["brand"].isin(russian_brands)]
    foreign = cars[cars["brand"].isin(foreign_brands)]
    groups = foreign.groupby(["brand", "model"])
    limit = (groups["car_id"].transform("size") + 1) // 2
    foreign = foreign[groups.cumcount() < limit]
    sample = pd.concat([russian, foreign], ignore_index=True)

    if sample["car_id"].duplicated().any():
        raise ValueError("Duplicate car_id")

    if sample["url"].duplicated().any():
        raise ValueError("Duplicate URL")

    if set(sample["brand"]) != set(russian_brands + foreign_brands):
        raise ValueError("Missing brands")
    return sample


if __name__ == "__main__":
    sample = select(DATA)
    # Статистика выборки
    print(sample.groupby("brand").agg(models=("model", "nunique"), cars=("car_id", "nunique")))

    print(sample["color_group"].value_counts())

    print("Brands:", sample["brand"].nunique())
    print("Models:", sample.groupby(["brand", "model"]).ngroups)
    print("Colors:", sample["color_group"].nunique())
    print("Total:", len(sample))


    # Сохранение выборки
    sample.to_csv(DATA / "selected_cars.csv", index=False)
