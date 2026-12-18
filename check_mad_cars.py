import pandas as pd

from modules.checks import (
    DATA, PARTS, check_exclusions, compare, counts, read, require, save, split_table,
)

SEED = 42
RUSSIAN = ["vaz", "uaz", "gaz"]
FOREIGN = ["kia", "toyota", "hyundai", "volkswagen", "nissan", "ford",
           "skoda", "renault", "chevrolet", "mazda", "mitsubishi", "opel"]
VAZ = ["2107", "2114", "2170", "granta", "vesta", "2121"]
COLORS = {
    "000000": "black", "ffffff": "white", "9c9999": "gray", "cacecb": "silver",
    "926547": "brown", "ffefd5": "beige", "ff0000": "red", "cc0033": "burgundy",
    "ff9966": "orange", "ffcc00": "yellow", "fde910": "yellow", "34ba2b": "green",
    "0000ff": "blue", "0088ff": "light_blue", "9966cc": "purple", "ffc0cb": "pink",
}


#функция повторения отбора автомобилей по таблице MAD-Cars
def select(stats):
    # Нельзя сортировать строки перед перемешиванием. Порядок влияет на отбор.
    df = pd.read_csv(DATA / "mad.csv", dtype=str, encoding="utf-8-sig")
    stats.update(rows=len(df), ids=df.car_id.nunique(), seed=SEED)
    stats.update(df.isna().sum().add_prefix("missing_").to_dict())
    df = df.dropna()
    stats.update(complete=len(df), complete_ids=df.car_id.nunique())
    for col in ["brand", "model", "color"]:
        df[col] = df[col].str.lower().str.strip()
    df["brand"] = df.brand.replace({"lada": "vaz"})
    df = df[df.brand.isin(RUSSIAN + FOREIGN) & df.model.ne("")]
    df = df[df.brand.ne("vaz") | df.model.isin(VAZ)].copy()
    df["color_group"] = df.color.map(COLORS)
    require(df.color_group.notna().all(), "Неизвестный RGB")
    labels = df.groupby("car_id")[["brand", "model", "color_group"]].nunique()
    rejected = labels.index[labels.gt(1).any(axis=1)]
    stats.update(filtered=len(df), filtered_ids=len(labels), rejected_ids=len(rejected))
    save("mad_conflicts", df[df.car_id.isin(rejected)])
    df = df[~df.car_id.isin(rejected)]
    cars = df.sample(frac=1, random_state=SEED).drop_duplicates("car_id")
    russian = cars[cars.brand.isin(RUSSIAN)]
    other = cars[cars.brand.isin(FOREIGN)]
    groups = other.groupby(["brand", "model"])
    sizes = groups.size().rename("cars").reset_index()
    sizes["kept"] = (sizes.cars + 1) // 2
    save("mad_groups", sizes)
    # Берутся первые автомобили группы после перемешивания кадров.
    selected = other[groups.cumcount() < (groups.car_id.transform("size") + 1) // 2]
    stats.update(domestic=len(russian), foreign=len(other), groups=len(sizes),
                 odd=int((sizes.cars % 2).sum()), kept_foreign=len(selected))
    return pd.concat([russian, selected], ignore_index=True)


#функция разделения снимков каждой цветовой группы на три выборки
def assign_split(rows):
    rows = rows.sample(frac=1, random_state=SEED).reset_index(drop=True)
    rows["split"] = "train"
    for _, group in rows.groupby("color_group"):
        n = round(len(group) * 0.15)
        rows.loc[group.index[:n], "split"] = "val"
        rows.loc[group.index[n:2*n], "split"] = "test"
    return rows


def main():
    stats = {}
    chosen = select(stats)
    expected = pd.read_csv(DATA / "selected_cars.csv", dtype=str)
    pd.testing.assert_frame_equal(chosen, expected)
    require(chosen.car_id.is_unique and chosen.url.is_unique, "Повтор id или URL")
    chosen["path"] = "MAD-Cars/" + chosen.car_id + "_" + chosen.view_id + ".jpg"
    excluded = pd.read_csv(DATA / "cars_excluded.csv", dtype=str)
    remove = chosen.path.isin(excluded.path)
    compare(chosen[remove], excluded, ["path"])
    rows = assign_split(chosen[~remove])
    compare(rows, split_table("cars"), ["path"])
    stats.update(check_exclusions("cars", rows, excluded, ["brand", "model", "color_group"]))
    brands = chosen.groupby("brand").agg(models=("model", "nunique"), cars=("car_id", "size"))
    brands["retained"] = rows.brand.value_counts()
    stats.update(models=int(brands.models.sum()), brands=len(brands), selected=len(chosen),
                 retained=len(rows), removed=stats["rows"] - stats["complete"])
    stats.update(rows.split.value_counts()[PARTS].to_dict())
    for label, classes in read(DATA / "cars_classes.json").items():
        require(sorted(rows[label].unique()) == classes, label)
        table = counts(rows, label)
        table["before"] = table[label].map(chosen[label].value_counts())
        if label == "color_group":
            table["share_before_rounding"] = (table.total * 0.15).round(2)
        save("mad_" + label, table)
    save("mad_rgb", chosen.groupby(["color", "color_group"]).size().reset_index(name="cars"))
    save("mad_brands", brands.reset_index())
    save("mad_split", rows)
    save("mad", pd.DataFrame([stats]))
    print("MAD-Cars", stats)


if __name__ == "__main__":
    main()
