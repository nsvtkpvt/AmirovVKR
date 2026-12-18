import pandas as pd

from modules.checks import (
    DATA, PARTS, check_exclusions, counts, read, require, save, split_table,
)


#функция проверки распределения фотографий VCoR по выборкам и цветам
def main():
    rows = split_table("vcor")
    excluded = pd.read_csv(DATA / "vcor_excluded.csv", dtype=str)
    stats = check_exclusions("vcor", rows, excluded, ["color_group"])
    original = pd.concat([rows, excluded], ignore_index=True)
    paths = "VCoR/" + original.split + "/" + original.color_group
    require(original.path.str.rsplit("/", n=1).str[0].eq(paths).all(), "Пути VCoR")
    table = pd.DataFrame({"before": original.split.value_counts(),
                          "excluded": excluded.split.value_counts(),
                          "retained": rows.split.value_counts()}).loc[PARTS]
    table.loc["total"] = table.sum()
    save("vcor_split", table.rename_axis("split").reset_index())
    save("vcor_colors", counts(rows, "color_group"))
    mad = set(split_table("cars").color_group)
    vcor = set(rows.color_group)
    require(sorted(vcor) == read(DATA / "vcor_classes.json")["color_group"], "Классы VCoR")
    names = {name: "gray" if name == "grey" else name for name in vcor}
    colors = pd.DataFrame({"MAD-Cars": {key: key for key in mad},
                           "VCoR": {value: key for key, value in names.items()}}).sort_index()
    stats["common"] = len(colors.dropna())
    save("colors", colors)
    save("vcor", pd.DataFrame([stats]))
    print("VCoR", stats)
    print(table)


if __name__ == "__main__":
    main()
