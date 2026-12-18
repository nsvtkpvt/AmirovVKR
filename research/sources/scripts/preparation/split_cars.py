import filecmp
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"
PARTS = {"train", "val", "test"}


def duplicate_paths(data, paths):
    by_size = defaultdict(list)
    for path in paths:
        by_size[(data / path).stat().st_size].append(path)

    # https://docs.python.org/3.13/library/filecmp.html#filecmp.cmp
    filecmp.clear_cache()
    duplicates = set()
    for group in by_size.values():
        for left, right in combinations(group, 2):
            if filecmp.cmp(data / left, data / right, shallow=False):
                duplicates.update((left, right))
    return duplicates


def validate(rows, labels):
    if set(rows.split) != PARTS or rows.path.duplicated().any():
        raise ValueError("Invalid split or repeated file")
    if rows.isna().any().any():
        raise ValueError("Missing data")
    for label in labels:
        if rows[label].nunique() != 15 or (pd.crosstab(rows[label], rows.split) == 0).any().any():
            raise ValueError(label)


def save_once(path, content):
    if not path.exists():
        path.write_bytes(content)
    elif path.read_bytes() != content:
        raise FileExistsError(path)


def prepare(name, rows, labels):
    if rows.path.isna().any() or rows.path.duplicated().any():
        raise ValueError("Invalid image paths")
    duplicates = rows.path.isin(duplicate_paths(DATA, rows.path))
    excluded = rows.loc[duplicates]
    rows = rows.loc[~duplicates].copy()
    if name == "cars":
        rows = rows.sample(frac=1, random_state=42).reset_index(drop=True)
        rows["split"] = "train"
        for _, group in rows.groupby("color_group"):
            n = round(len(group) * 0.15)
            rows.loc[group.index[:n], "split"] = "val"
            rows.loc[group.index[n:2*n], "split"] = "test"
    validate(rows, labels)
    print(name, len(rows), "excluded", len(excluded), flush=True)
    for label in labels:
        print(pd.crosstab(rows[label], rows.split, margins=True))
    for suffix, table in [("split", rows), ("excluded", excluded)]:
        path = DATA / f"{name}_{suffix}.csv"
        content = table.to_csv(index=False, lineterminator="\n").encode()
        save_once(path, content)

    mapping = {key: sorted(rows[key].unique()) for key in labels}
    save_once(DATA / f"{name}_classes.json", json.dumps(mapping, indent=2).encode())


def main():
    files = sorted((DATA / "VCoR").glob("*/*/*.jpg"))
    if len(files) != 10373:
        raise ValueError(len(files))
    vcor = pd.DataFrame([{"path": p.relative_to(DATA).as_posix(), "split": p.parent.parent.name,
                          "color_group": p.parent.name} for p in files])
    prepare("vcor", vcor, ["color_group"])
    cars = pd.read_csv(DATA / "selected_cars.csv", dtype=str)
    if len(cars) != 23650 or cars.car_id.duplicated().any():
        raise ValueError("Incorrect MAD-Cars selection")
    cars["path"] = "MAD-Cars/" + cars.car_id + "_" + cars.view_id + ".jpg"
    prepare("cars", cars, ["brand", "color_group"])


if __name__ == "__main__":
    main()
