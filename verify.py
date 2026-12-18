import csv
import json
from collections import Counter
from math import isclose

from modules.checks import require, runs
from summarize import directories, modes


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


#функция повторного расчёта Accuracy и Macro-F1 по отдельным ответам
def verify_scores(rows, summary):
    key = summary["mode"]
    hits = Counter(r["truth"] for r in rows if r["truth"] == r[key])
    truth = Counter(r["truth"] for r in rows)
    predicted = Counter(r[key] for r in rows)
    require(len(truth) == 15 and predicted.keys() <= truth.keys(), key)
    correct = sum(hits.values())
    macro = sum(2 * hits[k] / (truth[k] + predicted[k]) for k in truth) / len(truth)
    for field, score in [("accuracy", correct / len(rows)), ("macro_f1", macro)]:
        require(isclose(score, float(summary[field]), rel_tol=0, abs_tol=1e-12), (key, field))
    counts = dict(n=len(rows), correct=correct, top_n=max(predicted.values()))
    for base, gain, loss in [("source", "improved", "worsened"),
                             ("black", "gain_vs_black", "lost_vs_black")]:
        counts[gain] = sum(r[base] != r["truth"] == r[key] for r in rows)
        counts[loss] = sum(r[base] == r["truth"] != r[key] for r in rows)
    for field, count in counts.items():
        require(count == int(summary[field]), (key, field))


def verify(work, output):
    summary = read(output / "summary.csv")
    tags = {tag for _, tag in runs()}
    expected = {(tag, mode) for tag in tags for mode in modes}
    require(len(summary) == len(expected) == 54 and
            {(r["run"], r["mode"]) for r in summary} == expected, "Series")
    total = 0
    for tag in sorted(tags):
        rows = read(work / (tag + ".csv"))
        for item in summary:
            if item["run"] == tag:
                verify_scores(rows, item)
                total += len(rows)
        if tag == "brand_inception":
            errors = [r for r in rows if r["source"] == r["truth"] != r["black"] == "volkswagen"]
    selected = read(output / "new_vw_errors.csv")
    require(errors == selected, "Volkswagen")
    report = dict(
        compared=total, metrics=len(summary),
        one_or_more=sum(int(t["n"]) for t in summary if t["mode"] == "source"),
        original=sum(int(t["source"]) for t in read(output / "controls.csv")),
        n_vw_errors=len(selected),
        number_restored={m: sum(r[m] == r["truth"] for r in selected)
                         for m in ["blur", "white", "gray", "crop"]},
        macro_max={key: max((float(t["macro_f1"]), t["mode"]) for t in summary
                            if t["run"] == key) for key in sorted(tags)},
    )
    print(report)
    (output / "qa.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    verify(*directories())
