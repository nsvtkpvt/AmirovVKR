import argparse

import pandas as pd
import numpy as np
from modules.checks import INPUT, REF, OUT, compare, require, runs
from modules.config import local_path

archive = INPUT / "segmentation"
modes = ["source", "black", "white", "gray", "blur", "crop"]


def directories():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", help="research/background or results/run-...")
    work = local_path(parser.parse_args().folder)
    if work == INPUT / "background":
        return work, OUT / "background"
    require(work.parent == OUT.parent and work.name.startswith("run-"), work)
    return work, work / "checks"


#функция подсчёта исправленных и новых ошибок после обработки снимков
def scores(df, tag, mode, group):
    n = len(df)
    pred, truth = df[mode], df.truth
    good, base, dark = pred.eq(truth), df.source.eq(truth), df.black.eq(truth)
    labels = sorted(truth.unique())
    require(len(labels) == 15 and pred.isin(labels).all(), (tag, mode, labels))
    matrix = pd.crosstab(truth, pred).reindex(index=labels, columns=labels, fill_value=0)
    hits = np.diag(matrix)
    f1 = (2 * hits / (matrix.sum(axis=1) + matrix.sum(axis=0))).mean()
    top = pred.value_counts().index[0]
    return dict(run=tag, mode=mode, group=group, n=n, correct=good.sum(), accuracy=good.mean(),
                macro_f1=f1, delta_pp=100*(good.sum()-base.sum())/n, changed=pred.ne(df.source).sum(),
                improved=(good & ~base).sum(), worsened=(~good & base).sum(),
                gain_vs_black=(good & ~dark).sum(), lost_vs_black=(~good & dark).sum(),
                changed_vs_black=pred.ne(df.black).sum(), top=top, top_n=pred.eq(top).sum(),
                top_errors=(pred.eq(top) & ~good).sum())


#функция составления сводки результатов для разных способов обработки фона
def collect(work, output):
    ref = pd.read_csv(REF / "comparison.csv")
    tags = {name for _, name in runs()}
    require(len(ref) == len(tags) == 9 and set(ref.task + "_" + ref.model) == tags, "archives")
    files = {f"{tag}{suffix}.csv" for tag in tags for suffix in ("", "_control")}
    require({path.name for path in work.glob("*.csv")} == files, "Background files")
    output.mkdir(parents=True, exist_ok=True)
    totals, groups, brands, volkswagen, checks = [], [], [], [], []
    for row in ref.itertuples():
        tag = row.task + "_" + row.model
        df = pd.read_csv(work / (tag+".csv"))
        control = pd.read_csv(work / (tag+"_control.csv"))
        fields = ["path", "count", "truth", "fraction"]
        require(list(df) == fields + modes and list(control) == fields + modes[:2], tag)
        compare(df, control, ["path"])
        raw = pd.read_csv(archive / (tag+".csv"))
        expected = raw.loc[raw.status=="ok"].reset_index(drop=True)
        dataset = "vcor" if row.task == "vcor" else "cars"
        masks = pd.read_csv(archive / (dataset + ".csv"))
        compare(df, masks.loc[masks.status=="ok", ["path", "fraction", "count"]], ["path"])
        require(len(df)==row.paired and df.path.is_unique, tag)
        for key in ["path", "truth", "count", "source", "black"]:
            require(df[key].equals(expected["masked" if key=="black" else key]), (tag,key))
        require(df[modes].notna().all().all(), "missing")
        checks.append(dict(run=tag, source=len(raw), pairs=len(df), missing=len(raw)-len(df),
                           control_changed=(df.source!=expected.source).sum(),
                           black_changed=(df.black!=expected.masked).sum()))
        for mode in modes:
            result = scores(df, tag, mode, "all")
            totals.append(result)
            if mode in ["black","source"]:
                prefix = "masked" if mode == "black" else "source"
                for m, k in [("accuracy","acc"),("macro_f1","f1"),("correct","correct")]:
                    require(abs(result[m]-getattr(row,prefix+"_"+k))<1e-10,(tag,mode,m))
            for lab, part in [("one", df[df["count"]==1]),("multiple",df[df["count"]>1])]:
                good = part[mode]==part.truth
                groups.append(dict(run=tag,mode=mode,group=lab,n=len(part),correct=good.sum(),
                                   accuracy=good.mean(),vw=part[mode].eq("volkswagen").sum()))
            if row.task=="brand":
                vw = df[mode].eq("volkswagen")
                was = df.source.eq(df.truth)
                right = df[mode].eq(df.truth)
                failed = was & df.black.ne(df.truth) & df.black.eq("volkswagen")
                volkswagen.append(dict(run=tag,mode=mode,vw=vw.sum(),vw_hits=(vw&right).sum(),
                                       vw_false=(vw&~right).sum(),vw_new=(was&vw&~right).sum(),
                                       restored_from_vw=(failed&right).sum(),
                                       still_vw=(failed&vw).sum(), other_wrong=(failed&~vw&~right).sum()))
                for truth, g in df.groupby("truth"):
                    brands.append(dict(run=tag,mode=mode,brand=truth,n=len(g),
                                       correct=(g[mode]==truth).sum(),vw=g[mode].eq("volkswagen").sum()))
        if tag=="brand_inception":
            df.loc[df.source.eq(df.truth)&df.black.ne(df.truth)&df.black.eq("volkswagen")].to_csv(
                output / "new_vw_errors.csv",index=False)
    table = pd.DataFrame(totals)
    if work == INPUT / "background":
        compare(table, pd.read_csv(REF / "background.csv"), ["run", "mode"])
    for name, result in [("summary", totals), ("by_count",groups),("by_brand",brands),
                         ("volkswagen",volkswagen), ("controls", checks)]:
        pd.DataFrame(result).to_csv(output / (name+".csv"), index=False)
    print("Predictions in comparisons:",table.n.sum())
    print(table.pivot(index="run",columns="mode",values="accuracy")[modes].mul(100).round(2))
    print(pd.DataFrame(volkswagen).query('run=="brand_inception"').to_string(index=False))


if __name__ == "__main__":
    collect(*directories())
