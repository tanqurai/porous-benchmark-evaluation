# import libraries
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


def split_direction(name):
    # transition_rate_x becomes transition_rate and x
    return (name[:-2],name[-1]) if name[-2:] in ("_x","_y","_z") else (name,"")


def summarise(samples):
    # one row for each group and metric
    names=[c for c in samples if c not in ("group","sample")]
    rows=[]
    ref=samples[samples["group"]=="reference"]
    for g,d in samples.groupby("group",sort=False):
        for m in names:
            v=d[m].dropna().to_numpy(float)
            r=ref[m].dropna().to_numpy(float)
            mean=v.mean() if len(v) else np.nan
            base=r.mean() if len(r) else np.nan
            err=abs(mean-base) if g!="reference" else np.nan
            # distance between the distributions of the sample values
            shift=wasserstein_distance(v,r) if g!="reference" and len(v) and len(r) else np.nan
            metric,direction=split_direction(m)
            rows.append({
                "group":g,
                "metric":metric,
                "direction":direction,
                "n":len(v),
                "mean":mean,
                "sd":v.std(ddof=1) if len(v)>1 else np.nan,
                "median":np.median(v) if len(v) else np.nan,
                "absolute_error":err,
                "relative_error_pct":100*err/abs(base) if base else np.nan,
                "wasserstein":shift
            })
    return pd.DataFrame(rows)


def summarise_curves(curves):
    # sample SD between samples at each lag
    g=curves.groupby(["group","curve","r"],sort=False)["value"]
    return g.agg(n="count",mean="mean",sd="std").reset_index()


def curve_errors(ref,gen):
    # relative errors are undefined when the reference curve is zero
    d=gen-ref
    norm=np.sqrt((ref**2).sum())
    area=np.trapezoid(np.abs(ref))
    return {
        "mae":np.abs(d).mean(),
        "rmse":np.sqrt((d**2).mean()),
        "relative_l2_pct":100*np.sqrt((d**2).sum())/norm if norm else np.nan,
        "relative_l1":np.trapezoid(np.abs(d))/area if area else np.nan
    }


def compare_curves(mean_curves):
    # errors are measured between group-mean curves
    rows=[]
    for name,d in mean_curves.groupby("curve",sort=False):
        t=d.pivot(index="r",columns="group",values="mean")
        for g in [c for c in d["group"].unique() if c!="reference"]:
            for k,v in curve_errors(t["reference"].to_numpy(),t[g].to_numpy()).items():
                rows.append({"group":g,"curve":name,"error":k,"value":v})
    return pd.DataFrame(rows)


def add_curve(rows,group,sample,name,r,values):
    for x,v in zip(r,values):
        rows.append({"group":group,"sample":sample,"curve":name,"r":x,"value":v})


def table_path(output,name):
    # metrics.csv becomes metrics_curves.csv
    out=Path(output)
    return out.with_name(f"{out.stem}_{name}.csv")


def save_tables(output,samples,curves,paired=False):
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    samples=pd.DataFrame(samples)
    summary=summarise(samples)
    summary.to_csv(output,index=False)
    samples.to_csv(table_path(output,"per_sample"),index=False)
    mean=summarise_curves(pd.DataFrame(curves))
    mean.to_csv(table_path(output,"curves"),index=False)

    # paired samples already have an error for every curve
    errors=None
    if not paired:
        errors=compare_curves(mean)
        errors.to_csv(table_path(output,"curve_errors"),index=False)
    print("saved:",output)
    return summary,errors
