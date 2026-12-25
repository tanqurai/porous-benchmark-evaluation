# import libraries
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from common.statistics import split_direction


def varying_descriptors(samples):
    # descriptors with a finite and non-zero SD in the reference group
    # values along one axis are left out, because the mean over the axes is a descriptor
    names=[c for c in samples if c not in ("group","sample") and not split_direction(c)[1]]
    ref=samples.loc[samples["group"]=="reference",names]
    sd=ref.std(ddof=1)
    # a constant can leave a rounding error in the SD
    return [c for c in names if np.isfinite(sd[c]) and sd[c]>1e-12*abs(ref[c].mean())]


def sd_ratios(samples):
    # SD of each generated descriptor divided by the reference SD
    names=varying_descriptors(samples)
    sd=samples.groupby("group",sort=False)[names].std(ddof=1)
    ratio=sd.drop("reference")/sd.loc["reference"]
    return ratio.reset_index().melt(id_vars="group",var_name="metric",value_name="sd_ratio")


def nearest_reference_distance(samples):
    # distance of each generated sample to the closest reference sample, averaged over the group
    names=[c for c in varying_descriptors(samples) if samples[c].notna().all()]
    if not names:
        return {g:np.nan for g in samples["group"].unique() if g!="reference"}
    # descriptors are scaled with the mean and SD of all samples in the run
    x=samples[names].to_numpy(float)
    x=(x-x.mean(axis=0))/x.std(axis=0)
    ref=x[samples["group"]=="reference"]
    out={}
    for g in [k for k in samples["group"].unique() if k!="reference"]:
        d=cdist(x[samples["group"]==g],ref)/np.sqrt(len(names))
        out[g]=d.min(axis=1).mean()
    return out


def compare_ensembles(samples,min_samples):
    ratio=sd_ratios(samples).dropna()

    # a correlation needs min_samples samples with both values
    names=varying_descriptors(samples)
    upper=np.triu_indices(len(names),1)
    corr={g:d[names].corr(min_periods=min_samples).to_numpy()[upper] for g,d in samples.groupby("group",sort=False)}

    # every group is compared with the same pairs
    used=np.isfinite(list(corr.values())).all(axis=0)
    nearest=nearest_reference_distance(samples)
    rows=[]
    for g in [k for k in corr if k!="reference"]:
        r=ratio.loc[ratio["group"]==g,"sd_ratio"]
        d=np.abs(corr[g]-corr["reference"])[used]
        rows.append({
            "group":g,
            "spread_descriptors":len(r),
            "median_sd_ratio":r.median(),
            "correlation_pairs":len(d),
            "mean_correlation_difference":d.mean() if len(d) else np.nan,
            "nearest_reference_distance":nearest[g]
        })
    return pd.DataFrame(rows)
