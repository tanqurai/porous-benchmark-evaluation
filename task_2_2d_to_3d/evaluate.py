# import libraries
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.correlation import two_point_axis
from common.ensemble import nearest_reference_distance
from common.io import load_config,read_arguments,read_samples
from common.morphology import AXES,block_mean,lineal_path,mean_intercept_length,pair_interface_density,triple_phase_contact
from common.statistics import add_curve,save_tables,table_path
from common.topology import component_metrics,signed_euler


def evaluate(x,cfg):
    phase={k:x==v for k,v in cfg["phases"].items()}
    names=list(phase)
    m={};curves={}

    for i,p in enumerate(names):
        c=component_metrics(phase[p])
        m[f"{p}_fraction"]=phase[p].mean()
        m[f"{p}_components"]=c["components"]
        m[f"{p}_largest_component_fraction"]=c["largest_component_fraction"]
        m[f"{p}_euler"]=signed_euler(phase[p])
        for a,axis in AXES.items():
            m[f"{p}_mean_intercept_length_{a}"]=mean_intercept_length(phase[p],axis)
        for q in names[i+1:]:
            m[f"{p}_{q}_interface_density"]=pair_interface_density(x,cfg["phases"][p],cfg["phases"][q])
    m["triple_phase_contact"]=triple_phase_contact(x,cfg["phases"].values())

    # calculate directional curves for every phase and phase pair
    lag=min(cfg["max_lag"],min(x.shape)//2)
    r=np.arange(lag+1)
    for a,axis in AXES.items():
        for p in names:
            for q in names:
                name=p if p==q else f"{p}_{q}"
                curves[f"s2_{name}_{a}"]=(r,two_point_axis(phase[p],axis,lag,phase[q]))
            curves[f"lineal_path_{p}_{a}"]=(r[1:],lineal_path(phase[p],axis,lag))
    return m,curves


def main():
    args,groups=read_arguments(Path(__file__).with_name("config.yaml"))
    cfg=load_config(args.config,Path(__file__).with_name("config.yaml"))

    samples=[];curves=[];local=[]
    for group,sample,x in read_samples(groups,cfg,list(cfg["phases"].values())):
        m,c=evaluate(x,cfg)
        samples.append({"group":group,"sample":sample,**m})
        for name,(r,v) in c.items():
            add_curve(curves,group,sample,name,r,v)

        for size in cfg["local_windows"]:
            w=block_mean(x==cfg["phases"]["active"],size).ravel()
            local+=[{"group":group,"sample":sample,"window":size,"active_fraction":v} for v in w]

    s,e=save_tables(args.output,samples,curves)
    pd.DataFrame(local).to_csv(table_path(args.output,"local_active_fraction"),index=False)

    # combine the phase errors and the same-phase correlation errors for each generated group
    nearest=nearest_reference_distance(pd.DataFrame(samples))
    rows=[]
    for g in list(groups)[1:]:
        phase=s[(s["group"]==g)&s["metric"].isin([f"{p}_fraction" for p in cfg["phases"]])]
        same=[f"s2_{p}_{a}" for p in cfg["phases"] for a in AXES]
        same=e[(e["group"]==g)&e["curve"].isin(same)&(e["error"]=="relative_l1")]
        rows.append({
            "group":g,
            "phase_fraction_l1_error":phase["absolute_error"].sum(),
            "same_phase_s2_error":same["value"].mean(),
            "nearest_reference_distance":nearest[g]
        })
    pd.DataFrame(rows).to_csv(table_path(args.output,"combined_errors"),index=False)


if __name__=="__main__":
    main()
