# import libraries
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.correlation import radial_power_spectrum,radial_two_point
from common.io import load_config,read_arguments,read_samples
from common.morphology import AXES,chord_distribution,interface_density,lineal_path,local_entropy,pair_interface_density,triple_phase_contact
from common.statistics import add_curve,save_tables
from common.topology import component_summary,label_components,signed_euler


def evaluate(x,cfg):
    phase={k:x==v for k,v in cfg["phases"].items()}
    lag=min(cfg["max_lag"],min(x.shape)//2)
    r=np.arange(lag+1)

    # calculate interfaces between phases
    rate=interface_density(x)
    m={"interface_density":rate["total"],"triple_phase_contact":triple_phase_contact(x,cfg["phases"].values())}
    for a in AXES:
        m[f"transition_rate_{a}"]=rate[a]
    pairs=[("pore","active"),("pore","cbd"),("active","cbd")]
    for p,q in pairs:
        m[f"{p}_{q}_interface_density"]=pair_interface_density(x,cfg["phases"][p],cfg["phases"][q])

    # share of the binder surface that touches each neighbour, undefined without binder
    surface=m["pore_cbd_interface_density"]+m["active_cbd_interface_density"]
    m["cbd_contact_pore"]=m["pore_cbd_interface_density"]/surface if surface else np.nan
    m["cbd_contact_active"]=m["active_cbd_interface_density"]/surface if surface else np.nan

    # mixing of the phases in local blocks
    for w in cfg["local_windows"]:
        if w<=min(x.shape):
            m[f"local_entropy_{w}"]=local_entropy(phase.values(),w).mean()

    curves={}
    for p,v in phase.items():
        n,sizes=label_components(v)[1:]
        small=(sizes>0)&(sizes<=cfg["small_component"])
        m[f"{p}_fraction"]=v.mean()
        m[f"{p}_largest_component_fraction"]=component_summary(n,sizes)["largest_component_fraction"]
        m[f"{p}_euler"]=signed_euler(v)
        m[f"{p}_components"]=n
        m[f"{p}_single_voxel_components"]=(sizes==1).sum()
        m[f"{p}_components_2_to_{cfg['small_component']}"]=(small&(sizes>1)).sum()
        m[f"{p}_small_component_fraction"]=sizes[small].sum()/v.sum() if n else np.nan

        curves[f"chord_{p}"]=chord_distribution(v,cfg["max_chord"])
        curves[f"s2_radial_{p}"]=(r,radial_two_point(v,lag))
        curves[f"psd_{p}"]=(r[1:],radial_power_spectrum(v,lag))
        for a,axis in AXES.items():
            curves[f"lineal_path_{p}_{a}"]=(r[1:],lineal_path(v,axis,lag))
    for p,q in pairs:
        curves[f"s2_radial_{p}_{q}"]=(r,radial_two_point(phase[p],lag,phase[q]))
    return m,curves


def main():
    args,groups=read_arguments(Path(__file__).with_name("config.yaml"))
    cfg=load_config(args.config,Path(__file__).with_name("config.yaml"))

    samples=[];curves=[]
    for group,sample,x in read_samples(groups,cfg,list(cfg["phases"].values())):
        m,c=evaluate(x,cfg)
        samples.append({"group":group,"sample":sample,**m})
        for name,(r,v) in c.items():
            add_curve(curves,group,sample,name,r,v)
    save_tables(args.output,samples,curves)


if __name__=="__main__":
    main()
