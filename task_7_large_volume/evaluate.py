# import libraries
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.correlation import radial_cluster,radial_two_point,radial_variogram,sampled_radial_cluster,volume_seed
from common.ensemble import compare_ensembles,sd_ratios
from common.io import load_config,read_arguments,read_samples
from common.morphology import AXES,block_mean,interface_density,lineal_path,local_thickness,majority_downsample,pore_diameter
from common.network import coordination_number,critical_radius,extract_network,interior_network,network_transport
from common.statistics import add_curve,save_tables,table_path
from common.topology import betti_numbers,component_summary,label_components


def loop_persistence(mask,size):
    # total lifetime of loops while the pore space grows from its widest parts
    import gudhi
    small=majority_downsample(mask,max(min(mask.shape)//size,1))
    if small.all():
        # the distance to the solid is undefined without solid
        return np.nan
    d=ndi.distance_transform_edt(small).astype(np.float32)
    c=gudhi.CubicalComplex(top_dimensional_cells=-d)
    c.persistence(homology_coeff_field=2,min_persistence=0)
    i=c.persistence_intervals_in_dimension(1)
    i=i[np.isfinite(i[:,1])] if len(i) else np.zeros((0,2))
    return (i[:,1]-i[:,0]).sum()


def evaluate(pore,cfg,skip_optional=False):
    lag=min(cfg["max_lag"],min(pore.shape)//2)
    d=pore_diameter(pore)
    labels,n,sizes=label_components(pore)
    m={
        "porosity":pore.mean(),
        "interface_density":interface_density(pore)["total"],
        "mean_pore_diameter":d.mean() if len(d) else np.nan,
        "largest_component_fraction":component_summary(n,sizes)["largest_component_fraction"],
        "betti1":betti_numbers(pore)[1]
    }

    # variation of the local porosity inside one volume, undefined for one block or an empty phase
    for w in cfg["local_windows"]:
        if w<min(pore.shape):
            v=block_mean(pore,w)
            m[f"local_porosity_cv_{w}"]=v.std(ddof=1)/v.mean() if v.size>1 and v.any() else np.nan

    # calculate spatial curves
    r=np.arange(lag+1)
    s2=radial_two_point(pore,lag)
    if cfg["cluster_method"]=="sampled":
        seed=volume_seed(cfg["cluster_seed"],pore)
        c2=sampled_radial_cluster(labels,n,lag,cfg["cluster_probes"],seed,cfg["cluster_boundary"]=="periodic")
    else:
        c2=radial_cluster(labels,sizes,lag)
    curves={
        "s2_radial":(r,s2),
        "variogram_radial":(r,radial_variogram(pore,s2)),
        "c2_radial":(r,c2)
    }
    for a,axis in AXES.items():
        curves[f"lineal_path_{a}"]=(r[1:],lineal_path(pore,axis,lag))

    if not skip_optional:
        t=local_thickness(pore,cfg["thickness_step"])
        m["mean_local_thickness"]=t.mean() if len(t) else np.nan
        net=extract_network(pore,cfg["network_boundary"])
        m.update(network_transport(net,pore.mean(),pore.shape))
        # artificial pores are only needed for the flow
        net=interior_network(net)
        m["network_coordination_number"]=coordination_number(net)
        m["network_critical_radius_r50"]=critical_radius(net)
        m["h1_total_persistence_downsampled"]=loop_persistence(pore,cfg["persistence_size"])
    return m,curves


def main():
    args,groups=read_arguments(Path(__file__).with_name("config.yaml"),["PoreSpy","GUDHI"])
    cfg=load_config(args.config,Path(__file__).with_name("config.yaml"))

    samples=[];curves=[]
    for group,sample,x in read_samples(groups,cfg):
        m,c=evaluate(x,cfg,args.skip_optional)
        samples.append({"group":group,"sample":sample,**m})
        for name,(r,v) in c.items():
            add_curve(curves,group,sample,name,r,v)
    save_tables(args.output,samples,curves)

    samples=pd.DataFrame(samples)
    sd_ratios(samples).to_csv(table_path(args.output,"sd_ratios"),index=False)
    compare_ensembles(samples,cfg["correlation_min_samples"]).to_csv(table_path(args.output,"ensemble"),index=False)


if __name__=="__main__":
    main()
