# import libraries
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.correlation import cluster_axis
from common.io import load_config,read_arguments,read_samples
from common.morphology import AXES,chord_distribution,lineal_path,majority_downsample
from common.network import coordination_number,extract_network,largest_network_fraction
from common.statistics import add_curve,save_tables
from common.topology import betti_numbers,component_summary,label_components,percolation_metrics,signed_euler,skeleton_largest_fraction


def geodesic_tortuosity(mask,axis):
    # move through voxel faces from the first face until the opposite face is reached
    x=np.moveaxis(mask,axis,0)
    if len(x)<2:
        return np.nan
    front=np.zeros_like(x)
    front[0]=x[0]
    steps=0
    while not front[-1].any():
        new=ndi.binary_dilation(front,mask=x)
        if new.sum()==front.sum():
            return np.nan
        front=new
        steps+=1
    return steps/(len(x)-1)


def evaluate(pore,cfg,skip_optional=False):
    c=label_components(pore)[1:]
    percolation=percolation_metrics(pore)
    m={"porosity":pore.mean(),**component_summary(*c),**percolation,"euler":signed_euler(pore)}
    m["betti0"],m["betti1"],_=betti_numbers(pore)
    m["percolating_axes"]=sum(percolation[f"percolates_{a}"] for a in AXES)

    # paths are found in the reduced volume, the porosity is the one of the full volume
    small=majority_downsample(pore,cfg["path_downsample"])
    tau={a:geodesic_tortuosity(small,axis) for a,axis in AXES.items()}
    found=[t for t in tau.values() if np.isfinite(t)]
    for a,t in tau.items():
        m[f"geodesic_percolates_{a}"]=int(np.isfinite(t))
        # the phase also has to percolate at full resolution
        m[f"geodesic_diffusivity_proxy_{a}"]=pore.mean()/t if np.isfinite(t) and percolation[f"percolates_{a}"] else 0.0
    m["geodesic_tortuosity"]=np.mean(found) if found else np.nan

    lag=min(cfg["max_lag"],min(pore.shape)//2)
    r=np.arange(lag+1)
    curves={"chord_pore":chord_distribution(pore,cfg["max_chord"])}
    # the cluster function uses the reduced volume, its lags are given in voxels of the full volume
    step=cfg["cluster_downsample"]
    labels=label_components(majority_downsample(pore,step))[0]
    rc=np.arange(min(cfg["cluster_max_lag"]//step,min(labels.shape)-1)+1)
    for a,axis in AXES.items():
        curves[f"c2_downsampled_{a}"]=(rc[1:]*step,cluster_axis(labels,axis,rc[-1])[1:])
        curves[f"lineal_path_{a}"]=(r[1:],lineal_path(pore,axis,lag))

    # calculate simplified topology on the reduced volume
    half=majority_downsample(pore,cfg["topology_downsample"])
    m["components_downsampled"]=label_components(half)[1]
    m["skeleton_largest_component_fraction_downsampled"]=skeleton_largest_fraction(half)

    if not skip_optional:
        net=extract_network(pore)
        m["network_coordination_number"]=coordination_number(net)
        m["network_largest_component_fraction"]=largest_network_fraction(net)
    return m,curves


def main():
    args,groups=read_arguments(Path(__file__).with_name("config.yaml"),["PoreSpy"])
    cfg=load_config(args.config,Path(__file__).with_name("config.yaml"))

    samples=[];curves=[]
    for group,sample,x in read_samples(groups,cfg):
        m,c=evaluate(x,cfg,args.skip_optional)
        samples.append({"group":group,"sample":sample,**m})
        for name,(r,v) in c.items():
            add_curve(curves,group,sample,name,r,v)
    save_tables(args.output,samples,curves)


if __name__=="__main__":
    main()
