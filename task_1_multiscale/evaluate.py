# import libraries
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.correlation import radial_power_spectrum,radial_two_point
from common.io import load_config,read_arguments,read_samples
from common.morphology import AXES,chord_distribution,interface_density,pore_diameter
from common.network import extract_network,network_transport,percolating_pores
from common.statistics import add_curve,save_tables
from common.topology import component_metrics,signed_euler
from common.transport import finite_difference_transport


def evaluate(pore,cfg,skip_optional=False):
    lag=min(cfg["max_lag"],min(pore.shape)//2)
    radii=np.arange(1,cfg["max_radius"]+1)

    # calculate morphology and connectivity
    d=pore_diameter(pore)
    c=component_metrics(pore)
    m={
        "porosity":pore.mean(),
        "mean_pore_diameter":d.mean() if len(d) else np.nan,
        "interface_density":interface_density(pore)["total"],
        "largest_component_fraction":c["largest_component_fraction"],
        "disconnected_fraction":c["disconnected_fraction"],
        "euler":signed_euler(pore)
    }

    # fraction of pore voxels whose distance to the solid is at least the given radius
    size=np.array([(d/2>=x).mean() if len(d) else np.nan for x in radii])
    m["pore_size_function_auc"]=np.trapezoid(size,radii)

    curves={
        "s2_radial":(np.arange(lag+1),radial_two_point(pore,lag)),
        "psd":(np.arange(1,lag+1),radial_power_spectrum(pore,lag)),
        "chord_pore":chord_distribution(pore,cfg["max_chord"]),
        "chord_solid":chord_distribution(~pore,cfg["max_chord"]),
        "pore_size_function":(radii,size)
    }

    if not skip_optional:
        m.update(finite_difference_transport(pore))
        net=extract_network(pore,cfg["network_boundary"])
        t=network_transport(net,pore.mean(),pore.shape)
        m.update({k:v for k,v in t.items() if k.startswith("network_permeability")})
        for a,axis in AXES.items():
            p=percolating_pores(net,axis)
            m[f"network_percolating_fraction_{a}"]=p.mean() if len(p) else np.nan
    return m,curves


def main():
    args,groups=read_arguments(Path(__file__).with_name("config.yaml"),["PoreSpy","OpenPNM"])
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
