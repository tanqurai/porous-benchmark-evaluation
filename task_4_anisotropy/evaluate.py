# import libraries
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.correlation import cluster_axis,integral_length,pair_counts,two_point_axis,valid_pairs,variogram_axis
from common.io import load_config,read_arguments,read_samples
from common.morphology import AXES,interface_density,lineal_path,majority_downsample,mean_intercept_length
from common.statistics import add_curve,save_tables,table_path
from common.topology import component_summary,label_components,percolation_metrics
from common.transport import finite_difference_transport


def weighted_tensor(v,w):
    # vectors are stored in x, y, z order, a volume without interfaces has no tensor
    if not w.sum():
        return np.full((3,3),np.nan)
    return np.einsum("n,ni,nj->ij",w,v,v)/w.sum()


def normalised_autocovariance(mask,max_r):
    # covariance of the two overlapping parts of the volume at every lag vector, divided by the value at zero lag
    c,lags=pair_counts(mask,max_r)
    n=valid_pairs(mask.shape,lags)
    a=pair_counts(mask,max_r,np.ones(mask.shape))[0]/n
    # the second part at lag d is the first part at lag -d
    phi=mask.mean()
    return (c/n-a*a[::-1,::-1,::-1])/(phi*(1-phi)),lags


def correlation_tensor(mask):
    # second moment of the central lobe of the normalised autocovariance
    if mask.all() or not mask.any():
        return np.full((3,3),np.nan)
    r=16
    while True:
        rho,lags=normalised_autocovariance(mask,r)
        # the central lobe is the face-connected region around zero lag with values of at least 0.2
        labels=ndi.label(rho>=0.2)[0]
        lobe=labels==labels[lags]
        # include longer lags until the whole lobe is found
        reach=[np.nonzero(lobe.any(axis=tuple(k for k in range(3) if k!=i)))[0][-1]-lags[i] for i in range(3)]
        if all(d<k or k==n-1 for d,k,n in zip(reach,lags,mask.shape)):
            break
        r*=2
    lobe[lags]=False
    v=(np.argwhere(lobe)-lags)[:,::-1].astype(float)
    return weighted_tensor(v,rho[lobe])


def surface_tensor(mask):
    # orientation of surface normals weighted by triangle area
    if mask.all() or not mask.any():
        return np.full((3,3),np.nan)
    v,f,_,_=marching_cubes(mask.astype(np.float32),level=0.5,allow_degenerate=False)
    t=v[f].astype(float)
    n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])[:,::-1]
    size=np.linalg.norm(n,axis=1)
    keep=size>1e-12
    return weighted_tensor(n[keep]/size[keep,None],size[keep]/2)


def gradient_tensor(mask,sigma,percentile):
    s=ndi.gaussian_filter(mask.astype(np.float32),sigma=sigma)
    g=np.stack(np.gradient(s)[::-1],axis=-1).reshape(-1,3)
    size=np.linalg.norm(g,axis=1)
    keep=size>np.percentile(size,percentile)
    return weighted_tensor(g[keep]/size[keep,None],size[keep])


def mean_tensor(tensors):
    t=[v for v in tensors if np.isfinite(v).all()]
    return np.mean(t,axis=0) if t else np.full((3,3),np.nan)


def principal_direction(t):
    # main axis of a tensor, eigenvalues are returned in increasing order
    return np.linalg.eigh(t)[1][:,-1] if np.isfinite(t).all() else np.full(3,np.nan)


def evaluate(mask,cfg,skip_optional=False):
    rate=interface_density(mask)
    percolation=percolation_metrics(mask)
    c=label_components(mask)[1:]
    phi=mask.mean()
    m={
        "porosity":phi,
        "transition_ratio_xz":rate["x"]/rate["z"] if rate["z"] else np.nan,
        "transition_ratio_yz":rate["y"]/rate["z"] if rate["z"] else np.nan,
        "largest_component_fraction":component_summary(*c)["largest_component_fraction"]
    }

    lag=min(cfg["max_lag"],min(mask.shape)//2)
    r=np.arange(lag+1)
    curves={}
    # the cluster function uses the reduced volume, its lags are given in voxels of the full volume
    step=cfg["cluster_downsample"]
    labels=label_components(majority_downsample(mask,step))[0]
    rc=np.arange(lag//step+1)*step
    for a,axis in AXES.items():
        # the autocovariance is undefined for a single phase
        rho=two_point_axis(mask,axis,lag)-phi**2
        rho=rho/(phi*(1-phi)) if 0<phi<1 else np.full(lag+1,np.nan)
        path=lineal_path(mask,axis,lag)
        cluster=cluster_axis(labels,axis,lag//step)
        m[f"transition_rate_{a}"]=rate[a]
        m[f"correlation_length_{a}"]=integral_length(rho)
        m[f"mean_intercept_length_{a}"]=mean_intercept_length(mask,axis)
        m[f"lineal_path_auc_{a}"]=np.trapezoid(path)
        m[f"c2_auc_downsampled_{a}"]=np.trapezoid(cluster,rc)
        m[f"percolates_{a}"]=percolation[f"percolates_{a}"]
        curves[f"autocovariance_{a}"]=(r,rho)
        curves[f"variogram_{a}"]=(r,variogram_axis(mask,axis,lag))
        curves[f"lineal_path_{a}"]=(r[1:],path)
        curves[f"c2_downsampled_{a}"]=(rc[1:],cluster[1:])

    # calculate orientation tensors
    tensors={
        "correlation":correlation_tensor(mask),
        "surface":surface_tensor(mask),
        "gradient":gradient_tensor(mask,cfg["gradient_sigma"],cfg["gradient_percentile"])
    }
    t=tensors["correlation"]
    e=np.linalg.eigvalsh(t) if np.isfinite(t).all() else np.full(3,np.nan)
    m["correlation_anisotropy"]=1-e[0]/e[-1]

    if not skip_optional:
        m.update(finite_difference_transport(mask))
    return m,curves,tensors


def main():
    args,groups=read_arguments(Path(__file__).with_name("config.yaml"),["PoreSpy","OpenPNM"])
    cfg=load_config(args.config,Path(__file__).with_name("config.yaml"))

    samples=[];curves=[];tensors={}
    for group,sample,x in read_samples(groups,cfg):
        m,c,t=evaluate(x,cfg,args.skip_optional)
        samples.append({"group":group,"sample":sample,**m})
        for name,(r,v) in c.items():
            add_curve(curves,group,sample,name,r,v)
        for name,v in t.items():
            tensors.setdefault((name,group),[]).append(v)
    save_tables(args.output,samples,curves)

    # compare the group-mean tensors and their principal directions, sign has no meaning for an axis
    rows=[]
    for (name,group),t in tensors.items():
        if group!="reference":
            a=mean_tensor(tensors[name,"reference"])
            b=mean_tensor(t)
            angle=np.degrees(np.arccos(np.clip(abs(principal_direction(a)@principal_direction(b)),0,1)))
            rows.append({"group":group,"tensor":name,"principal_direction_error_deg":angle,"frobenius_error":np.linalg.norm(b-a)})
    pd.DataFrame(rows).to_csv(table_path(args.output,"orientation_errors"),index=False)


if __name__=="__main__":
    main()
