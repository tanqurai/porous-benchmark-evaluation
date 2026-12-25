# import libraries
import heapq

import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve

from common.morphology import AXES,neighbours
from common.topology import graph_components

# smoothing and peak-search radius of the distance map
SNOW={"sigma":0.4,"r_max":4}
# width in voxels of the artificial pores on the outer faces
BOUNDARY_WIDTH=3


def extract_network(pore,boundary="surface_pores"):
    # SNOW2 network of the pore space, artificial pores on the outer faces are only added for boundary_pores
    if pore.all() or not pore.any():
        return simple_network(np.zeros(pore.shape,int))
    import porespy as ps
    width=BOUNDARY_WIDTH if boundary=="boundary_pores" else 0
    try:
        r=ps.networks.snow2(phases=pore.astype(np.uint8),boundary_width=width,voxel_size=1,accuracy="standard",**SNOW)
    except IndexError:
        # PoreSpy stops when no pore has a neighbour, any other cause is a real error
        regions=ps.filters.snow_partitioning(pore,**SNOW).regions
        for axis in range(3):
            i,j=neighbours(regions,axis)
            if ((i>0)&(j>0)&(i!=j)).any():
                raise
        return simple_network(regions)
    net=r.network
    out={
        "edges":np.asarray(net["throat.conns"],int),
        "volume":np.maximum(net["pore.volume"],1e-12),
        "diameter":np.maximum(net["throat.inscribed_diameter"],1e-6),
        "area":np.maximum(net["throat.cross_sectional_area"],1e-12),
        "length":np.maximum(net["throat.total_length"],1e-6)
    }
    # pores that touch each face of the volume, the outer layers of artificial pores are cut off
    inside=r.regions[tuple(slice((n-k)//2,(n+k)//2) for n,k in zip(r.regions.shape,pore.shape))]
    artificial=~np.isin(net["pore.region_label"],inside)
    out["artificial"]=artificial
    out["surface"]=surface_pores(inside,net["pore.region_label"])
    out["faces"]=out["surface"]
    if width:
        # the outer layer of a face without pores holds no artificial pore of this face
        end=surface_pores(r.regions,net["pore.region_label"])
        out["faces"]={k:v[artificial[v]] for k,v in end.items()}
    return out


def interior_network(net):
    # the same network without artificial pores
    keep=~net["artificial"]
    if keep.all():
        return net
    index=np.cumsum(keep)-1
    inside=keep[net["edges"]].all(axis=1)
    faces={k:index[v] for k,v in net["surface"].items()}
    out={k:net[k][inside] for k in ("diameter","area","length")}
    return {**out,"edges":index[net["edges"][inside]],"volume":net["volume"][keep],"artificial":np.zeros(keep.sum(),bool),"faces":faces,"surface":faces}


def surface_pores(regions,labels):
    # find pores that touch each face of the volume
    index={int(v):i for i,v in enumerate(labels)}
    faces={}
    for axis in range(3):
        for side in (0,-1):
            ids=np.unique(np.take(regions,side,axis=axis))
            faces[axis,side]=np.array([index[v] for v in ids if v in index],dtype=int)
    return faces


def simple_network(regions):
    # pores without any throat
    labels,volume=np.unique(regions[regions>0],return_counts=True)
    none=np.zeros(0)
    faces=surface_pores(regions,labels)
    return {"edges":np.zeros((0,2),int),"volume":volume.astype(float),"diameter":none,"area":none,"length":none,
            "artificial":np.zeros(len(labels),bool),"faces":faces,"surface":faces}


def coordination_number(net):
    # mean number of throats per pore
    n=len(net["volume"])
    return 2*len(net["edges"])/n if n else np.nan


def largest_network_fraction(net):
    # share of pores in the largest connected part of the network
    n=len(net["volume"])
    return np.bincount(graph_components(n,net["edges"])[1]).max()/n if n else np.nan


def percolating_pores(net,axis):
    # pores in the parts of the network that join both opposite faces
    labels=graph_components(len(net["volume"]),net["edges"])[1]
    return np.isin(labels,np.intersect1d(labels[net["faces"][axis,0]],labels[net["faces"][axis,-1]]))


def network_flow(n,edges,g,inlet,outlet):
    # solve mass conservation for a unit pressure drop, undefined without a connected path
    if not len(edges):
        return np.nan
    labels=graph_components(n,edges)[1]
    keep=np.isin(labels,np.intersect1d(labels[inlet],labels[outlet]))
    if not keep.any():
        return np.nan

    i,j=edges.T
    a=coo_matrix((np.r_[g,g],(np.r_[i,j],np.r_[j,i])),shape=(n,n)).tocsr()
    lap=(diags(np.asarray(a.sum(axis=1)).ravel())-a).tocsr()

    p=np.zeros(n)
    p[inlet]=1
    fixed=np.zeros(n,bool)
    fixed[inlet]=fixed[outlet]=True
    free=np.nonzero(keep&~fixed)[0]
    known=np.nonzero(fixed)[0]
    if len(free):
        p[free]=spsolve(lap[free][:,free],-lap[free][:,known]@p[known])
    inlet=inlet[keep[inlet]]
    return max(float((lap[inlet]@np.where(keep,p,0)).sum()),0)


def network_transport(net,phi,shape):
    n=len(net["volume"])
    # Poiseuille conductance for flow and area over length for diffusion
    gh=np.pi*(net["diameter"]/2)**4/(8*net["length"])
    gd=net["area"]/net["length"]
    out={}
    for name,axis in AXES.items():
        a,b=net["faces"][axis,0],net["faces"][axis,-1]
        k=tau=np.nan
        # without pores, or when one pore touches both faces, the network cannot describe the flow
        if n and not len(np.intersect1d(a,b)):
            # cross-section divided by length
            size=np.prod(shape)/shape[axis]**2
            q=network_flow(n,net["edges"],gh,a,b)
            d=network_flow(n,net["edges"],gd,a,b)/size
            # a blocked axis has no flow and no tortuosity
            k=q/size if np.isfinite(q) else 0.0
            tau=phi/d if d>0 else np.nan
        out[f"network_permeability_{name}"]=k
        out[f"network_tortuosity_{name}"]=tau

    # average over the axes with a defined value
    for m in ("network_permeability","network_tortuosity"):
        v=np.array([out[f"{m}_{a}"] for a in AXES])
        out[m]=v[np.isfinite(v)].mean() if np.isfinite(v).any() else np.nan
    return out


def critical_radius(net):
    # the entry radius of a pore is the narrowest throat on the widest path from the outer surface
    n=len(net["volume"])
    links=[[] for _ in range(n)]
    for (u,v),r in zip(net["edges"],net["diameter"]/2):
        links[u].append((v,r))
        links[v].append((u,r))

    score=np.zeros(n)
    start=np.unique(np.concatenate(list(net["faces"].values())))
    score[start]=np.inf
    queue=[(-np.inf,s) for s in start]
    while queue:
        s,u=heapq.heappop(queue)
        for v,r in links[u]:
            c=min(-s,r)
            if c>score[v]:
                score[v]=c
                heapq.heappush(queue,(-c,v))

    # r50 is the median entry radius weighted by pore volume, surface pores have no entry throat and are left out
    m=(score>0)&np.isfinite(score)
    if not m.any():
        return np.nan
    order=np.argsort(score[m])
    w=np.cumsum(net["volume"][m][order])
    return np.interp(0.5,w/w[-1],score[m][order])
