# import libraries
import numpy as np
from scipy import ndimage as ndi

# volumes are stored in z, y, x order
AXES={"z":0,"y":1,"x":2}


def neighbours(x,axis,r=1):
    n=x.shape[axis]
    a=np.moveaxis(x,axis,0)[:n-r]
    b=np.moveaxis(x,axis,0)[r:]
    return a,b


def interface_density(x):
    # fraction of face-neighbouring voxel pairs with different labels, along each axis and in total
    out={};changed=0;faces=0
    for axis,name in enumerate("zyx"[-x.ndim:]):
        a,b=neighbours(x,axis)
        c=int(np.count_nonzero(a!=b))
        out[name]=c/a.size
        changed+=c;faces+=a.size
    out["total"]=changed/faces
    return out


def pair_interface_density(x,p,q):
    # fraction of face-neighbouring voxel pairs that join phases p and q
    count=0;faces=0
    for axis in range(x.ndim):
        a,b=neighbours(x,axis)
        count+=int(np.count_nonzero(((a==p)&(b==q))|((a==q)&(b==p))))
        faces+=a.size
    return count/faces


def triple_phase_contact(x,phases):
    # fraction of 2x2x2 windows that contain all three phases
    found=np.ones([n-1 for n in x.shape],dtype=bool)
    for p in phases:
        m=x==p
        for axis in range(3):
            a,b=neighbours(m,axis)
            m=np.moveaxis(a|b,0,axis)
        found&=m
    return float(found.mean())


def chord_lengths(mask,axis):
    # lengths of all straight runs along one axis, including runs that touch the border
    lines=np.moveaxis(mask,axis,-1).reshape(-1,mask.shape[axis])
    d=np.diff(np.pad(lines,((0,0),(1,1))).astype(np.int8),axis=1)
    start=np.nonzero(d==1)[1]
    end=np.nonzero(d==-1)[1]
    return end-start


def mean_intercept_length(mask,axis):
    # mean chord length along one axis
    c=chord_lengths(mask,axis)
    return c.mean() if len(c) else np.nan


def chord_distribution(mask,max_chord):
    # share of chords with length 1 to max_chord over all axes, the last bin holds all longer chords
    c=np.concatenate([chord_lengths(mask,axis) for axis in range(3)])
    h=np.bincount(np.minimum(c,max_chord+1),minlength=max_chord+2)[1:]
    return np.arange(1,max_chord+2),h/h.sum() if len(c) else np.full(len(h),np.nan)


def lineal_path(mask,axis,max_r):
    # probability that a segment of r voxels, from r=1, lies fully inside the phase and the volume
    n=mask.shape[axis]
    lines=mask.size//n
    count=np.bincount(chord_lengths(mask,axis),minlength=n+1)
    length=np.arange(n+1)
    return np.array([(count*np.maximum(length-r+1,0)).sum()/(lines*(n-r+1)) for r in range(1,max_r+1)])


def block_mean(x,w):
    # average over non-overlapping blocks, incomplete blocks at the border are dropped
    n=[k//w for k in x.shape]
    x=x[tuple(slice(k*w) for k in n)]
    return x.reshape([v for k in n for v in (k,w)]).mean(axis=tuple(range(1,2*x.ndim,2)))


def local_entropy(phases,w):
    # Shannon entropy of the phase fractions in every block, 1 when all phases have equal shares
    p=np.stack([block_mean(m,w) for m in phases])
    return -(p*np.log(np.where(p>0,p,1))).sum(axis=0)/np.log(len(p))


def majority_downsample(mask,factor):
    # a block belongs to the phase when at least half of its voxels do
    if min(mask.shape)<factor:
        raise ValueError(f"cannot downsample shape {mask.shape} by {factor}")
    return block_mean(mask.astype(float),factor)>=0.5


def pore_diameter(mask):
    # twice the distance to the nearest solid voxel, undefined without solid
    if mask.all():
        return np.zeros(0)
    return 2*ndi.distance_transform_edt(mask)[mask]


def local_thickness(mask,step):
    # diameter of the largest sphere inside the phase that covers each voxel, undefined without solid
    if mask.all() or not mask.any():
        return np.zeros(0)
    import porespy as ps
    d=ndi.distance_transform_edt(mask)
    # tested radii start at 1 and grow by the same factor in every volume
    n=int(np.log(d.max())/np.log(1+step))
    return 2*ps.filters.local_thickness(mask,dt=d,method="dt",sizes=(1+step)**np.arange(n,-1,-1.0))[mask]
