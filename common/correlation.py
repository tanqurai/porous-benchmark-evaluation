# import libraries
import hashlib
from functools import lru_cache

import numpy as np
from scipy import fft
from scipy import ndimage as ndi

from common.morphology import neighbours


@lru_cache(maxsize=2)
def lag_shells(lags):
    # distance of every lag vector in the nearest integer shell
    r=sum(d**2 for d in lag_grid(lags))
    return np.rint(np.sqrt(r)).astype(np.int32).ravel()


def lag_grid(lags):
    return np.meshgrid(*[np.arange(-n,n+1) for n in lags],indexing="ij",sparse=True)


def pair_counts(a,max_r,b=None):
    # number of voxel pairs at every lag vector up to max_r along each axis
    lags=tuple(min(max_r,n-1) for n in a.shape)
    # the padding keeps opposite faces apart, so only pairs inside the volume are counted
    shape=[fft.next_fast_len(n+k,real=True) for n,k in zip(a.shape,lags)]
    f=fft.rfftn(a.astype(np.float64),shape,workers=-1)
    f=f.real**2+f.imag**2 if b is None else np.conj(f)*fft.rfftn(b.astype(np.float64),shape,workers=-1)
    c=fft.irfftn(f,shape,workers=-1)
    return np.rint(c[np.ix_(*[np.arange(-k,k+1) for k in lags])]),lags


def valid_pairs(shape,lags):
    # number of voxel pairs that fit inside the volume at every lag vector
    out=1.0
    for n,d in zip(shape,lag_grid(lags)):
        out=out*(n-np.abs(d))
    return out


def shell_sum(values,lags,max_r):
    return np.bincount(lag_shells(lags),weights=values.ravel(),minlength=max_r+1)[:max_r+1]


def radial_two_point(a,max_r,b=None):
    # share of all voxel pairs in a distance shell with both voxels in the phase
    c,lags=pair_counts(a,max_r,b)
    return shell_sum(c,lags,max_r)/shell_sum(valid_pairs(a.shape,lags),lags,max_r)


def two_point_axis(a,axis,max_r,b=None):
    # two-point probability along one axis, only pairs inside the volume are used
    b=a if b is None else b
    return np.array([(neighbours(a,axis,r)[0]&neighbours(b,axis,r)[1]).mean() for r in range(max_r+1)])


def radial_variogram(a,s2):
    # half of the share of voxel pairs in a distance shell with different values
    # s2 is the radial two-point correlation, the first term is the share of pairs with one voxel in the phase
    return radial_two_point(a,len(s2)-1,np.ones(a.shape,bool))-s2


def variogram_axis(a,axis,max_r):
    # half of the share of voxel pairs along one axis with different values
    return np.array([np.not_equal(*neighbours(a,axis,r)).mean()/2 for r in range(max_r+1)])


def radial_cluster(labels,sizes,max_r):
    # share of all voxel pairs in a distance shell with both voxels in the same component
    # single voxels only pair with themselves
    pairs=np.zeros(max_r+1)
    pairs[0]=(sizes==1).sum()

    # count the voxel pairs inside every other component
    boxes=ndi.find_objects(labels)
    for i in np.nonzero(sizes>1)[0]:
        pairs+=shell_sum(*pair_counts(labels[boxes[i-1]]==i,max_r),max_r)
    lags=tuple(min(max_r,n-1) for n in labels.shape)
    return pairs/shell_sum(valid_pairs(labels.shape,lags),lags,max_r)


def sampled_radial_cluster(labels,n,max_r,probes=8,seed=0,periodic=True):
    # estimate of the same share, every component gets a random sign and only pairs in one component add up
    rng=np.random.default_rng(seed)
    if periodic:
        # opposite faces are neighbours, so every lag has the same number of pairs
        shape=labels.shape
    else:
        lags=tuple(min(max_r,k-1) for k in labels.shape)
        shape=[fft.next_fast_len(k+d,real=True) for k,d in zip(labels.shape,lags)]

    power=0
    for _ in range(probes):
        signs=rng.choice(np.array([-1,1],dtype=np.float32),size=n+1)
        signs[0]=0
        f=fft.rfftn(signs[labels],shape,workers=-1)
        power=power+(f.real**2+f.imag**2)
    c=fft.irfftn(power/probes,shape,workers=-1)

    if not periodic:
        c=c[np.ix_(*[np.arange(-d,d+1) for d in lags])].astype(float)
        return shell_sum(c,lags,max_r)/shell_sum(valid_pairs(labels.shape,lags),lags,max_r)
    # the shortest distance over the periodic border gives the shell
    r=0
    for d in np.meshgrid(*[np.minimum(np.arange(k),k-np.arange(k)) for k in shape],indexing="ij",sparse=True):
        r=r+d.astype(float)**2
    r=np.rint(np.sqrt(r)).astype(np.int32).ravel()
    pairs=np.bincount(r,weights=c.ravel(),minlength=max_r+1)[:max_r+1]
    return pairs/labels.size/np.bincount(r,minlength=max_r+1)[:max_r+1]


def volume_seed(seed,mask):
    # different volumes get different random signs, and equal volumes give equal results in every run
    return int.from_bytes(hashlib.sha256(f"{seed}|{mask.shape}|".encode()+np.packbits(mask).tobytes()).digest()[:4],"little")


def cluster_axis(labels,axis,max_r):
    # probability that two voxels share a component along one axis, only pairs inside the volume are used
    out=[]
    for r in range(max_r+1):
        a,b=neighbours(labels,axis,r)
        out.append(((a>0)&(a==b)).mean())
    return np.array(out)


def radial_power_spectrum(a,max_k):
    # discrete Fourier transform without the mean, as a share of the total power
    p=np.abs(fft.fftn(a-a.mean(),workers=-1))**2
    p.flat[0]=0
    total=p.sum()
    if not total:
        return np.full(max_k,np.nan)

    # frequency in cycles per shortest side, in the nearest integer shell
    k=0
    for d in np.meshgrid(*[np.fft.fftfreq(n)*min(a.shape) for n in a.shape],indexing="ij",sparse=True):
        k=k+d**2
    k=np.rint(np.sqrt(k)).astype(np.int32).ravel()
    return (np.bincount(k,weights=p.ravel())/np.maximum(np.bincount(k),1))[1:max_k+1]/total


def integral_length(rho):
    # integrate the normalised autocovariance up to its first non-positive value
    stop=np.nonzero(rho[1:]<=0)[0]
    stop=stop[0]+1 if len(stop) else len(rho)-1
    return np.trapezoid(np.clip(rho[:stop+1],0,None))
