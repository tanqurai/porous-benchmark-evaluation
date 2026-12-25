# import libraries
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import euler_number
from skimage.morphology import skeletonize

from common.morphology import AXES


# default for connected components, the background uses the other value
TOPOLOGY=26
# paths and transport need voxels that share a face
TRANSPORT=6


def label_components(mask,connectivity=TOPOLOGY):
    s=ndi.generate_binary_structure(3,{6:1,26:3}[connectivity])
    labels,n=ndi.label(mask,structure=s)
    sizes=np.bincount(labels.ravel(),minlength=n+1)
    sizes[0]=0
    return labels,n,sizes


def component_metrics(mask):
    return component_summary(*label_components(mask)[1:])


def component_summary(n,sizes):
    # fractions are undefined for an empty phase
    largest=sizes.max()/sizes.sum() if n else np.nan
    return {"components":n,"largest_component_fraction":largest,"disconnected_fraction":1-largest}


def percolation_metrics(mask):
    # a face-connected component percolates when it touches both opposite faces
    labels,_,sizes=label_components(mask,TRANSPORT)
    total=mask.sum()
    out={}
    for name,axis in AXES.items():
        first=np.unique(np.take(labels,0,axis=axis))
        last=np.unique(np.take(labels,-1,axis=axis))
        ids=np.intersect1d(first,last)
        ids=ids[ids>0]
        out[f"percolates_{name}"]=int(len(ids)>0)
        out[f"percolating_fraction_{name}"]=sizes[ids].sum()/total if total else np.nan
    return out


def signed_euler(mask):
    # signed Euler characteristic, 3 is the scikit-image value for 26 neighbours
    return int(euler_number(mask,connectivity=3))


def betti_numbers(mask):
    # the same convention as the Euler characteristic
    chi=signed_euler(mask)
    b0=label_components(mask)[1]
    labels,n,_=label_components(~mask,6)

    # cavities are background components that do not reach the border
    faces=[np.take(labels,i,axis=axis).ravel() for axis in range(3) for i in (0,-1)]
    outside=np.unique(np.concatenate(faces))
    b2=n-np.count_nonzero(outside)
    return b0,b0+b2-chi,b2


def skeleton_largest_fraction(mask):
    # share of skeleton voxels in the largest connected part of the skeleton
    sk=skeletonize(mask).astype(bool)
    if not sk.any():
        return np.nan
    sizes=label_components(sk)[2]
    return sizes.max()/sk.sum()


def graph_components(n,edges):
    a=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(n,n))
    return connected_components(a,directed=False)
