# import libraries
import numpy as np

from common.morphology import AXES
from common.topology import percolation_metrics


def finite_difference_transport(mask):
    # PoreSpy is only needed for this metric
    import porespy as ps

    # the solver moves flux through voxel faces, so the check uses the same neighbours
    c=percolation_metrics(mask)
    out={}
    for name,axis in AXES.items():
        if not c[f"percolates_{name}"]:
            # a blocked direction carries no steady flux, so diffusivity is zero and tortuosity is undefined
            out[f"dstar_{name}"]=0.0
            out[f"dstar_percolating_{name}"]=np.nan
            out[f"tortuosity_{name}"]=np.nan
            out[f"formation_factor_{name}"]=np.nan
            continue
        r=ps.simulations.tortuosity_fd(mask,axis=axis)
        d=1/r.formation_factor
        out[f"dstar_{name}"]=d
        out[f"dstar_percolating_{name}"]=d
        out[f"tortuosity_{name}"]=r.tortuosity
        out[f"formation_factor_{name}"]=r.formation_factor
    return out
