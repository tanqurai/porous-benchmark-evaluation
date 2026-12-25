# import libraries
import argparse
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import tifffile
import yaml


def list_samples(folder,types=(".npy",".tif",".tiff")):
    # hidden system files are skipped
    files=[f for f in Path(folder).iterdir() if f.suffix.lower() in types and not f.name.startswith(".")]
    if not files:
        raise FileNotFoundError(f"no samples in {folder}")
    if len({f.stem for f in files})<len(files):
        raise ValueError(f"{folder}: two files have the same name with different extensions")
    return sorted(files)


def load_volume(path,labels=None):
    if Path(path).suffix.lower()==".npy":
        x=np.load(path)
    else:
        x=tifffile.imread(path)
    x=np.squeeze(x)
    if x.ndim!=3:
        raise ValueError(f"{path}: expected a 3D volume, found shape {x.shape}")

    # two labels need to be 0 and one non-zero label, a volume with one label holds a single phase
    if labels is None:
        low,high=x.min(),x.max()
        if not np.isfinite([low,high]).all():
            raise ValueError(f"{path}: expected finite labels, found NaN or infinite values")
        if low!=high and (0 not in (low,high) or ((x!=low)&(x!=high)).any()):
            raise ValueError(f"{path}: expected a binary volume with label 0 and one non-zero label, for example 0 and 1 "
                             "or 0 and 255, or with a single label. Relabel the volume before evaluation")
    elif not np.isin(x,labels).all():
        raise ValueError(f"{path}: expected only labels {labels}")
    return x


def centre_crop(x,n):
    if min(x.shape)<n:
        raise ValueError(f"cannot crop shape {x.shape} to {n} voxels")
    i=[(s-n)//2 for s in x.shape]
    return x[i[0]:i[0]+n,i[1]:i[1]+n,i[2]:i[2]+n]


def read_samples(groups,cfg,labels=None):
    # return group name, sample name and volume for every file
    shape=None
    for group,folder in groups.items():
        for f in list_samples(folder):
            x=load_volume(f,labels)
            if cfg["crop"]:
                x=centre_crop(x,cfg["crop"])
            if shape and x.shape!=shape:
                raise ValueError(f"{f}: found shape {x.shape}, other volumes have {shape}. Set crop in the config to compare one size")
            shape=x.shape

            # binary volumes are returned as a mask of the evaluated phase
            if labels is None:
                x=x==0 if cfg["foreground"]=="zero" else x!=0
            print(group,f.name)
            yield group,f.stem,x


# smallest and largest valid value of each numeric setting
LIMITS={
    "max_lag":(1,None),
    "max_chord":(1,None),
    "max_radius":(2,None),
    "local_window":(1,None),
    "small_component":(2,None),
    "path_downsample":(1,None),
    "topology_downsample":(1,None),
    "persistence_size":(2,None),
    "thickness_step":(0.005,1),
    "correlation_min_samples":(2,None),
    "threshold":(1,255),
    "gradient_sigma":(0,None),
    "gradient_percentile":(0,100),
    "cluster_downsample":(1,None),
    "cluster_max_lag":(1,None),
    "cluster_probes":(1,None),
    "cluster_seed":(0,None)
}
# allowed values of each text setting
CHOICES={
    "foreground":("nonzero","zero"),
    "cluster_method":("exact","sampled"),
    "cluster_boundary":("finite","periodic"),
    "network_boundary":("boundary_pores","surface_pores")
}


def is_number(v,kind=(int,float)):
    return isinstance(v,kind) and not isinstance(v,bool) and np.isfinite(v)


def check_config(cfg,default):
    # every setting of the task is needed, and unknown names are usually spelling mistakes
    if not isinstance(cfg,dict):
        raise ValueError("expected settings in the form name: value")
    missing=[k for k in default if k not in cfg]
    unknown=[str(k) for k in cfg if k not in default]
    if missing or unknown:
        raise ValueError("; ".join(f"{t}: {', '.join(v)}" for t,v in (("missing settings",missing),("unknown settings",unknown)) if v))

    for k,v in cfg.items():
        if k in CHOICES:
            if v not in CHOICES[k]:
                raise ValueError(f"{k} must be {' or '.join(CHOICES[k])}, found {v}")
        elif k=="crop":
            if v is not None and (not is_number(v,int) or v<2):
                raise ValueError(f"crop must be empty or a whole number of at least 2, found {v}")
        elif k=="phases":
            if not isinstance(v,dict) or set(v)!=set(default[k]):
                raise ValueError(f"phases needs one label for each of {', '.join(default[k])}")
            if not all(is_number(i,int) for i in v.values()) or len(set(v.values()))<len(v):
                raise ValueError(f"phases needs different whole numbers as labels, found {v}")
        elif k=="local_windows":
            if not isinstance(v,list) or not v or not all(is_number(i,int) and i>0 for i in v) or len(set(v))<len(v):
                raise ValueError(f"local_windows needs a list of different positive whole numbers, found {v}")
        else:
            # sizes and counts are whole numbers
            low,high=LIMITS[k]
            decimal=k in ("threshold","thickness_step","gradient_sigma","gradient_percentile")
            if not is_number(v,(int,float) if decimal else int) or v<low or (high is not None and v>high):
                raise ValueError(f"{k} must be a {'number' if decimal else 'whole number'} of at least {low}"
                                 f"{f' and at most {high}' if high is not None else ''}, found {v}")
    if cfg.get("cluster_method")=="exact" and cfg["cluster_boundary"]!="finite":
        raise ValueError("cluster_method exact needs cluster_boundary finite")
    if cfg.get("gradient_percentile")==100:
        raise ValueError("gradient_percentile must be below 100, no gradient is left otherwise")


def load_config(path,default=None):
    # settings are checked against the config file of the task
    with open(path) as f:
        cfg=yaml.safe_load(f)
    if default is not None:
        with open(default) as f:
            default=yaml.safe_load(f)
        try:
            check_config(cfg,default)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None
    return cfg


def read_arguments(config,packages=(),paired=False):
    p=argparse.ArgumentParser()
    p.add_argument("--reference",required=True,help="folder with reference samples")
    if paired:
        p.add_argument("--low-resolution",required=True,help="folder with low-resolution inputs")
    p.add_argument("--generated",required=True,nargs="+",help="one or more folders with generated samples")
    p.add_argument("--name",nargs="+",help="label for each generated folder, the folder name is used by default")
    p.add_argument("--output",default="metrics.csv",help="metric table, other tables are saved beside it")
    p.add_argument("--config",default=config,help="evaluation settings")
    if packages:
        p.add_argument("--skip-optional",action="store_true",help="skip metrics that need "+" or ".join(packages))
    args=p.parse_args()

    if Path(args.output).suffix!=".csv":
        p.error("--output must be a .csv file")
    names=args.name or [Path(g).resolve().name for g in args.generated]
    if len(names)!=len(args.generated):
        p.error("give one --name for each generated folder")
    reserved={"reference","nearest","bicubic"} if paired else {"reference"}
    if len(set(names))<len(names) or reserved&set(names):
        p.error(f"generated groups need different names, reserved: {', '.join(sorted(reserved))}. Use --name")

    # check optional packages before the first volume is evaluated
    for k in packages:
        if not args.skip_optional and find_spec(k.lower()) is None:
            p.error(f"{k} is required for some metrics of this task. Install with "
                    "'pip install -r requirements-optional.txt' or use --skip-optional")

    # reference always comes first
    return args,{"reference":args.reference,**dict(zip(names,args.generated))}
