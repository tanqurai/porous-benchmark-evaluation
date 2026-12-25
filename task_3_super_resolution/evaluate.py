# import libraries
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio,structural_similarity

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.correlation import radial_power_spectrum,radial_two_point
from common.io import list_samples,load_config,read_arguments
from common.morphology import block_mean,interface_density
from common.statistics import add_curve,save_tables


def natural_order(name):
    # sort by image number, so 2 comes before 10
    return [int(t) if t.isdecimal() else t for t in re.split(r"(\d+)",name.lower())]


def read_images(folder,names=None):
    # images are paired by file name without the extension
    files={f.stem:f for f in list_samples(folder,(".png",".tif",".tiff"))}
    names=names or sorted(files,key=natural_order)
    missing=[k for k in names if k not in files]
    extra=[k for k in files if k not in names]
    if missing or extra:
        text="; ".join(f"{t}: {', '.join(v[:5])}{' ...' if len(v)>5 else ''}" for t,v in (("missing",missing),("extra",extra)) if v)
        raise ValueError(f"{folder}: file names must match the reference images ({text})")
    return names,[np.asarray(Image.open(files[k]).convert("L"),dtype=np.float32) for k in names]


def resize(x,shape,method):
    x=Image.fromarray(np.clip(x,0,255).astype(np.uint8))
    return np.asarray(x.resize(shape[::-1],method),dtype=np.float32)


def psnr(a,b):
    # identical images have an infinite value
    with np.errstate(divide="ignore"):
        return peak_signal_noise_ratio(a,b,data_range=255)


def evaluate(hr,lr,x,cfg):
    if x.shape!=hr.shape:
        raise ValueError(f"generated image has shape {x.shape}, reference has {hr.shape}")
    a=hr>=cfg["threshold"]
    b=x>=cfg["threshold"]
    d=x.astype(float)-hr

    # phase overlap is undefined when both images have no foreground
    tp=(a&b).sum()
    total=a.sum()+b.sum()
    iou=tp/(a|b).sum() if total else np.nan
    dice=2*tp/total if total else np.nan

    # calculate local fractions and radial curves of both segmented images
    w=np.abs(block_mean(b,cfg["local_window"])-block_mean(a,cfg["local_window"]))
    lag=min(cfg["max_lag"],min(hr.shape)//2)
    ca,cb=[(radial_two_point(v,lag),radial_power_spectrum(v,lag)) for v in (a,b)]

    # return to low resolution and compare with the low-resolution input
    back=resize(x,lr.shape,Image.BICUBIC)
    m={
        "psnr":psnr(hr,x),
        "ssim":structural_similarity(hr,x,data_range=255),
        "mse":(d**2).mean(),
        "mae":np.abs(d).mean(),
        "phase_fraction_error":abs(b.mean()-a.mean()),
        "iou":iou,
        "dice":dice,
        "local_fraction_mae":w.mean() if w.size else np.nan,
        "interface_density_error":abs(interface_density(b)["total"]-interface_density(a)["total"]),
        "s2_radial_mae":np.abs(cb[0]-ca[0]).mean(),
        "psd_mae":np.abs(cb[1]-ca[1]).mean(),
        "lr_consistency_psnr":psnr(lr,back)
    }
    return m,ca,cb


def main():
    args,groups=read_arguments(Path(__file__).with_name("config.yaml"),paired=True)
    cfg=load_config(args.config,Path(__file__).with_name("config.yaml"))
    names,hr=read_images(groups.pop("reference"))
    lr=read_images(args.low_resolution,names)[1]

    # interpolation baselines are made from the low-resolution input
    images={
        "nearest":[resize(x,h.shape,Image.NEAREST) for x,h in zip(lr,hr)],
        "bicubic":[resize(x,h.shape,Image.BICUBIC) for x,h in zip(lr,hr)]
    }
    for name,folder in groups.items():
        images[name]=read_images(folder,names)[1]

    samples=[];curves=[]
    for name,x in images.items():
        for i in range(len(hr)):
            m,ca,cb=evaluate(hr[i],lr[i],x[i],cfg)
            samples.append({"group":name,"sample":i,**m})
            for group,(s2,psd) in (("reference",ca),(name,cb)):
                # the reference curves are the same for every group
                if group!="reference" or name=="nearest":
                    add_curve(curves,group,i,"s2_radial",range(len(s2)),s2)
                    add_curve(curves,group,i,"psd",range(1,len(psd)+1),psd)
        print(name)
    # curve errors are calculated for each image pair above
    save_tables(args.output,samples,curves,paired=True)


if __name__=="__main__":
    main()
