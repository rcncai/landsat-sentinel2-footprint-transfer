"""Draw measured HLS diagnostics from the saved, repeatable scientific tables."""

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from hls_v6_inputs import RESULTS


FIGURES = RESULTS / "figures"


def colocated_emit():
    d = pd.read_csv(RESULTS / "emit_hls_measured_footprints.csv").dropna(subset="simultaneous_l30_red")
    side = 32
    def plane(values):
        out = np.full((side,side),np.nan)
        out[d["row"],d["column"]] = values
        return out
    vals = [plane(d.emit_oli_red),plane(d.simultaneous_l30_red),
            plane(d.simultaneous_l30_red-d.emit_oli_red),plane(d.simultaneous_l30_nir-d.emit_oli_nir)]
    groups = ("EMIT spectrum → OLI red", "Landsat-8 L30 red", "L30 − EMIT red", "L30 − EMIT near infrared")
    colors = ("viridis","viridis","RdBu_r","RdBu_r")
    limits = ((.02,.11),(.02,.11),(-.01,.01),(-.03,.03))
    fig, axes = plt.subplots(1,4,figsize=(11.7,3.2),layout="constrained")
    for ax, value,title,cmap, (lower,upper) in zip(axes,vals,groups,colors,limits,strict=True):
        image = ax.imshow(value,origin="upper",cmap=cmap,vmin=lower,vmax=upper,interpolation="nearest")
        ax.tick_params(left=False,bottom=False,labelbottom=False,labelleft=False)
        ax.set_title(title,fontsize=9.5)
        fig.colorbar(image,ax=ax,orientation="horizontal",shrink=.77,pad=.08,label="Reflectance")
    fig.suptitle(f"Barataria wetland, 4 April 2024  •  19 minute separation  •  {len(d):,} common native EMIT footprints",fontsize=12)
    fig.savefig(FIGURES/"emit_landsat_measured_footprints.png",dpi=170)
    plt.close(fig)


def atmosphere_comparison():
    d = pd.read_csv(RESULTS/"shape_guided_real_product_dates.csv").sort_values(["region","date"])
    methods = ("official","ordinary_equal_blend","published_red","shape_guided_alt","reference_informed_available_bracket")
    names = ("Published S30","Ordinary equal blend","Published model (refit)","Vegetation-shape blend","Reference-assisted bound")
    colors = ("#3f4d62","#5B85A4","#8E6F83","#2B7D73","#AE6B4B")
    labels = [f"{a}  {t}" for a,t in zip(d.region,d.date,strict=True)]
    fig,ax = plt.subplots(figsize=(8.3,5.0),layout="constrained")
    positions = np.arange(len(d))
    for method,label,color,offset in zip(methods,names,colors,np.linspace(-.28,.28,len(methods)),strict=True):
        ax.scatter(d[method],positions+offset,s=21,marker="D" if method.startswith("reference_") else "o",label=label,color=color,zorder=3)
    ax.set_yticks(positions,labels,fontsize=8)
    ax.set_xlabel("NDVI mean absolute error relative to same-day L30")
    ax.set_xlim(left=0)
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(ncol=2, loc="upper center",bbox_to_anchor=(.54,-.14),fontsize=8,frameon=False)
    ax.set_title("Two atmospheric treatments on the same real Sentinel observations",loc="left",fontsize=11)
    fig.savefig(FIGURES/"real_paired_atmospheric_processing.png",dpi=170)
    plt.close(fig)


def overlap_vegetation():
    labels = ("Observed L30","Official S30","S30 with ordinary local calibration","Change in absolute error")
    fig,axes = plt.subplots(2,4,figsize=(10.6,5.6),layout="constrained")
    for row,day in enumerate(("2024-06-25","2024-10-23")):
        with rasterio.open(FIGURES/f"overlap_julich_{day}_ordinary_ridge.tif") as image:
            data = image.read(masked=True)
        for c,ax in enumerate(axes[row]):
            vmin,vmax = (.45,.90) if c<3 else (-.035,.035)
            plotted = ax.imshow(data[c],vmin=vmin,vmax=vmax,cmap="viridis" if c<3 else "RdBu_r",interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row==0:
                ax.set_title(labels[c],fontsize=9)
            if c==0:
                ax.set_ylabel(day,fontsize=9)
            if row==1 and c in (1,3):
                bar=fig.colorbar(plotted,ax=ax,orientation="horizontal",shrink=.9,pad=.07)
                bar.ax.set_xlabel("NDVI" if c<3 else "Positive values indicate larger error",fontsize=8)
    fig.suptitle("Jülich HLS overpasses with withheld evaluation quadrants",fontsize=12)
    fig.savefig(FIGURES/"julich_overlap_ndvi_before_after.png",dpi=145)
    plt.close(fig)


def real_aod_comparison():
    d=json.loads((RESULTS/"aeronet_6sv_real_toa_development.json").read_bytes())["dates"]
    names=("hls_official","fixed_aod_same_measured_toa_red_nir","aeronet_measured_toa_red_nir",
           "sen2cor_aod_same_measured_toa_red_nir","published_refitted_red")
    labels=("Official S30","Fixed AOD","AERONET point AOD","Sen2Cor spatial AOD","Published conversion refit")
    cols=("#334d65","#8095a6","#d59b67","#28827c","#726388")
    fig,axes=plt.subplots(1,2,figsize=(10.1,3.6),layout="constrained")
    for ax,metric,label in zip(axes,("red_mae","ndvi_mae"),("Red reflectance MAE","NDVI MAE"),strict=True):
        for i,(m,label_m,colour) in enumerate(zip(names,labels,cols,strict=True)):
            values=[r["strata"]["within_1km"]["scores"][m][metric] for r in d]
            ax.scatter(values,np.full(len(values),i),s=13,color=colour,alpha=.48)
            ax.scatter(np.mean(values),i,s=49,marker="D",color=colour)
        ax.set_yticks(np.arange(len(names)),labels if ax==axes[0] else [])
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.grid(axis="x",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Six measured MSI Level‑1C dates within 1 km of AERONET",fontsize=12)
    fig.savefig(FIGURES/"six_exact_msi_aod_perturbation_results.png",dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    colocated_emit()
    atmosphere_comparison()
    overlap_vegetation()
    real_aod_comparison()
