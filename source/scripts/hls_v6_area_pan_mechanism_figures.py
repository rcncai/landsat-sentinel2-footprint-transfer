"""Render observed radiometric scope and two disclosed severe-error examples."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

import hls_v6_blend_area_footprint as area
import hls_v6_area_pan_common_gain as common
from hls_v6_area_pan_scope import OUT
from hls_v6_inputs import RESULTS,ROOT


FIG=RESULTS/"figures"
NAMES={"hokkaido_tokachi":"Tokachi","iowa_corn_belt":"Iowa",
       "lublin_upland":"Lublin","sacramento_valley":"Sacramento"}
COLOURS={"hokkaido_tokachi":"#285c8b","iowa_corn_belt":"#c04d36",
         "lublin_upland":"#347558","sacramento_valley":"#7e649c"}


def rates(report):
    groups={key:[] for key in NAMES}
    for r in report["rows"]:
        gain=np.mean([x["scores"][area.AREA_NO_WARP]["nir_mae"]-x["scores"][common.RAW]["nir_mae"] for x in r["folds"]])
        groups[r["area"]].append((100*r["relative_discrepancy_scope_indicator"],float(gain),r["day"]))
    fig,ax=plt.subplots(figsize=(8.6,4.8),layout="constrained")
    for region,rows in groups.items():
        ax.scatter([r[0] for r in rows],[r[1] for r in rows],s=38,color=COLOURS[region],label=NAMES[region],alpha=.87)
        for x,y,date in rows:
            if y>=.01:
                label_left=region=="lublin_upland"
                ax.annotate(f"{NAMES[region]} {date}",(x,y),textcoords="offset points",
                            xytext=(-7,-16) if label_left else (7,7),
                            ha="right" if label_left else "left",fontsize=8)
    ax.axhline(0,color="#596978",ls=":",lw=1)
    ax.axvline(100*report["prior_hls_nominal_relative_difference"],color="#596978",ls="--",lw=1)
    ax.set_yscale("symlog",linthresh=.0004)
    ax.set_xlim(-.18,max(x for rows in groups.values() for x,_,_ in rows)*1.29)
    ax.set_ylim(-.002,.08)
    ax.set_xlabel("Estimated mean relative change in narrow NIR, using 32 calibration ties (%)")
    ax.set_ylabel("Narrow NIR MAE reduction against held-out L30")
    ax.set_title("PAN brightness is most informative in a few high-discrepancy scenes",fontsize=12)
    ax.legend(loc="upper left",ncols=2,frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(FIG/"area_pan_mechanism_scope.png",dpi=185)
    plt.close(fig)


def maps(report, out=FIG/"area_pan_mechanism_examples.png",
         title="Selected large residuals in the disclosed development scenes"):
    scenes=[r for r in report["rows"] if "actual_30m_geotiff" in r]
    fig,axes=plt.subplots(len(scenes),4,figsize=(11.7,6.4),squeeze=False,layout="constrained")
    headers=("Frozen area product","PAN brightness correction","Held-out Landsat L30",
             "Reduction in absolute error")
    for i,r in enumerate(scenes):
        with rasterio.open(ROOT/r["actual_30m_geotiff"]["path"]) as source:
            values=source.read([2,3,4,5],masked=True)
        for j,v in enumerate(values):
            stage=axes[i,j]
            colour=plt.get_cmap("RdBu" if j==3 else "viridis").with_extremes(bad="#e8edf1")
            rv=(-.09,.09) if j==3 else (.12,.60)
            layer=stage.imshow(v,cmap=colour,vmin=rv[0],vmax=rv[1],interpolation="nearest")
            stage.set_xticks([])
            stage.set_yticks([])
            if i==0:
                stage.set_title(headers[j],fontsize=9)
            if j==0:
                stage.set_ylabel(NAMES[r["area"]]+"\n"+r["day"],fontsize=9)
                x,y=v.shape[1]*.07,v.shape[0]*.92
                stage.plot([x,x+100/3],[y,y],color="white",lw=4)
                stage.plot([x,x+100/3],[y,y],color="#263949",lw=1.4)
                stage.text(x+50/3,y-3,"1 km",fontsize=7,ha="center",va="bottom",
                           bbox={"facecolor":"white","edgecolor":"none","alpha":.85,"pad":1})
                spectrum=layer
    fig.colorbar(spectrum,ax=axes[:,:3],orientation="horizontal",shrink=.63,pad=.03,label="Narrow NIR reflectance")
    fig.colorbar(layer,ax=axes[:,3],orientation="horizontal",shrink=.90,pad=.03,
                 label="|Frozen − L30| − |Corrected − L30|",extend="both")
    fig.suptitle(title,fontsize=13)
    fig.savefig(out,dpi=175)
    plt.close(fig)


if __name__=="__main__":
    FIG.mkdir(exist_ok=True)
    data=json.loads(OUT.read_bytes())
    rates(data)
    maps(data)
