"""Draw matched native-correction product maps and paired uncertainty."""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import rasterio

from hls_v6_inputs import ROOT,RESULTS
LABELS={"waikato":"Waikato","kiboko":"Kiboko","dookie":"Dookie","valladolid":"Valladolid",
        "southern_iberia":"Southern Iberia","southeastern_europe":"Southeastern Europe",
        "lower_rhone":"Lower Rhône","low_countries":"Low Countries"}
FIGURES=RESULTS/"figures"
EXTERNAL=RESULTS/"NATIVE_EXTERNAL_SCIENTIFIC_RESULTS.json"


def map_figure(source, prefix):
    cases={}
    for row in sorted(source["all_frozen_dates"],key=lambda r:(r["area"],r["day"])):
        if row.get("application_product"):
            cases.setdefault(row["area"],row)
    if not cases:
        return
    titles=("Official S30","Corrected S30","Held-out L30","Absolute error change")
    fig,panels=plt.subplots(len(cases),4,figsize=(10.5,2.8*len(cases)),squeeze=False,layout="constrained")
    for idx,(region,record) in enumerate(cases.items()):
        obj=ROOT/record["application_product"]["path"]
        with rasterio.open(obj) as image:
            before,after,ref=image.read([1,2,3],masked=True)
            pixel_metres=image.res[0]
        error=abs(after-ref)-abs(before-ref)
        for col,(panel,values) in enumerate(zip(panels[idx],(before,after,ref,error),strict=True)):
            limits=(.45,.90) if col<3 else (-.035,.035)
            ink=panel.imshow(values,cmap="viridis" if col<3 else "RdBu_r",
                             vmin=limits[0],vmax=limits[1],interpolation="nearest")
            panel.set_xticks([])
            panel.set_yticks([])
            if idx==0:
                panel.set_title(titles[col],fontsize=9)
            if col==0:
                panel.set_ylabel(f"{LABELS.get(region, region)}  •  {record['day']}",fontsize=8)
                start=values.shape[1]*.05
                y_bar=values.shape[0]*.94
                end=start+1000/pixel_metres
                panel.plot([start,end],[y_bar,y_bar],lw=3.7,color="white",solid_capstyle="butt")
                panel.plot([start,end],[y_bar,y_bar],lw=1.7,color="#121a27",solid_capstyle="butt")
                panel.text((start+end)*.5,y_bar-3,"1 km",ha="center",va="bottom",fontsize=6.4,
                           bbox={"facecolor":"white","edgecolor":"none","alpha":.82,"pad":.9})
            if idx==len(cases)-1 and col in (1,3):
                mark=fig.colorbar(ink,ax=panel,orientation="horizontal",shrink=.84,pad=.06)
                mark.ax.set_xlabel("NDVI" if col<3 else "After minus before",fontsize=8)
    fig.suptitle("Frozen HLS correction on actual external observations",fontsize=12)
    fig.savefig(FIGURES/f"{prefix}_product_maps.png",dpi=145)
    plt.close(fig)


def effects_figure(data, prefix):
    comparisons={"official":"Official HLS","published_red":"Published red refit",
                 "ordinary_learned_native_grid_scaling":"Learned grid scaling",
                 "support_prior_with_reliability_weighted_offsets":"Weighted local offset",
                 "ordinary_ridge_same_native_info":"Same-input ridge"}
    leading = data.get("strongest_same_input")
    if leading and leading not in comparisons:
        comparisons[leading] = "Strongest equal-input control"
    comparisons = {k:v for k,v in comparisons.items() if k in data["paired_summary"].get("contrasts_to_primary_method",{})}
    sites={LABELS.get(a,a):r for a,r in data["sites"].items() if r["n_dates"]}
    summaries=({"All matched dates":data["paired_summary"]} | sites) if len(sites)>1 else sites
    ok_groups={name:r for name,r in summaries.items() if r["n_dates"]}
    if not ok_groups:
        return
    fig,panels=plt.subplots(1,len(ok_groups),figsize=(4.*len(ok_groups),3.6),squeeze=False,layout="constrained")
    for col,(label,group) in enumerate(ok_groups.items()):
        ax=panels[0,col]
        for i,(method,desc) in enumerate(comparisons.items()):
            p=group["contrasts_to_primary_method"][method]["ndvi_mae"]
            x=p["gain_over_control"]
            l,r=p["paired_dates_preserving_areas_95pct"]
            ax.plot([l,r],[i,i],color="#8a96aa",lw=1.6,zorder=2)
            ax.scatter(x,i,color="#23786b" if x>0 else "#a75844",s=30,zorder=3)
        ax.axvline(0,color="#516073",linestyle=":",lw=1.05)
        ax.set_yticks(np.arange(len(comparisons)),list(comparisons.values()) if col==0 else [])
        ax.invert_yaxis()
        ax.set_title(f"{label}  •  {group['n_dates']} dates",fontsize=10)
        ax.set_xlabel("NDVI MAE improvement")
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(FIGURES/f"{prefix}_paired_effects.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stage = cli.add_mutually_exclusive_group()
    stage.add_argument("--transfer", action="store_true")
    stage.add_argument("--pan", action="store_true")
    stage.add_argument("--direct-pan", action="store_true")
    args=cli.parse_args()
    if args.direct_pan:
        source, prefix = RESULTS/"PAN_SIMPLE_GEOGRAPHIC_RESULTS.json", "frozen_direct_pan_hls"
    elif args.pan:
        source, prefix = RESULTS/"PAN_GEOGRAPHIC_RESULTS.json", "frozen_pan_hls"
    elif args.transfer:
        source, prefix = RESULTS/"NATIVE_EXTERNAL_TRANSFER2_RESULTS.json", "frozen_transfer2_hls"
    else:
        source, prefix = EXTERNAL, "frozen_external_hls"
    payload=json.loads(source.read_bytes())
    FIGURES.mkdir(exist_ok=True)
    map_figure(payload, prefix)
    effects_figure(payload, prefix)
