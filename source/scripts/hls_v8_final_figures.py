"""Draw the mechanism, independent geographies and observed switch comparisons."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
import numpy as np

from hls_v8_final_evidence import BASE, DATA, HLS, L8, MATCHED, MIXED, load


OUTPUT = BASE / "figures"
TEAL, NAVY, GREY, ORANGE = "#007c83", "#253952", "#8795a4", "#c96b38"
NAMES = {"central_uruguay":"Central Uruguay", "middle_ebro":"Middle Ebro", "31tfm_79":"Eastern France", "39uva_84":"European Russia"}


def save(fig, name):
    for axis in fig.axes:
        axis.spines[["top","right"]].set_visible(False)
    fig.savefig(OUTPUT/name,dpi=220,facecolor="white",bbox_inches="tight",pad_inches=.16)
    plt.close(fig)


def mechanism(evidence):
    fig, axes = plt.subplots(1,2,figsize=(11.3,4.7),layout="constrained",gridspec_kw={"width_ratios":[1.22,1.]})
    ax,bars = axes
    fine_colors = ("#ceeef0","#6cb8bc","#379da5","#9ed0d2")
    for dx,dy,col in ((0,0,0),(10,0,1),(0,10,2),(10,10,3),(20,0,2),(30,0,3),(20,10,1),(30,10,0),
                      (0,20,3),(10,20,2),(0,30,1),(10,30,0),(20,20,0),(30,20,1),(20,30,2),(30,30,3)):
        ax.add_patch(Rectangle((dx,dy),10,10,facecolor=fine_colors[col],edgecolor="white",lw=.9))
    for x in (0,20,40):
        ax.plot([x,x],[0,40],color=TEAL,lw=1.25)
        ax.plot([0,40],[x,x],color=TEAL,lw=1.25)
    ax.add_patch(Rectangle((6,5),30,30,fill=False,edgecolor=NAVY,lw=2.4))
    ax.annotate("Actual Landsat 30 m footprint",(36,34),(42,40),fontsize=9,color=NAVY,
                arrowprops={"arrowstyle":"-","color":NAVY})
    ax.annotate("One measured 20 m B8A mean\nretained over four 10 m cells",(12,27),(42,22),fontsize=9,color=TEAL,
                arrowprops={"arrowstyle":"-","color":TEAL})
    ax.text(42,5,"B08 supplies the\nwithin-footprint detail",fontsize=9,color=NAVY)
    ax.set(xlim=(-2,74),ylim=(-2,46),aspect="equal",title="Native support and true area transfer")
    ax.set_axis_off()

    sites=evidence["airborne_controlled_reconstruction"]
    names=("Cape east", "Cape west", "Cape vegetation", "NEON SJER")
    axis=np.arange(len(sites))
    raw=[s["mae_median"]["native20_area"] for s in sites]
    detail=[s["mae_median"]["conserved_b08_detail"] for s in sites]
    bars.barh(axis+.16,raw,.30,color=GREY,label="Coarse 20 m area")
    bars.barh(axis-.16,detail,.30,color=TEAL,label="B08-guided area")
    for i,row in enumerate(sites):
        bars.text(raw[i]+.00018,i+.16,f"−{100*row['relative_gain']:.1f}%",va="center",fontsize=9,color=NAVY)
    bars.set(yticks=axis,yticklabels=names,xlim=(0,.0116),xlabel="Spatial reconstruction MAE",title="Measured airborne reflectance fields")
    bars.invert_yaxis()
    bars.legend(loc="upper right",frameon=False,fontsize=8)
    fig.suptitle("Conserving Sentinel-2 B8A while matching the Landsat footprint",color=NAVY,fontsize=14,fontweight="bold")
    save(fig,"01_observation_support.png")


def geographies():
    p8=load(L8/"PROSPECTIVE_PRODUCT_FREEZE.json")["centers"]
    p9=load(HLS/"PAN_AREA_SEDOO_PRODUCT_PLAN.json")["centers"]
    data=load(L8/"TWO_LANDSAT_PLATFORMS_MATCHED_PAN_GEOMETRY.json")["dates"]
    fig, (coords,scores)=plt.subplots(1,2,figsize=(11.,4.25),layout="constrained",gridspec_kw={"width_ratios":[1.08,1.]})
    coords.set(xlim=(-76,72),ylim=(-50,68),xlabel="Longitude (°)",ylabel="Latitude (°)",title="Geographic test windows")
    coords.xaxis.set_major_locator(MultipleLocator(30)); coords.yaxis.set_major_locator(MultipleLocator(20))
    coords.grid(alpha=.2)
    insertion={"central_uruguay":(6,-6), "middle_ebro":(-14,-14), "31tfm_79":(-16,8), "39uva_84":(-12,11)}
    for i, (points,color,kind) in enumerate(((p8,TEAL,"Prospective Landsat 8"),(p9,ORANGE,"Retrospective Landsat 9"))):
        for j,(area,(lon,lat)) in enumerate(points.items()):
            coords.scatter(lon,lat,s=65,c=color,marker="o" if i==0 else "D",label=kind if j==0 else None,zorder=3)
            coords.annotate(NAMES[area],(lon,lat),xytext=insertion[area],textcoords="offset points",fontsize=9,color=color)
    coords.legend(frameon=False,loc="lower right",fontsize=8)
    values=[]
    for i,area in enumerate((*p8,*p9)):
        observations=[r["scores"]["actual_15m_pan_geometry"]["mae"]-r["scores"]["same_pan_at_30m"]["mae"] for r in data if r["area"]==area]
        values.append(f"{NAMES[area]}  (n={len(observations)})")
        color=TEAL if area in p8 else ORANGE
        scores.scatter(observations,i+np.linspace(-.13,.13,len(observations)),color=color,s=25,alpha=.75)
        scores.scatter(np.mean(observations),i,marker="|",s=420,color=NAVY,zorder=4)
    scores.axvline(0,color=GREY,lw=1.)
    scores.set(yticks=np.arange(len(values)),yticklabels=values,xlabel="SWIR2 MAE reduction against native 15 m",
               title="Held-out bands and opposite spatial halves")
    scores.invert_yaxis()
    fig.suptitle("Matched observation scale improves the same-PAN geometry contrast",color=NAVY,fontsize=14,fontweight="bold")
    save(fig,"02_geometry_geography.png")


def switch_intervals():
    rows=load(L8/"FIRST_INDEPENDENT_PRODUCT_SCORES.json")["intervals"]
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.0),sharex=True,layout="constrained")
    labels={"official":"Official HLS",MATCHED:"Matched-PAN area",MIXED:"SWIR1 + visible"}
    visual={"official":(GREY,"o"),MATCHED:(TEAL,"o"),MIXED:(ORANGE,"x")}
    for axis,area in zip(axes,("central_uruguay","middle_ebro"),strict=True):
        observations=sorted([r for r in rows if r["area"]==area],key=lambda r:r["dates"])
        axis.set_yticks(range(len(observations)),[" to ".join(r["dates"]) for r in observations],fontsize=8)
        for i,r in enumerate(observations):
            a,b=(r["scores"][k]["mae"] for k in ("official",MATCHED))
            axis.plot([a,b],[i,i],color="#bcc7ce",lw=1.4,zorder=1)
            for k,(color,mark) in visual.items():
                axis.scatter(r["scores"][k]["mae"],i,color=color,marker=mark,s=38,label=labels[k] if i==0 else None,zorder=3)
        axis.set(title=NAMES[area],xlabel="NIRv change MAE on common 90 m cells")
        axis.invert_yaxis()
        axis.grid(axis="x",alpha=.22)
    axes[-1].legend(loc="lower right",frameon=False,fontsize=8)
    fig.suptitle("Observed two-date sensor switches against the all-Landsat reference",color=NAVY,fontsize=14,fontweight="bold")
    save(fig,"05_actual_switch_intervals.png")


def run():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"axes.labelcolor":NAVY,"text.color":NAVY,"axes.titlecolor":NAVY,"font.family":"DejaVu Sans"})
    mechanism(load(DATA/"V8_INDEPENDENT_NUMERICAL_REPLAY.json"))
    geographies()
    switch_intervals()


if __name__=="__main__":
    run()
