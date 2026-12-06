"""Render the seven HLS figures from source-backed tables and original vector schematics."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import rasterio

from replay import METHODS
from hls_schematics import fig1, fig2

INK, SUB, EDGE = "#233541", "#4a5f6c", "#aabdc7"
BLUE, TEAL, GOLD, PURPLE = "#537fa9", "#438579", "#a66d32", "#776797"
PALE = ("#eaf2f8", "#fbf1e7", "#e8f3ec", "#efedf6")
STYLE = {"HLS":("#78858e","o"),"A":(TEAL,"s"),"B":(BLUE,"D"),"R":(GOLD,"^"),
         "G1":(PURPLE,"x"),"G2":("#9b5875","+")}
DISPLAY = {"central_uruguay":"Central Uruguay","middle_ebro":"Middle Ebro"}
CMAP = plt.get_cmap("viridis").with_extremes(bad="#edf0f1")
DIV = LinearSegmentedColormap.from_list("div",["#b46549","#fcf9f1","#366e9c"]).with_extremes(bad="#e7ecee")
CHANGE = plt.get_cmap("BrBG").with_extremes(bad="#e8edef")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"text.color":INK,"axes.labelcolor":INK,
                     "axes.edgecolor":EDGE,"xtick.color":SUB,"ytick.color":SUB,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.titleweight":"semibold","pdf.fonttype":42,
                     "svg.fonttype":"none","figure.facecolor":"white","savefig.facecolor":"white"})


def t(ax,x,y,txt,fs=9,weight="normal",ha="left",color=INK,**kw):
    return ax.text(x,y,txt,fontsize=fs,fontweight=weight,ha=ha,va="center",color=color,**kw)


def rect(ax,x,y,w,h,fill,stroke=EDGE,r=.018,lw=.8):
    p=FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",
                     facecolor=fill,edgecolor=stroke,linewidth=lw)
    ax.add_patch(p)


def draw_north(ax,x=.94,y=.86):
    ax.annotate("",(x,y+.095),(x,y),xycoords="axes fraction",
                arrowprops={"arrowstyle":"-|>","lw":1.0,"color":INK})
    t(ax,x,y+.124,"N",7,"bold","center",transform=ax.transAxes)


def scale(ax,l,x=.05,y=.065,unit=None):
    lo,hi=ax.get_xlim()
    fraction=l/(hi-lo)
    ax.plot([x,x+fraction],[y,y],lw=1.6,color=INK,transform=ax.transAxes,clip_on=False,solid_capstyle="butt")
    for k in (x,x+fraction):
        ax.plot([k,k],[y-.015,y+.015],lw=.7,color=INK,transform=ax.transAxes,clip_on=False)
    t(ax,x+fraction/2,y+.042,unit or f"{l:g} m",6.6,color=INK,ha="center",transform=ax.transAxes,
      bbox={"facecolor":"white","alpha":.85,"pad":.8,"edgecolor":"none"})


def fig3(data):
    f=plt.figure(figsize=(7.28,4.36))
    ax=f.add_axes([.081,.35,.862,.59])
    world=json.loads((data/"geography/ne_110m_land.geojson").read_bytes())
    for item in world["features"]:
        geo=item["geometry"]
        polys=[geo["coordinates"]] if geo["type"]=="Polygon" else geo["coordinates"]
        for poly in polys:
            ax.add_patch(Polygon(poly[0],facecolor="#e6edef",edgecolor="#a7b9c2",closed=True,lw=.43,zorder=1))
    ax.set(xlim=(-165,170),ylim=(-56,75),xticks=[-150,-100,-50,0,50,100,150],yticks=[-40,0,40,70])
    ax.set_xticklabels(["150°W","100°W","50°W","0°","50°E","100°E","150°E"])
    ax.set_yticklabels(["40°S","0°","40°N","70°N"])
    ax.set_axisbelow(True)
    ax.grid(color="#dbe5e9",lw=.55)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(.7)
    draw_north(ax,.968,.73)
    scale(ax,18,x=.045,y=.105,unit="2000 km at equator")
    site=pd.read_csv(data/"geography/sites.csv")
    kinds={"Registered Landsat 8":(BLUE,"D"),"Retrospective Landsat 9":(PURPLE,"^"),
           "Area component panel":(TEAL,"s"),"Airborne optical field":(GOLD,"o")}
    places={"Central Uruguay":(4,-13),"Middle Ebro":(-5,-23),"Eastern France":(-26,12),"European Russia":(6,5),
            "Hokkaido":(-20,7),"Sacramento":(-33,-16),"Po Valley":(5,-20),"Manitoba":(3,9),
            "Cape windows":(6,-4),"NEON SJER":(-33,-28)}
    for r in site.itertuples():
        color,marker=kinds[r.role]
        ax.scatter(r.lon,r.lat,marker=marker,color=color,s=26,edgecolors="white",lw=.6,zorder=4)
        if r.site in ("east","west"):
            continue
        ax.annotate(r.label,(r.lon,r.lat),xytext=places[r.label],textcoords="offset points",fontsize=7.4,
                    va="center",ha="left",color=INK,arrowprops={"arrowstyle":"-","color":SUB,"lw":.45},
                    bbox={"facecolor":"white","alpha":.70,"pad":.3,"edgecolor":"none"})
    handles=[Line2D([0],[0],marker=m,color=c,ms=6,ls="none",label=("Prespecified Landsat 8" if k.startswith("Registered") else k)) for k,(c,m) in kinds.items()]
    f.legend(handles=handles,ncol=2,frameon=False,loc="lower left",bbox_to_anchor=(.065,.036),fontsize=8.05,columnspacing=.92)
    plan=f.add_axes([.60,.018,.35,.23])
    plan.set(xlim=(0,1),ylim=(0,1))
    plan.axis("off")
    for x,y,txt,col in ((.02,.53,"Donors",PALE[2]),(.48,.53,"Held receivers",PALE[0]),
                        (.02,.10,"",PALE[2]),(.48,.10,"",PALE[2])):
        rect(plan,x,y,.42,.4,col,r=.012)
        t(plan,x+.044,y+.202,txt,7.2)
    plan.plot([.455,.455],[.10,.931],ls="--",color=SUB,lw=.75)
    t(plan,.681,.035,"4.8 km window",7.1,ha="center",color=SUB)
    t(ax,-156,69,"(a) Archive locations",8.6,"bold")
    t(plan,.026,1.07,"(b) Example quadrant holdout",8.3,"bold")
    return f


def mapped(ax,values,extent,vlim,cmap=CMAP,coords=False):
    im=ax.imshow(values,extent=extent,vmin=vlim[0],vmax=vlim[1],interpolation="nearest",cmap=cmap)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(.43)
    if coords:
        ax.tick_params(axis="both",length=2,pad=1.5,labelsize=6.3)
        xmin,xmax,ymin,ymax=extent
        xs=np.linspace(xmin,xmax,4)[1:-1]
        ys=np.linspace(ymin,ymax,4)[1:-1]
        ax.set_xticks(xs,labels=[f"{a/1000:.1f}" for a in xs])
        ax.set_yticks(ys,labels=[f"{a/1000:.1f}" for a in ys])
    return im


def raster(p):
    with rasterio.open(p) as ds:
        x0,y0,x1,y1=ds.bounds
        return ds.read(masked=True),(x0,x1,y0,y1)


def colorbar(fig,im,rect_,label,ticks):
    ax=fig.add_axes(rect_)
    bar=fig.colorbar(im,cax=ax,orientation="horizontal",ticks=ticks)
    bar.ax.tick_params(labelsize=7,length=2,pad=2)
    bar.set_label(label,fontsize=8,labelpad=2)
    bar.outline.set_linewidth(.5)


def fig4(data,summary):
    f=plt.figure(figsize=(7.28,5.23))
    grid=f.add_gridspec(2,4,left=.085,right=.974,bottom=.115,top=.896,hspace=.63,wspace=.15)
    img,extent=raster(data/"geography/NEON_SJER_fixed_phase.tif")
    names=("Direct 30 m reference","Coarse 20 m area","Mean-preserving B8A","Absolute error gain")
    for i,name in enumerate(names):
        ax=f.add_subplot(grid[0,i])
        ax.set_title(name,fontsize=8.0,pad=8)
        im=mapped(ax,img[i],extent,(-.06,.06) if i==3 else (.18,.52),DIV if i==3 else CMAP,coords=i==0)
        if i==0:
            ax.set_ylabel("Northing (km)",fontsize=7,labelpad=2)
            ax.set_xlabel("Easting (km)",fontsize=7,labelpad=1)
        if i==2:
            scale(ax,120,x=.09,y=.08,unit="120 m")
            draw_north(ax,.88,.70)
        if i==2:
            colorbar(f,im,[.275,.527,.35,.014],"Narrow NIR reflectance",[.2,.35,.5])
        if i==3:
            colorbar(f,im,[.765,.527,.198,.014],"Error gain",[-.06,0,.06])
    f.text(.072,.971,"(a) NEON measured optical field, one 30 m grid phase",fontsize=9.5,fontweight="bold",va="top")
    ax=f.add_subplot(grid[1,:])
    records=pd.read_csv(data/"airborne_phases.csv")
    lab={"bioscape_east_20231115":"Cape east","bioscape_west_20231115":"Cape west",
         "bioscape_vegetation_1_20231115":"Cape vegetation","sjer_2024":"NEON SJER"}
    for j,(key,values) in enumerate(summary["airborne"].items()):
        p=records.loc[records.field==key]
        for column,c,m,off in (("coarse",GOLD,"o",-.115),("conserved",TEAL,"D",.115)):
            ax.scatter(np.repeat(j+off,len(p)),p[column],s=12,color=c,alpha=.4,marker=m,linewidths=0)
            ax.scatter(j+off,values[column],s=31,color=c,marker=m,edgecolors="white",lw=.75,zorder=4)
        ax.text(j, max(p.coarse)*1.13,f"{values['relative_gain']:.1%}",ha="center",fontsize=8,fontweight="bold",color=SUB)
    ax.set(xticks=range(len(lab)),xticklabels=list(lab.values()),ylim=(0,.0152),ylabel="Spatial MAE")
    ax.grid(axis="y",color="#e0e9ed",lw=.55)
    ax.set_title("(b) Four optical fields across 16 grid phases each",fontsize=9.5,pad=6,loc="left")
    handles=[Line2D([0],[0],ls="none",marker="o",color=GOLD,label="Coarse area"),
             Line2D([0],[0],ls="none",marker="D",color=TEAL,label="Mean-preserving B8A")]
    ax.legend(handles=handles,loc="upper left",bbox_to_anchor=(.0,.98),ncol=2,frameon=False,fontsize=8.1)
    return f


def fig5(data,summary):
    fig,axes=plt.subplots(1,2,figsize=(7.28,3.43),gridspec_kw={"width_ratios":[1,.95]},layout=None)
    fig.subplots_adjust(left=.20,right=.979,top=.82,bottom=.24,wspace=.79)
    p=pd.read_csv(data/"geometry_dates.csv")
    q=p.pivot(index=["area","day","platform"],columns="method",values="mae").reset_index()
    q["gain"]=q["actual_15m_pan_geometry"]-q["same_pan_at_30m"]
    ax=axes[0]
    lab=[("central_uruguay","Uruguay, 7",BLUE,"D"),("middle_ebro","Ebro, 5",BLUE,"D"),
         ("31tfm_79","Eastern France, 5",PURPLE,"^"),("39uva_84","European Russia, 6",PURPLE,"^")]
    ax.axvline(0,color=EDGE,lw=.8)
    for j,(key,label,c,m) in enumerate(lab):
        values=q.loc[q.area==key,"gain"].to_numpy()
        offsets=np.linspace(-.17,.17,len(values))
        ax.scatter(values*1e3,j+offsets,s=28,color=c,marker=m,edgecolors="white",linewidths=.7,zorder=3)
        ax.scatter(np.mean(values)*1e3,j,marker="|",s=134,color=INK,lw=1.6,zorder=4)
    ax.set(yticks=range(4),yticklabels=[r[1] for r in lab],ylim=(3.55,-.53),xlabel="15 m minus 30 m error (×10⁻³)")
    ax.grid(axis="y",color="#e4ebef",lw=.7)
    ax.set_title("(a) Matched scale ablation",loc="left",fontsize=9.7,pad=15)
    names=[("v8_kernel_only","30 m cubic\nvs area"),
           ("v8_native_30m_visible","30 m visible"),
           ("v8_same_day_swir1","SWIR1"),
           ("v8_mean_swir1_visible","SWIR1–visible")]
    ax=axes[1]
    ax.axvline(0,color=EDGE,lw=.9)
    for j,(name,label) in enumerate(names):
        c=summary["ablations"][name]
        ax.plot([c["region_low"]*1e3,c["region_high"]*1e3],[j,j],color=PURPLE,lw=1.6)
        point = np.mean([r["comparator_mean"]-r["method_mean"] for r in c["by_region"].values()])
        ax.scatter(point*1e3,j,color=PURPLE,s=27,zorder=3)
    ax.set(yticks=range(4),yticklabels=[r[1] for r in names],ylim=(3.55,-.53),xlabel="Comparator minus area error (×10⁻³)")
    ax.grid(axis="y",color="#e4ebef",lw=.7)
    ax.set_title("(b) Retrospective controls",loc="left",fontsize=9.7,pad=15)
    fig.text(.115,.065,"Landsat 8, prespecified",fontsize=7.6,color=BLUE)
    fig.text(.398,.065,"Landsat 9, retrospective",fontsize=7.6,color=PURPLE)
    fig.text(.70,.065,"Equal-region weights",fontsize=7.4,color=SUB)
    return fig


def fig6(data):
    source = pd.read_csv(data/"same_day_all_scores.csv")
    members = source[source.method.isin([METHODS["A"], METHODS["B"]])]
    table = members.pivot(index=["area", "day"], columns="method", values=["nir_mae", "nirv_mae"]).sort_index()
    assert len(table) == 12
    fig, axes = plt.subplots(2, 1, figsize=(7.28, 4.16), sharex=True, sharey=True)
    fig.subplots_adjust(left=.142, right=.978, bottom=.23, top=.928, hspace=.39)
    x = np.r_[np.arange(7), np.arange(7, 12) + .55]
    labels = [stamp[2:] for _, stamp in table.index]
    cols = [BLUE]*7+[TEAL]*5
    # One shared limit from both panels, including the largest dated gain.
    first = table.xs(METHODS["A"], axis=1, level=1).to_numpy()
    second = table.xs(METHODS["B"], axis=1, level=1).to_numpy()
    full_gain = (first-second)*1000.
    ceiling = max(1.55, 1.10*float(full_gain.max()))
    floor = min(-.12, 1.10*float(full_gain.min()))
    for ax, (metric, name, panel) in zip(axes,
        (("nir_mae", "Narrow NIR", "a"), ("nirv_mae", "NIRv", "b")), strict=True):
        base, enhanced = (table[(metric, METHODS[m])].to_numpy() for m in ("A", "B"))
        contrast = (base-enhanced)*1000
        wins = int(np.count_nonzero(contrast > 0))
        ax.axhline(0, color=SUB, lw=.78)
        ax.axvline(6.78, color=EDGE, lw=.65, ls="--")
        ax.vlines(x, 0, contrast, color=cols, lw=.95, alpha=.55)
        ax.scatter(x, contrast, color=cols, marker="o", s=31, lw=.75, edgecolors="white", zorder=4)
        ax.set_xlim(-.5, 12.05)
        ax.set_ylim(floor, ceiling)
        assert np.all((contrast > floor) & (contrast < ceiling))
        ax.grid(axis="y", color="#e0e9ed", lw=.55)
        ax.set_axisbelow(True)
        ax.set_title(f"({panel}) {name}", loc="left", fontsize=9.6, pad=6)
        ax.set_title(f"{wins}/12 dates", loc="right", fontsize=8.2, color=SUB, pad=6)
    axes[-1].set_xticks(x,labels=labels,rotation=32,ha="right",rotation_mode="anchor")
    axes[-1].tick_params(axis="x",labelsize=7.4)
    fig.text(.045,.58,"MAE reduction, A minus B (×10⁻³)",rotation=90,va="center",ha="center",fontsize=8.6)
    fig.text(.365,.062,"Central Uruguay",ha="center",fontsize=8.4,color=BLUE)
    fig.text(.803,.062,"Middle Ebro",ha="center",fontsize=8.4,color=TEAL)
    return fig


def fig7(data):
    f=plt.figure(figsize=(7.28,6.75))
    all_info=json.loads((data/"maps/raw_maps_receipt.json").read_bytes())
    for row,r in enumerate(all_info):
        img,extent=raster(data/"maps"/r["switch"])
        for j,(name,idx) in enumerate((("Two L30 dates",0),("Official HLS",1),("B",3),("G2",6))):
            ax=f.add_axes([.129+.216*j,.712-.179*row,.202,.156])
            if row==0:
                ax.set_title(name,fontsize=8.5,pad=7)
            im=mapped(ax,img[idx],extent,(-.13,.13),CHANGE,coords=j==0)
            if j==0:
                start,end=r["dates"]
                ax.set_ylabel(f"{DISPLAY[r['region']]}\n{start[5:]} to {end[5:]} {end[:4]}",fontsize=7.7,labelpad=4)
            if j==2:
                scale(ax,1500,unit="1.5 km")
                draw_north(ax,.86,.66)
    f.text(.128,.975,"(a) NIRv change on common 90 m cells",fontsize=10,fontweight="bold",va="top")
    colorbar(f,im,[.644,.495,.288,.015],"Signed NIRv change",[-.13,0,.13])
    ax=f.add_axes([.136,.177,.826,.258])
    raw=pd.read_csv(data/"switch_all_scores.csv")
    selections=raw[raw.method==METHODS["B"]].sort_values(["area","start"])
    xt=[]
    for j,r in enumerate(selections.itertuples()):
        xx=j + (.55 if j>=6 else 0)
        xt.append((xx,f"{r.start[2:]}\n{r.end[2:]}"))
        panel=raw[(raw.area==r.area)&(raw.start==r.start)&(raw.end==r.end)].set_index("method")
        vals=[float(panel.loc[METHODS[k],"mae"]) for k in STYLE]
        ax.plot([xx,xx],[min(vals)*1e3,max(vals)*1e3],lw=.75,color="#c5d0d6",zorder=1)
        for (label,(c,m)),v,d in zip(STYLE.items(),vals,[-.18,-.11,-.04,.04,.11,.18],strict=True):
            ax.scatter(xx+d,v*1e3,color=c,marker=m,s=20 if m in ("x","+") else 25,
                       linewidth=.95 if m in ("x","+") else .45,zorder=5 if label=="B" else 3)
    ax.axvline(5.78,color=EDGE,lw=.65,ls="--")
    ax.set(xticks=[x for x,_ in xt],xticklabels=[t for _,t in xt],xlim=(-.5,11.0),ylabel="Substitution MAE (×10⁻³)")
    ax.tick_params(axis="x",labelsize=6.8)
    ax.grid(axis="y",color="#e0e9ed",lw=.55)
    ax.set_title("(b) Single-endpoint substitution, all 11 intervals",fontsize=9.6,loc="left",pad=13)
    f.text(.299,.086,"Central Uruguay, 6 intervals",ha="center",fontsize=8.2,color=SUB)
    f.text(.787,.086,"Middle Ebro, 5 intervals",ha="center",fontsize=8.2,color=SUB)
    handles=[Line2D([0],[0],marker=m,color=c,ms=5.6,ls="none",label={"HLS":"Official HLS","R":"R (B + ridge)"}.get(k,k)) for k,(c,m) in STYLE.items()]
    f.legend(handles=handles,ncol=6,frameon=False,loc="lower center",bbox_to_anchor=(.57,.009),fontsize=8.3)
    return f


def export(fig,name,out):
    for directory in ("svg","pdf","png","preview"):
        (out/directory).mkdir(parents=True,exist_ok=True)
    fig.savefig(out/"svg"/f"{name}.svg",metadata={"Date":None})
    fig.savefig(out/"pdf"/f"{name}.pdf",metadata={"CreationDate":None})
    fig.savefig(out/"png"/f"{name}.png",dpi=600)
    fig.savefig(out/"preview"/f"{name}.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--only",choices=[str(x) for x in range(1,8)],nargs="+")
    args=cli.parse_args()
    stats=json.loads((args.data/"REPLAY.json").read_bytes())
    plots=(lambda:fig1(stats),fig2,lambda:fig3(args.data),lambda:fig4(args.data,stats),
           lambda:fig5(args.data,stats),lambda:fig6(args.data),lambda:fig7(args.data))
    for idx,factory in enumerate(plots,1):
        if args.only is None or str(idx) in args.only:
            name=f"Figure_{idx}"
            export(factory(),name,args.out)
            print(name,flush=True)
