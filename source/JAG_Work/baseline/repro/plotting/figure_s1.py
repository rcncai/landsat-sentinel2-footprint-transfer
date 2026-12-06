"""Draw the single exploratory input diagnostic from the complete switch panel."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
from figures import BLUE,PURPLE,EDGE,export

cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument("data",type=Path)
cli.add_argument("out",type=Path)
args=cli.parse_args()
data=args.data
raw=pd.read_csv(data/"switch_input_only_diagnostic.csv")
metrics=json.loads((data/"REPLAY.json").read_bytes())["diagnostic_rank_correlations"]
fig,ax=plt.subplots(2,2,figsize=(7.28,4.95),sharex=True)
fig.subplots_adjust(left=.12,bottom=.19,right=.972,top=.90,wspace=.31,hspace=.40)
for i,(p,k) in enumerate(zip(ax.flat,("A","R","G1","G2"),strict=True)):
    for area,color,marker in (("central_uruguay",BLUE,"D"),("middle_ebro",PURPLE,"^")):
        subset=raw[raw.area==area]
        p.scatter(subset.disagreement_m,subset[k+"_minus_B"]*1000,s=34,c=color,marker=marker,
                  edgecolors="white",linewidths=.5,zorder=3)
    p.axhline(0,color=EDGE,lw=.8)
    p.set_title(f"({chr(i+97)}) {k} minus B   |   ρ = {metrics[k]:.3f}",loc="left",fontsize=9.2)
    p.tick_params(labelsize=8)
    if not i%2:p.set_ylabel("Substitution MAE gain (×10⁻³)",fontsize=8)
    if i>=2:p.set_xlabel("Offset disagreement (m)",fontsize=8.5)
fig.legend(handles=[Line2D([0],[0],marker=m,color=c,ls="none",label=t) for m,c,t in
                   (("D",BLUE,"Central Uruguay"),("^",PURPLE,"Middle Ebro"))],
           ncol=2,loc="lower center",bbox_to_anchor=(.54,.015),frameon=False)
export(fig,"Figure_S1",args.out)