"""Plot actual HLS products and paired NIR differences against held-out L30."""

from collections import defaultdict
from pathlib import Path

from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from hls_v6_bioscape_hls_witness import read
from hls_v6_inputs import ROOT
import hls_v6_relief_geometry_fallback_trial as fallback
import hls_v6_relief_product_model as model
import hls_v6_relief_prospective_trial as trial
from scientific_replay import verify_source


def plot(cases, candidate, control, reference, filename):
    columns = defaultdict(list)
    for record in cases:
        item = record["raster"]
        path = ROOT / item["path"]
        verify_source(path,item["sha256"])
        with rasterio.open(path) as data:
            bands = dict(zip(data.descriptions,data.read(masked=True).astype(float).filled(np.nan),strict=True))
        raw,new,comparison,actual = (bands[name] for name in ("official narrow NIR",candidate+" narrow NIR",control+" narrow NIR",reference))
        for i,a in enumerate((raw,new,actual,abs(raw-actual)-abs(new-actual),abs(comparison-actual)-abs(new-actual))):
            columns[i].append(a)
    values = np.concatenate([a[np.isfinite(a)] for i in (0,1,2) for a in columns[i]])
    low, high = np.quantile(values,[.025,.975])
    caps = [float(np.quantile(np.concatenate([abs(a[np.isfinite(a)]) for a in columns[i]]),.96)) for i in (3,4)]
    fig,axes = plt.subplots(len(cases),5,figsize=(15,3.45*len(cases)),layout="constrained",squeeze=False)
    headings = ("Official S30", "Terrain-transport product", "Held-out L30", "MAE gain over official\n(pixel absolute error)",
                "Gain over the indicated control\n(pixel absolute error)")
    last = {}
    for row,case in enumerate(cases):
        for col in range(5):
            axis = axes[row,col]
            if col<3:
                last[0] = axis.imshow(columns[col][row],cmap="viridis",vmin=low,vmax=high,interpolation="nearest")
            else:
                scale = max(1e-6,caps[col-3]); norm = TwoSlopeNorm(vmin=-scale,vcenter=0.,vmax=scale)
                last[col] = axis.imshow(columns[col][row],cmap="RdBu",norm=norm,interpolation="nearest")
            axis.set_xticks([]); axis.set_yticks([])
            if row==0:
                axis.set_title(headings[col],fontsize=10)
            if col==0:
                region = case["area"].replace("southern_","").replace("_forest","").title()
                axis.set_ylabel(f"Southern {region}\n{case['day']}",fontsize=10)
    for key,col,label in ((0,axes[:,:3],"Narrow near-infrared reflectance"),
                          (3,axes[:,3],"Reflectance error difference"),(4,axes[:,4],"Reflectance error difference")):
        fig.colorbar(last[key],ax=col,fraction=.055,pad=.015,label=label)
    fig.savefig(filename,dpi=170,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def run():
    out = trial.ready.BASE
    plot(read(trial.RESULT)["actual_product_examples"],model.PRIMARY,model.RIDGE,"L30 reference narrow NIR",out/"FROZEN_RELIEF_PRODUCT_NIR.png")
    if fallback.OUT.exists():
        result = read(fallback.OUT)
        rows = [dict(area=r["area"],day=r["day"],raster=r["product"]) for r in result["dates"] if r["product"]]
        plot(rows,fallback.PRIMARY,fallback.AUTO,"L30 narrow NIR",out/"RECOVERED_RELIEF_PRODUCT_NIR.png")


if __name__ == "__main__":
    run()
