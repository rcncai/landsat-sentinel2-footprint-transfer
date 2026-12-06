"""Plot the frozen physical-support method on actual matched external products."""

import json

import matplotlib.pyplot as plt
import numpy as np
import rasterio

from build_hls_v7_review import representative_scenes
from hls_v6_inputs import RESULTS, ROOT
from hls_v6_pareto_validation import OUT
from hls_v6_pareto_statistics import NIR, NDVI
from hls_v6_pareto_case import NIRV_STATISTIC


FIGURES = RESULTS/"figures"
LABELS = {"danube_alpine_foreland": "Central European foreland", "western_iberia": "Western Iberia"}


def actual_maps(report):
    selected = representative_scenes(report)
    if not selected:
        return
    fig, grids = plt.subplots(len(selected), 4, figsize=(12, 3.5*len(selected)), squeeze=False, layout="constrained")
    titles = ("Official S30", "Corrected S30", "Held-out L30", "Change in absolute error")
    shared = [None, None]
    for row, (area, source) in enumerate(selected.items()):
        with rasterio.open(ROOT/source["nirv_product"]["path"]) as image:
            before, after, reference = image.read(masked=True)
            metres = image.res[0]
        improvement = abs(after-reference)-abs(before-reference)
        for j, (axis, image) in enumerate(zip(grids[row], (before, after, reference, improvement), strict=True)):
            scale = (0.07, .5) if j<3 else (-.034, .034)
            drawn = axis.imshow(image, interpolation="nearest", cmap="viridis" if j<3 else "RdBu_r", vmin=scale[0], vmax=scale[1])
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(titles[j], fontsize=10)
            if j == 0:
                axis.set_ylabel(f"{LABELS.get(area, area)}\n{source['day']}", fontsize=9)
                x, y = image.shape[1]*.06, image.shape[0]*.93
                axis.plot((x, x+1000/metres), (y,y), color="white", lw=4)
                axis.plot((x, x+1000/metres), (y,y), color="#1c2630", lw=2)
                axis.text(x+500/metres, y-3, "1 km", ha="center", va="bottom", fontsize=7,
                          bbox={"facecolor":"white", "edgecolor":"none", "alpha":.8, "pad":1})
            shared[j==3] = drawn
    fig.colorbar(shared[0], ax=grids[:, :3], orientation="horizontal", shrink=.7, pad=.03, label="NIRv")
    fig.colorbar(shared[1], ax=grids[:, 3], orientation="horizontal", shrink=.9, pad=.03, label="After − before")
    fig.suptitle("NIRv response to the same-day sensor switch", fontsize=13)
    fig.savefig(FIGURES/"pareto_actual_nirv_products.png", dpi=170)
    plt.close(fig)


def paired_effects(report):
    if not report.get("strongest_same_information_by_metric"):
        return
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), layout="constrained")
    order = (NDVI, NIR, NIRV_STATISTIC)
    names = ("NDVI", "Narrow NIR", "NIRv")
    for ax, outcome, title in zip(axes, order, names, strict=True):
        control = report["strongest_same_information_by_metric"][outcome]
        views = [("All dates", report["summary"]), *[(LABELS.get(k,k),v) for k,v in report["regions"].items()]]
        for idx, (_, subset) in enumerate(views):
            if not subset["n_dates"]:
                continue
            number = subset["contrasts_to_primary_method"][control][outcome]
            x = number["gain_over_control"]
            interval = number["paired_dates_preserving_areas_95pct"]
            ax.plot(interval, [idx, idx], lw=2, color="#3d7370")
            ax.scatter(x, idx, s=33, color="#163d4a", zorder=4)
        ax.axvline(0., lw=1, ls=":", color="#687784")
        if outcome == NDVI:
            ax.axvline(-.002, lw=1, ls="--", color="#a44f32")
        ax.set_title(title)
        ax.set_xlabel("MAE gain vs strongest same-input control", fontsize=8)
        ax.set_yticks(range(len(views)), [f"{label} ({r['n_dates']})" for label,r in views] if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(FIGURES/"pareto_independent_paired_effects.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    payload = json.loads(OUT.read_bytes())
    actual_maps(payload)
    paired_effects(payload)
