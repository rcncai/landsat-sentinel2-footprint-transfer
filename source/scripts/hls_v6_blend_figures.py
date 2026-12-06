"""Draw independent-region NIRv products and the predeclared paired estimates."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

import hls_v6_blend_external as study
from hls_v6_inputs import RESULTS, ROOT


FIGURES = RESULTS / "figures"
MAP = FIGURES / "blend_external_nirv_products.png"
EFFECTS = FIGURES / "blend_external_paired_effects.png"
REGIONS = {"iowa_corn_belt": "Iowa Corn Belt", "lublin_upland": "Lublin Upland"}
POSITIVE = "#156893"
NEGATIVE = "#a04635"
MISSING = "#e8ecf0"


def write_maps(replay):
    examples = replay["sample_products"]
    fig, axes = plt.subplots(len(examples), 4, figsize=(12, 3.3*len(examples)),
                             squeeze=False, layout="constrained")
    titles = ("Official HLS S30", "Corrected HLS S30", "Held-out HLS L30",
              "Reduction in absolute error")
    maps = ("viridis", "RdBu")
    for i, (area, outputs) in enumerate(examples.items()):
        path = ROOT / outputs["geotiff"]["path"]
        with rasterio.open(path) as raster:
            baseline, candidate, reference = raster.read([10, 11, 12], masked=True)
            pixels_per_km = 1_000 / raster.res[0]
        delta = np.abs(baseline - reference) - np.abs(candidate - reference)
        for j, (ax, grid) in enumerate(zip(axes[i], (baseline, candidate, reference, delta), strict=True)):
            palette = plt.get_cmap(maps[j == 3]).with_extremes(bad=MISSING)
            limits = (-.04, .04) if j == 3 else (.07, .50)
            painted = ax.imshow(grid, cmap=palette, vmin=limits[0], vmax=limits[1],
                                interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#a1adb9")
            if i == 0:
                ax.set_title(titles[j], fontsize=10, pad=8)
            if j == 0:
                ax.set_ylabel(f"{REGIONS[area]}\n{path.name.split('_')[-3]}", fontsize=9)
                x, y = grid.shape[1]*.07, grid.shape[0]*.93
                ax.plot((x, x+pixels_per_km), (y, y), linewidth=3.8, color="white")
                ax.plot((x, x+pixels_per_km), (y, y), linewidth=1.6, color="#243644")
                ax.text(x+pixels_per_km/2, y-3, "1 km", va="bottom", ha="center", fontsize=7,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .87, "pad": 1})
                main = painted
    fig.colorbar(main, ax=axes[:, :3], orientation="horizontal", shrink=.63, pad=.035,
                 label="NIRv")
    fig.colorbar(painted, ax=axes[:, 3], orientation="horizontal", pad=.035,
                 label="|Official − L30| − |Corrected − L30|", extend="both")
    fig.suptitle("NIRv across a same-day Landsat and Sentinel-2 sensor switch", fontsize=14)
    fig.savefig(MAP, dpi=188, facecolor="white")
    plt.close(fig)


def write_effects(report):
    metrics = (
        ("ndvi_mae", "NDVI", "official"), ("nir_mae", "Narrow NIR", study.MATCHED),
        ("nir_mae", "Narrow NIR", report["strongest_same_information"]["nir_mae"]),
        ("ndvi_mae", "NDVI", report["strongest_same_information"]["ndvi_mae"]),
        ("nirv_mae", "NIRv", "official"),
        ("nirv_mae", "NIRv", report["strongest_same_information"]["nirv_mae"]),
    )
    labels = ("Official HLS", "B8A-detail ablation", "Strongest same input",
              "Strongest same input", "Official HLS", "Strongest same input")
    views = [("All scored dates", report["summary"])]
    views.extend((REGIONS[area], values) for area, values in report["regions"].items())
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 5.05), layout="constrained")
    for panel, (ax, (name, title, control), label) in enumerate(zip(axes.flat, metrics, labels, strict=True)):
        ax.axvline(0, color="#617182", linewidth=.9, linestyle=":")
        if panel == 3:
            ax.axvline(-2, color=NEGATIVE, linewidth=1.0, linestyle="--")
        for i, (_, data) in enumerate(views):
            if not data["n_dates"]:
                continue
            benefit = data["contrasts_to_primary_method"][control][name]
            effect = benefit["gain_over_control"]
            block = benefit["paired_dates_preserving_areas_95pct"]
            colour = POSITIVE if effect > 0 else NEGATIVE
            ax.plot(np.asarray(block)*1_000, (i, i), color=colour, linewidth=1.65)
            ax.scatter(effect*1_000, i, color=colour, s=37, zorder=3)
        tick = [f"{alias} ({group['n_dates']})" for alias, group in views] if panel % 3 == 0 else [""]*len(views)
        ax.set_yticks(range(len(views)), tick, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(f"{title} vs {label}", fontsize=10, pad=7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=9)
    fig.supxlabel("MAE reduction (×10⁻³), with 95% fixed-area date bootstrap intervals", fontsize=10)
    fig.savefig(EFFECTS, dpi=188, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    report = json.loads(study.OUT.read_bytes())
    write_effects(report)
    replay = json.loads(study.REPLAY.read_bytes())
    write_maps(replay)
