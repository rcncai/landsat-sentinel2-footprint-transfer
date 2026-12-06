"""Plot measured registration on two Landsat platforms and four held-out regions."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
import numpy as np

from hls_v5_products import checksum
from hls_v6_inputs import RESULTS, ROOT, write_json
from scientific_replay import verify_source


SOURCE = RESULTS / "landsat8_c1_external" / "TWO_LANDSAT_PLATFORMS_MATCHED_PAN_GEOMETRY.json"
OUTPUT = RESULTS / "figures" / "landsat_pan_resolution_independent_geometry.png"
PROOF = SOURCE.with_name("TWO_LANDSAT_PLATFORMS_GEOMETRY_FIGURE.json")
SITES = {"central_uruguay": "Central Uruguay", "middle_ebro": "Middle Ebro", "31tfm_79": "Eastern France", "39uva_84": "European Russia"}
COLORS = {"central_uruguay": "#16757b", "middle_ebro": "#9a461c", "31tfm_79": "#8a59a6", "39uva_84": "#3263a6"}
BASE = "original_15m_pan"
CANDIDATE = "same_pan_at_30m"


def run():
    study = json.loads(SOURCE.read_bytes())
    for name, digest in study["original_geometry_sha256"].items():
        verify_source(ROOT / name, digest)
    figure, (pair, compact) = plt.subplots(1, 2, figsize=(10.6, 4.5), gridspec_kw={"width_ratios": (1.17, 1.)}, layout="constrained")
    rng = np.random.default_rng(6413)
    distributions = []
    for site, label in SITES.items():
        selected = [r for r in study["dates"] if r["area"] == site]
        x, y = (np.array([v["scores"][method]["mae"] for v in selected]) for method in (BASE, CANDIDATE))
        mission = selected[0]["sensor"]
        pair.scatter(x, y, label=f"{label} ({mission})", marker="o" if mission.endswith("8") else "D",
                     s=44, color=COLORS[site], edgecolor="white", linewidth=.55, zorder=3)
        gain = x - y
        samples = rng.choice(gain, size=(20_000, len(gain)), replace=True).mean(axis=1)
        distributions.append((label, float(gain.mean()), np.quantile(samples, [.025, .975]), COLORS[site]))
    span = np.array([(r["scores"][BASE]["mae"], r["scores"][CANDIDATE]["mae"]) for r in study["dates"]])
    limits = span.min() - .025, span.max() + .025
    pair.plot(limits, limits, linestyle="--", color="#777777", linewidth=1, zorder=0)
    pair.set(xlim=limits, ylim=limits, xlabel="Direct 15 m PAN registration\nIndependent SWIR2 high-pass MAE",
             ylabel="Same PAN matched to 30 m\nIndependent SWIR2 high-pass MAE")
    pair.set_aspect("equal", adjustable="box")
    pair.legend(loc="lower right", fontsize=8, frameon=False, labelspacing=.55)
    result = study["summary"]["contrasts_to_primary_method"][BASE]["mae"]
    distributions.append(("Pooled", result["gain_over_control"], result["paired_equal_resampled_areas_and_dates_95pct"], "#1e292f"))
    labels = []
    compact.axvline(0., color="#777777", linewidth=1, linestyle="--")
    for row, (label, point, interval, color) in enumerate(distributions):
        compact.hlines(row, *interval, color=color, linewidth=2)
        compact.scatter(point, row, color=color, s=43, zorder=3)
        labels.append(label)
    compact.set_yticks(np.arange(len(labels)), labels)
    compact.invert_yaxis()
    compact.set_xlabel("Reduction in independent SWIR2 MAE")
    compact.xaxis.set_major_locator(MultipleLocator(.005))
    compact.xaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
    compact.grid(axis="x", alpha=.18)
    compact.set_title("Mean paired improvement in 23 dates", loc="left", fontsize=11, pad=10)
    for axis in (pair, compact):
        axis.spines[["top", "right"]].set_visible(False)
    OUTPUT.parent.mkdir(exist_ok=True)
    figure.savefig(OUTPUT, dpi=200, bbox_inches="tight", pad_inches=.12)
    plt.close(figure)
    write_json(PROOF, {"source_sha256": checksum(SOURCE), "script_sha256": checksum(Path(__file__)),
                       "figure_path": OUTPUT.relative_to(ROOT).as_posix(), "figure_sha256": checksum(OUTPUT),
                       "plotted_days": len(study["dates"]), "site_bootstrap_by_dates_pooled_by_regions": True})


if __name__ == "__main__":
    run()
