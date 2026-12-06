"""Compare the same HLS controls on both already opened independent panels."""

import json
from unittest.mock import patch

import hls_v6_area_external as first
import hls_v6_area_pan_registered as second
import hls_v6_area_residual_headroom as replay
import hls_v6_area_pan_sparse as brightness
import hls_v6_blend_area_footprint as area
import hls_v6_paired_native_statistics as paired
from hls_v5_products import checksum
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pareto_case import NIRV_STATISTIC
from hls_v6_pareto_statistics import NDVI_MARGIN, table


OUT = RESULTS / "PAN_AREA_COMMON_CONTROLS_REPLICATION.json"
PRIMARY = area.AREA_NO_WARP
NAMES = ("nir_mae", "ndvi_mae", NIRV_STATISTIC)


def key(row):
    return row["area"], row["day"]


def preserved_folds(row, reconstructed):
    sources = {r["quadrant"]: r for r in reconstructed["overlap_folds"]}
    folds = []
    for part in row["overlap_folds"]:
        stored = part["limited_donor_scores"]["32"]
        verified = sources[part["quadrant"]]
        if verified["n"] != part["n"]:
            raise ValueError("The equal average changed receiving support")
        means = verified["limited_donor_scores"]["32"]
        for variant in (area.AREA_MEASURED, PRIMARY):
            first.recompare(stored[variant], means[variant])
        folds.append({"quadrant": part["quadrant"], "n": part["n"], "limited_donor_scores": {
            "32": stored | {brightness.AVERAGE: means[replay.AVERAGE]}
        }})
    return row | {"overlap_folds": folds}


def run():
    old, new, rebuilt = (json.loads(path.read_bytes()) for path in (first.OUT, second.OUT, replay.OUT))
    if old["freeze_sha256"] != rebuilt["source_freeze"]:
        raise ValueError("The simple average must be recomputed on the same original registration")
    by_date = {key(r): r for r in rebuilt["rows"]}
    dates = [preserved_folds(r, by_date[key(r)]) for r in old["all_frozen_dates"] if r["overlap_folds"]]
    dates.extend(r for r in new["dates"] if r["overlap_folds"])
    sets = [set(f["limited_donor_scores"]["32"]) for r in dates for f in r["overlap_folds"]]
    common = sorted(set.intersection(*sets))
    controls = tuple(m for m in common if m not in (PRIMARY, "official"))
    if len(common) < 3 or brightness.AVERAGE not in common:
        raise ValueError("Missing paired controls on the two footprint panels")
    uniform = []
    for r in dates:
        folds = []
        for f in r["overlap_folds"]:
            values = f["limited_donor_scores"]["32"]
            folds.append(f | {"limited_donor_scores": {"32": {name: values[name] for name in common}}})
        uniform.append(r | {"overlap_folds": folds})
    rows = table(uniform)
    with patch.multiple(paired, CANDIDATE=PRIMARY, METRICS=paired.METRICS+(NIRV_STATISTIC,)):
        summary = paired.robust_summary(rows)
    means = summary["mean_date_scores"]
    strongest = {metric: min(controls, key=lambda route: means[route][metric]) for metric in NAMES}
    contrasts = {metric: summary["contrasts_to_primary_method"][strongest[metric]][metric]
                 for metric in NAMES}
    write_json(OUT, {"scope": "descriptive pooling of already opened footprint and brightness panels",
                     "does_not_replace_original_decisions": True,
                     "source_scores_sha256": {p.name: checksum(p) for p in (first.OUT, second.OUT, replay.OUT)},
                     "common_controls_and_methods": common,
                     "first_panel_methods_with_matched_receivers": sorted(set(sets[0])),
                     "second_panel_only_methods": sorted(set.union(*sets)-set(common)),
                     "already_registered_ndvi_noninferiority_margin": NDVI_MARGIN,
                     "summary": summary, "primary": PRIMARY,
                     "strongest_per_metric_common_control": strongest,
                     "contrasts_against_strongest": contrasts})
    print("Dates", summary["n_by_area"], "methods", len(common), flush=True)
    for metric, variant in strongest.items():
        print(metric, variant, means[PRIMARY][metric], means[variant][metric], contrasts[metric], flush=True)


if __name__ == "__main__":
    run()
