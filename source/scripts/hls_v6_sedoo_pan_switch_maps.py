"""Independently replay the largest common NIRv switch window in each new region."""

import json
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from hls_v5_products import checksum
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v6_native_visible_application_maps import grids
from hls_v6_pareto_case import write_raster
from hls_v6_sedoo_pan_product import data, cohort, evaluate, geometry, scorer, temporal, LOCK, OUT as RESULTS_FILE
from scientific_replay import verify_source


OUT = data.BASE / "SWITCH_MAP_REPLAY.json"
MAPS = data.BASE / "product_tiffs"
FIGURE = RESULTS / "figures" / "sedoo_frozen_pan_nirv_switch.png"
LABELS = ("Observed Landsat change", "Official HLS", "15 m PAN area method", "Strongest same-input control",
          "Reduction in absolute error")


def lookup(path, field):
    return {(r["area"], r["day"]): r for r in json.loads(path.read_bytes())[field]}


def run():
    issued = json.loads(RESULTS_FILE.read_bytes())
    verify_source(LOCK, issued["registration_sha256"])
    verify_source(data.PLAN, issued["product_plan_sha256"])
    for name, digest in json.loads(LOCK.read_bytes())["files_sha256"].items():
        verify_source(ROOT/name, digest)
    plan = json.loads(data.PLAN.read_bytes())
    plan["strongest_same_information_controls"] = plan["same_input_controls"]
    control = issued["actual_nirv_switch"]["strongest_same_input_per_metric"]["mae"]
    dates, qa, companions, offsets = (lookup(path, field) for path, field in (
        (data.INPUTS, "dates"), (cohort.QUALITY, "records"), (data.ENDPOINTS, "dates"), (geometry.OUT, "dates")))
    selected = [max((r for r in issued["intervals"] if r["area"] == a), key=lambda x: x["n_90m_cells"]) for a in plan["sites"]]
    spectra = pd.read_csv(scorer.route.REFERENCE)
    proof = []
    FIGURE.parent.mkdir(exist_ok=True)
    MAPS.mkdir(exist_ok=True)
    for row in selected:
        area, day = row["area"], row["sentinel_day"]
        other = next(d for d in row["dates"] if d != day)
        key = area, day
        position = offsets[key]
        pan, green, independence = position["panchromatic"], position["sentinel_visible"], position["offsets"]
        for name, digest in issued["source_hashes"][":".join(key)].items():
            verify_source(ROOT/name, digest)
        relevant = {"directions": independence[geometry.PAN], "pan": pan, "green": green, "independent_directions": independence}
        with patch.object(scorer, "evaluate", evaluate):
            corrected = temporal.scene(dates[key], relevant, spectra, {"area": area, "site": area, "day": day},
                                       plan, temporal.registration.anchor_support(qa[key]))
        pair = companions[area, other]
        real = temporal.reference.observation(pair["layers"], temporal.registration.l30_support(
            {"layers": pair["quality_layers"]}))
        earlier = day < other
        first, last = (corrected, real) if earlier else (real, corrected)
        measured = temporal.change(first, last, plan, sentinel_first=earlier, sentinel_last=not earlier)
        for method, score in measured["scores"].items():
            temporal.verify_scores(score, row["scores"][method])
        before, after, _ = temporal.aggregate_intersection(first, last)
        change = after[:, :1]-before[:, 1:] if earlier else after[:, 1:]-before[:, :1]
        estimate = dict(zip(temporal.methods(plan), change.T, strict=True))
        field, frame = grids(corrected, real, estimate, plan, first, last, control, row)
        output = MAPS / f"{area}_{row['dates'][0]}_{row['dates'][1]}_nirv_90m.tif"
        tif = write_raster(output, frame, field, LABELS)
        with rasterio.open(output) as raster:
            decoded = raster.read(masked=True)
            for i, n in enumerate(("official", plan["candidate"], control), 1):
                np.testing.assert_allclose(np.mean(abs(decoded[i]-decoded[0])), row["scores"][n]["mae"], rtol=0, atol=2e-8)
        proof.append({"area": area, "dates": row["dates"], "n_90m_cells": row["n_90m_cells"], "map": tif})
        print(area, row["dates"], row["n_90m_cells"], flush=True)

    figure, axes = plt.subplots(len(proof), len(LABELS), figsize=(13, 6.1), layout="constrained", squeeze=False)
    figure.get_layout_engine().set(h_pad=.18, w_pad=.10)
    for i, row in enumerate(proof):
        with rasterio.open(ROOT/row["map"]["path"]) as source:
            fields = source.read(masked=True)
        for j, (axis, field) in enumerate(zip(axes[i], fields, strict=True)):
            span = .18 if j<4 else .035
            cmap = plt.get_cmap("PRGn" if j<4 else "RdBu").with_extremes(bad="#eeeeee")
            rendered = axis.imshow(field, cmap=cmap, vmin=-span, vmax=span, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            if i == 0:
                axis.set_title(LABELS[j], fontsize=9)
            if j == 0:
                observed = rendered
                axis.set_ylabel(f"{row['area'].upper()}\n{' to '.join(row['dates'])}", fontsize=9)
    figure.colorbar(observed, ax=axes[:, :4], orientation="horizontal", label="NIRv change", shrink=.65, extend="both")
    figure.colorbar(rendered, ax=axes[:, 4], orientation="horizontal", label="Absolute error reduction", extend="both")
    figure.savefig(FIGURE, dpi=160, bbox_inches="tight", pad_inches=.12)
    plt.close(figure)
    write_json(OUT, {"independently_replayed": proof, "product_results_sha256": checksum(RESULTS_FILE),
                     "figure": FIGURE.relative_to(ROOT).as_posix(), "figure_sha256": checksum(FIGURE)})


if __name__ == "__main__":
    run()
