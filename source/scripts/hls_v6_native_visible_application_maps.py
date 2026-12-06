"""Export real 90 m NIRv switch changes from each independent region and replay the scores."""

import argparse
import json
from unittest.mock import patch

from affine import Affine
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

import hls_v6_native_visible_product_validation as trial
from hls_v5_products import checksum
from hls_v6_area_nirv_intervals import PIXELS_PER_90M_CELL, aggregate_intersection
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v6_pareto_case import write_raster
from scientific_replay import verify_source


MAPS = RESULTS / "native_visible_switch_products"
FIGURE = RESULTS / "figures" / "native_visible_independent_switch.png"
OUT = RESULTS / "PAN_AREA_PROSPECTIVE_NATIVE_VISIBLE_MAP_REPLAY.json"
LABELS = ("Observed Landsat change", "Official HLS", "Local geometry", "Strongest same-input control", "Error reduction vs HLS")
SITES = {"beauce_cereal_plain": "Beauce", "willamette_valley": "Willamette"}


def grids(anchor, endpoint, predicted, plan, first, last, control, exported):
    p, q, count = aggregate_intersection(first, last)
    if (len(p), count) != (exported["n_90m_cells"], exported["n_30m_pixels"]):
        raise ValueError("The map no longer uses the measured temporal support")
    shared, a, _ = np.intersect1d(anchor["keys"], endpoint["keys"], assume_unique=True, return_indices=True)
    east, north = (anchor["coordinates"][a]//3).T
    cell, occupancy = np.unique(east*1_000_000+north, return_counts=True)
    cell = cell[occupancy >= PIXELS_PER_90M_CELL]
    if len(cell) != len(p) or len(shared) < count:
        raise ValueError("The published grid IDs do not reproduce the scoring support")
    observed = q[:, 0] - p[:, 0]
    fields = [observed, *(predicted[name] for name in (plan["baseline_official"], plan["candidate"], control))]
    fields.append(abs(fields[1]-observed)-abs(fields[2]-observed))
    x, y = cell//1_000_000, cell%1_000_000
    height, width = int(np.ptp(y))+1, int(np.ptp(x))+1
    layout = np.full((len(LABELS), height, width), -9999., dtype=float)
    layout[:, y.max()-y, x-x.min()] = np.stack(fields)
    frame = Affine(90., 0., int(x.min())*90., 0., -90., (int(y.max())+1)*90.)
    return layout, ((height, width), frame, rasterio.crs.CRS.from_wkt(anchor["crs"]))


def run(change_span=.20, error_span=.035):
    signed = json.loads(trial.LOCK.read_bytes())
    for path, digest in signed["files_sha256"].items():
        verify_source(ROOT/path, digest)
    published = json.loads(trial.OUT.read_bytes())
    verify_source(trial.LOCK, published["registration_sha256"])
    plan = json.loads(trial.spatial.PLAN.read_bytes())
    plan["strongest_same_information_controls"] = signed["native_input_primary_controls"]
    control = published["actual_nirv_switch_results"]["strongest_same_input_per_metric"]["mae"]
    rows = [max([r for r in published["intervals"] if r["area"] == area], key=lambda r: r["n_90m_cells"]) for area in SITES]
    scenes, shifts, quality, rest, saved = ({(r["area"], r["day"]): r for r in rows} for rows in (
        json.loads(trial.execution.HLS.read_bytes())["dates"], json.loads(trial.visible.OUT.read_bytes())["dates"],
        json.loads(trial.registration.ANCHORS.read_bytes())["records"], json.loads(trial.endpoints.OUT.read_bytes())["dates"], published["dates"]))
    spectra = pd.read_csv(trial.spatial.route.REFERENCE)
    recovered = []
    with patch.object(trial.spatial, "evaluate", trial.native_score), patch.object(trial.temporal, "PRIOR_GATED", {}):
        for row in rows:
            a = row["area"], row["sentinel_day"]
            b = row["area"], next(d for d in row["dates"] if d != a[1])
            restored = trial.temporal.scene(scenes[a], {"directions": shifts[a]["fitted_visible_offsets"]}, spectra,
                                            saved[a], plan, trial.registration.anchor_support(quality[a]))
            l30 = trial.reference.observation(rest[b]["layers"], trial.registration.l30_support({"layers": rest[b]["quality_layers"]}))
            early = a[1] < b[1]
            first, last = (restored, l30) if early else (l30, restored)
            measured = trial.temporal.change(first, last, plan, sentinel_first=early, sentinel_last=not early)
            for method, score in measured["scores"].items():
                trial.temporal.verify_scores(score, row["scores"][method])
            start, end, _ = aggregate_intersection(first, last)
            diff = (end[:, :1] - start[:, 1:]) if early else (end[:, 1:] - start[:, :1])
            columns = dict(zip(trial.temporal.methods(plan), diff.T, strict=True))
            values, grid = grids(restored, l30, columns, plan, first, last, control, row)
            path = MAPS / f"{a[0]}_{row['dates'][0]}_{row['dates'][1]}_nirv_90m.tif"
            raster = write_raster(path, grid, values, LABELS)
            with rasterio.open(path) as data:
                candidate = data.read(masked=True)
                for i, name in ((1, plan["baseline_official"]), (2, plan["candidate"]), (3, control)):
                    np.testing.assert_allclose(np.mean(abs(candidate[i]-candidate[0])), row["scores"][name]["mae"], rtol=0, atol=2e-8)
            recovered.append({"area": a[0], "dates": row["dates"], "n_90m_cells": row["n_90m_cells"], "map": raster})
    figure, axes = plt.subplots(2, 5, figsize=(13, 6.1), layout="constrained")
    figure.get_layout_engine().set(h_pad=.18, w_pad=.10)
    for i, row in enumerate(recovered):
        with rasterio.open(ROOT/row["map"]["path"]) as raster:
            images = raster.read(masked=True)
        for j, (panel, layer) in enumerate(zip(axes[i], images, strict=True)):
            span = change_span if j < 4 else error_span
            rendered = panel.imshow(layer, cmap=plt.get_cmap("RdBu" if j==4 else "PRGn").with_extremes(bad="#eeeeee"),
                                    vmin=-span, vmax=span, interpolation="nearest")
            panel.tick_params(bottom=False, labelbottom=False, left=False, labelleft=False)
            if i == 0:
                panel.set_title(LABELS[j], fontsize=9)
            if j == 0:
                panel.set_ylabel(f"{SITES[row['area']]}\n{row['dates'][0]} to {row['dates'][1]}", fontsize=9)
                main = rendered
    figure.colorbar(main, ax=axes[:, :4], orientation="horizontal", shrink=.65, label="NIRv change")
    figure.colorbar(rendered, ax=axes[:, 4], orientation="horizontal", label="Absolute error reduction", extend="both")
    figure.savefig(FIGURE, dpi=165, bbox_inches="tight", pad_inches=.12)
    plt.close(figure)
    write_json(OUT, {"product_score_sha256": checksum(trial.OUT), "representative_maps": recovered,
                     "figure": FIGURE.relative_to(ROOT).as_posix(), "figure_sha256": checksum(FIGURE)})
    print([(r["area"], r["n_90m_cells"]) for r in recovered], flush=True)


def run_fresh():
    import hls_v6_area_native_fresh_execution as fresh

    with fresh.paths(), patch.dict(globals(), {
        "SITES": {"pergamino_pampas": "Pergamino", "yazoo_mississippi_delta": "Yazoo"},
        "MAPS": fresh.BASE / "product_tiffs",
        "FIGURE": RESULTS / "figures" / "native_area_fresh_switch.png",
        "OUT": fresh.BASE / "SWITCH_MAP_REPLAY.json",
        "LABELS": ("Observed Landsat change", "Official HLS", "Native area integration",
                   "Strongest same-input control", "Error reduction vs HLS"),
    }):
        run(change_span=.18, error_span=.015)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    if args.fresh:
        run_fresh()
    else:
        run()
