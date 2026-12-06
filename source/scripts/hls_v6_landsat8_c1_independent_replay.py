"""Recompute the frozen statistics and release true two-region product map examples."""

from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

import hls_v6_landsat8_c1_prospective_trial as trial
from hls_v5_products import checksum
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v6_native_visible_application_maps import grids
from hls_v6_pareto_case import write_raster
from scientific_replay import verify_source


OUT = trial.inputs.BASE / "INDEPENDENT_REPLAY_AND_PRODUCT_MAPS.json"
RASTERS = trial.inputs.BASE / "products"
FIGURE = RESULTS / "figures" / "landsat8_c1_real_nirv_switch.png"
FIGURE_REFLECTANCE = RESULTS / "figures" / "landsat8_c1_held_out_narrow_nir.png"
NAMES = {"central_uruguay": "Central Uruguay", "middle_ebro": "Middle Ebro"}
SWITCH_LABELS = ("Landsat reference change", "Official HLS", "Proposed correction", "Best same-input control", "Error reduction vs HLS")
NIR_LABELS = ("Held-out Landsat", "Official HLS", "Proposed correction", "Best same-input control", "Error reduction vs HLS")
TEMPORAL = trial.PRIOR.temporal


class ReflectancePixels(TEMPORAL.PixelMetrics):
    def __init__(self, predicted, truth):
        super().__init__(predicted, truth)
        self.narrow = np.asarray(predicted)[:, 1]


def render(receipts, path, titles, scale, error_span, *, changes):
    panels = len(receipts)
    fig, axes = plt.subplots(panels, len(titles), figsize=(13.2, 3.35 * panels), layout="constrained", squeeze=False)
    fig.get_layout_engine().set(h_pad=.2, w_pad=.1)
    for index, row in enumerate(receipts):
        with rasterio.open(ROOT / row["map"]["path"]) as raster:
            layers = raster.read(masked=True)
        for col, (axis, values) in enumerate(zip(axes[index], layers, strict=True)):
            gain = col == len(titles) - 1
            cmap = "RdBu" if gain else ("PRGn" if changes else "viridis")
            lo, hi = (-error_span, error_span) if gain else scale
            image = axis.imshow(values, cmap=plt.get_cmap(cmap).with_extremes(bad="#eeeeee"), vmin=lo, vmax=hi,
                                interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            if index == 0:
                axis.set_title(titles[col], fontsize=9)
            if col == 0:
                common_image = image
                axis.set_ylabel(NAMES[row["area"]] + "\n" + " to ".join(row["dates"]), fontsize=9)
    fig.colorbar(common_image, ax=axes[:, :-1], orientation="horizontal", shrink=.65,
                 label="NIRv change" if changes else "Narrow NIR reflectance")
    fig.colorbar(image, ax=axes[:, -1], orientation="horizontal", label="Absolute error reduction", extend="both")
    fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=.10)
    plt.close(fig)


def reflectance_grid(case, geometry, scored, control, plan):
    original = geometry["offsets"][trial.PRIOR.geometry.PAN]
    _, reference, grid, _, _, support, *_ = trial.PRIOR.area.prepare_transfer(case, original)
    names = (plan["baseline_official"], plan["candidate"], control)
    shape = grid[0]
    image = np.full((5, *shape), -9999.)
    y, x = np.indices(shape)
    zone = 2 * (y >= shape[0] // 2) + (x >= shape[1] // 2)
    for fold in scored["overlap_folds"]:
        mask = support & (zone == fold["quadrant"])
        scores = fold["limited_donor_scores"]["32"]
        truth = reference[mask, 1]
        profiles = [scores[name].narrow for name in names]
        image[:4, mask] = np.vstack((truth, *profiles))
        image[4, mask] = abs(profiles[0] - truth) - abs(profiles[1] - truth)
    return image, grid, support


def run():
    published = trial.inputs.read(trial.OUT)
    plan = trial.inputs.verified_plan()
    verify_source(trial.inputs.PLAN, published["freeze_sha256"])
    verify_source(trial.inputs.SCORE_LOCK, published["scoring_receipt_sha256"])
    lock = trial.inputs.read(trial.inputs.SCORE_LOCK)
    for name, digest in lock["files_sha256"].items():
        verify_source(ROOT / name, digest)
    if trial.PRIOR.scorer.summarize(published["dates"], plan) != published["same_day"]:
        raise ValueError("The registered spatial indicators did not independently reproduce")
    if TEMPORAL.summary(published["intervals"], plan) != published["actual_nirv_switch"]:
        raise ValueError("The registered real-date application indicators did not independently reproduce")
    cases, shifts, quality, endpoints = (trial.inputs.by_date(trial.inputs.read(path)[field]) for path, field in (
        (trial.inputs.INPUTS, "dates"), (trial.measured.OUT, "dates"), (trial.inputs.quality.OUT, "records"),
        (trial.inputs.SWITCH_INPUTS, "dates")))
    old = trial.inputs.by_date(published["dates"])
    spatial = published["same_day"]["strongest_per_metric"]["nir_mae"]
    strongest = published["actual_nirv_switch"]["strongest_same_input_per_metric"]["mae"]
    spectra = pd.read_csv(trial.PRIOR.scorer.route.REFERENCE)
    RASTERS.mkdir(exist_ok=True)
    FIGURE.parent.mkdir(exist_ok=True)
    maps, reflectance = [], []
    for area in plan["sites"]:
        choices = [r for r in published["intervals"] if r["area"] == area]
        if not choices:
            continue
        row = max(choices, key=lambda r: r["n_90m_cells"])
        anchor = row["sentinel_day"]
        other = next(d for d in row["dates"] if d != anchor)
        key = area, anchor
        for day in (anchor, other):
            for file, digest in lock["input_sha256_by_time_and_region"][f"{area}:{day}"].items():
                verify_source(ROOT / file, digest)
        with patch.object(TEMPORAL, "PixelMetrics", ReflectancePixels):
            detail, outgoing = trial.new_method.issue(cases[key], shifts[key], quality[key], spectra, plan)
        for before, after in zip(old[key]["overlap_folds"], detail["overlap_folds"], strict=True):
            trial.PRIOR.scorer.area.recompare(before["limited_donor_scores"]["32"], after["limited_donor_scores"]["32"])
        first, last, change = trial.new_method.change(outgoing, endpoints[area, other], anchor, other, plan)
        if change["n_90m_cells"] != row["n_90m_cells"]:
            raise ValueError("The actual raster did not recover the exact 90 m support")
        for method, score in change["scores"].items():
            TEMPORAL.verify_scores(score, row["scores"][method])
        a, b, _ = TEMPORAL.aggregate_intersection(first, last)
        deltas = b[:, :1] - a[:, 1:] if anchor < other else b[:, 1:] - a[:, :1]
        columns = dict(zip(TEMPORAL.methods(plan), deltas.T, strict=True))
        l30 = last if anchor < other else first
        data, grid = grids(outgoing, l30, columns, plan, first, last, strongest, row)
        path = RASTERS / f"{area}_{row['dates'][0]}_{row['dates'][1]}_nirv_90m.tif"
        rasters = write_raster(path, grid, data, SWITCH_LABELS)
        with rasterio.open(path) as file:
            values = file.read(masked=True)
            for i, method in enumerate((plan["baseline_official"], plan["candidate"], strongest), start=1):
                np.testing.assert_allclose(float(np.mean(abs(values[i] - values[0]))), row["scores"][method]["mae"], rtol=0., atol=2e-8)
        maps.append({"area": area, "dates": row["dates"], "n_90m_cells": row["n_90m_cells"], "map": rasters})

        data, grid, support = reflectance_grid(cases[key], shifts[key], detail, spatial, plan)
        path = RASTERS / f"{area}_{anchor}_narrow_nir_30m.tif"
        raster = write_raster(path, grid, data, NIR_LABELS)
        with rasterio.open(path) as original:
            values = original.read(masked=True)
            rr, cc = np.indices(support.shape)
            zones = 2 * (rr >= support.shape[0] // 2) + (cc >= support.shape[1] // 2)
            for fold in old[key]["overlap_folds"]:
                mask = (zones == fold["quadrant"]) & ~np.ma.getmaskarray(values[0])
                for ix, method in enumerate((plan["baseline_official"], plan["candidate"], spatial), start=1):
                    expected = fold["limited_donor_scores"]["32"][method]["nir_mae"]
                    np.testing.assert_allclose(np.mean(abs(values[ix, mask] - values[0, mask])), expected, rtol=0., atol=2e-8)
        reflectance.append({"area": area, "dates": [anchor], "map": raster})
        print(area, "reproduced", row["n_90m_cells"], flush=True)
    proof = {"score_sha256": checksum(trial.OUT), "paired_statistics_recomputed": True,
             "actual_nirv_maps": maps, "actual_30m_narrow_nir_maps": reflectance}
    if maps:
        render(maps, FIGURE, SWITCH_LABELS, (-.18, .18), .03, changes=True)
        render(reflectance, FIGURE_REFLECTANCE, NIR_LABELS, (0.1, 0.65), .035, changes=False)
        proof["figures"] = [{"path": p.relative_to(ROOT).as_posix(), "sha256": checksum(p)} for p in (FIGURE, FIGURE_REFLECTANCE)]
    write_json(OUT, proof)


if __name__ == "__main__":
    run()
