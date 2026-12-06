"""Measure real L30 change in the registered intervals without estimating Sentinel errors."""

import argparse
import json
from statistics import median

import numpy as np

import hls_v6_prospective_geometry_execution as execution
import hls_v6_prospective_hls_receipt_audit as published
import hls_v6_prospective_switch_inputs as inputs
import hls_v6_prospective_switch_intervals as switch
from hls_v5_bandpass import ndvi
from hls_v5_products import checksum
from hls_v6_area_nirv_intervals import aggregate_intersection
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pareto_case import asset
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_PROSPECTIVE_SWITCH_L30_REFERENCE.json"


def observation(layers, quality):
    mask, frame = quality
    bands = []
    for channel in inputs.BANDS:
        data, grid = asset(layers, "l", channel)
        if grid[:2] != frame[:2] or not switch.same_projected_mapping(grid[2].to_wkt(), frame[2]):
            raise ValueError("L30 red, narrow NIR and quality do not use identical projected pixels")
        bands.append(data*.0001)
    red, nir = bands
    reflectance = nir*ndvi(red, nir)
    supported = mask & (red > 0) & (nir > 0) & (red <= 1) & (nir <= 1)
    y, x = np.where(supported)
    e, n = frame[1]*(x+.5, y+.5)
    points = np.column_stack((np.floor(e/30).astype(np.int64), np.floor(n/30).astype(np.int64)))
    return {"keys": points[:, 0]*1_000_000+points[:, 1], "coordinates": points,
            "values": reflectance[supported, None], "crs": frame[2]}


def run(verify):
    masks = json.loads(switch.ANCHORS.read_bytes())
    selected = json.loads(switch.OUT.read_bytes())
    optical = json.loads(execution.HLS.read_bytes())
    audit = json.loads(published.OUT.read_bytes())
    extra = json.loads(inputs.OUT.read_bytes())
    verify_source(execution.HLS, audit["optical_receipt_sha256"])
    verify_source(switch.OUT, extra["switch_registration_sha256"])
    verify_source(switch.ANCHORS, selected["anchor_quality_sha256"])
    anchors, independent, quality = ({(r["area"], r["day"]): r for r in payload} for payload in
                                     (optical["dates"], extra["dates"], masks["records"]))
    observations, summary = [], {}
    for area, region in selected["site_summary"].items():
        records = []
        for row in region["selected_nonoverlapping_intervals"]:
            a, b = (area, row["switch_day"]), (area, row["l30_only_day"])
            start, end = anchors[a], independent[b]
            result = {"area": area} | row
            if start["status"] != "ok" or any(layer["status"] != "ok" for layer in end["layers"]):
                records.append(result | {"status": "missing_complete_independent_optical_receipt"})
                continue
            anchor = observation(start["layers"], switch.anchor_support(quality[a]))
            endpoint = observation(end["layers"], switch.l30_support({"layers": end["quality_layers"]}))
            first, second = (anchor, endpoint) if a[1] < b[1] else (endpoint, anchor)
            before, after, n = aggregate_intersection(first, second)
            if len(before) == 0:
                records.append(result | {"status": "no_real_common_90m_cells"})
                continue
            difference = after[:, 0]-before[:, 0]
            records.append(result | {"status": "real_l30_reference", "included_90m_cells": len(difference),
                                     "included_30m_pixels": n, "median_abs_nirv_change": float(np.median(abs(difference))),
                                     "mean_signed_nirv_change": float(difference.mean())})
        complete = [r for r in records if r["status"] == "real_l30_reference"]
        summary[area] = {"n_intervals_with_real_l30_reference": len(complete),
                         "n_reference_90m_cells": sum(r["included_90m_cells"] for r in complete),
                         "median_of_interval_median_abs_nirv_change": median(r["median_abs_nirv_change"] for r in complete) if complete else None}
        observations.extend(records)
    result = {"scope": "observed L30 at both times, independently of any new Sentinel-2 score",
              "application_scores_computed": 0, "switch_registration_sha256": checksum(switch.OUT),
              "reference_input_manifests_sha256": [checksum(execution.HLS), checksum(inputs.OUT)],
              "site_summary": summary, "intervals": observations}
    if verify:
        if result != json.loads(OUT.read_bytes()):
            raise ValueError("Observed Landsat change did not independently reproduce")
    else:
        write_json(OUT, result)
    print(summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    run(cli.parse_args().verify)
