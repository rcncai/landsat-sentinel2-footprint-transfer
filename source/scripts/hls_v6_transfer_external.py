"""Register and execute the second prospective HLS product transfer evaluation."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from statistics import fmean

import numpy as np
import pandas as pd
import rasterio

import hls_v6_external_geometry_recovery as geometry
import hls_v6_joint_sampling as joint
import hls_v6_native_external as first
import hls_v6_paired_native_statistics as stats
from hls_v5_bandpass import ndvi
from hls_v5_products import checksum
from hls_v6_external_geometry_screen import FRESH_AREAS, SUMMARY
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from hls_v6_radiometric_tie_diagnostic import CANDIDATE, MIXTURE_CONTROLS, OUT, estimates, scoped_estimator
from scientific_replay import verify_source


EXT = R6 / "verified_external_transfer2"
MAPS = RESULTS / "transfer2_external_product_maps"
REGISTRATION = RESULTS / "NATIVE_EXTERNAL_TRANSFER2_FREEZE.json"
PROTOCOL = RESULTS / "NATIVE_EXTERNAL_TRANSFER2_PROTOCOL.md"
RECEIPT = RESULTS / "NATIVE_EXTERNAL_TRANSFER2_INPUTS.json"
OUTCOME = RESULTS / "NATIVE_EXTERNAL_TRANSFER2_RESULTS.json"
ORIGINAL_METHOD = stats.CANDIDATE
ALL_CONTROLS = (*first.COMPARATORS, ORIGINAL_METHOD, *MIXTURE_CONTROLS)
STUDY_BASIS = ROOT / "results/hls_bandpass_v5/grassland_paired_spectra.csv"


def freeze():
    if REGISTRATION.is_file() or any(p.is_file() for p in EXT.rglob("*")):
        raise FileExistsError("Formal transfer inputs or an evaluation registration already exist")
    trial = json.loads(OUT.read_bytes())["candidate_date_scores"]
    scores = {k: fmean(r["scores"][k]["ndvi_mae"] for r in trial) for k in trial[0]["scores"]}
    best = min(ALL_CONTROLS, key=lambda k: scores[k])
    if scores["official"] - scores[CANDIDATE] < .004 or scores[CANDIDATE] >= min(scores[best], scores["published_red"]):
        raise ValueError(f"Development gate against {best} has not passed")
    counts = json.loads(SUMMARY.read_bytes())
    eligible = {a: counts["selected"][a] for a in FRESH_AREAS if len(counts["selected"][a]) >= 10}
    sites = dict(list(eligible.items())[:2])
    if len(sites) != 2:
        raise ValueError("Need two untouched areas with at least ten angular-eligible dates before image acquisition")
    frozen = [ROOT/"scripts"/name for name in (*first.FROZEN_SCRIPTS,
              "hls_v6_external_geometry_recovery.py", "hls_v6_external_geometry_screen.py",
              "hls_v6_radiometric_tie_diagnostic.py", "hls_v6_transfer_external.py")]
    frozen.extend((SUMMARY, PROTOCOL, OUT, STUDY_BASIS, first.FROZEN, RESULTS/"NATIVE_EXTERNAL_SCIENTIFIC_RESULTS.json"))
    area_catalogues = {p: h for p, h in counts["source_metadata_sha256"].items()
                       if any(p.endswith(f"_{area}.json") for area in sites)}
    meta = {"state": "candidate_and_control_registered_before_external_reflectance_reads",
            "time_utc": datetime.now(timezone.utc).isoformat(), "operation": CANDIDATE,
            "donors_per_quadrant": 32, "threshold_ndvi_official": .004, "minimum_external_days_each": 5,
            "candidate_family": "WRS mapped conservation plus measured processor differences and targeted sparse ties",
            "same_information_baselines": ALL_CONTROLS, "sites": sites,
            "centers": {a: FRESH_AREAS[a] for a in sites}, "development_mean_dates": scores,
            "script_and_protocol_sha256": {p.relative_to(ROOT).as_posix(): checksum(p) for p in frozen},
            "source_metadata_sha256": area_catalogues}
    write_json(REGISTRATION, meta)
    print({a: len(s) for a, s in sites.items()}, checksum(REGISTRATION), flush=True)


def locked(*, check_catalogues=False):
    data = json.loads(REGISTRATION.read_bytes())
    for p, h in data["script_and_protocol_sha256"].items():
        verify_source(ROOT/p, h)
    if check_catalogues:
        for p, h in data["source_metadata_sha256"].items():
            verify_source(ROOT/p, h)
    if data["operation"] != CANDIDATE or tuple(data["same_information_baselines"]) != ALL_CONTROLS:
        raise ValueError("Second registration differs from the frozen candidate or comparators")
    return data


@contextmanager
def source_configuration(registered):
    source = {"EXTERNAL_AREAS": tuple(registered["sites"]), "AREAS": registered["centers"],
              "CANDIDATE": CANDIDATE, "FROZEN": REGISTRATION, "RECEIPTS": RECEIPT,
              "HLS_WINDOWS": EXT/"hls_normalized_geometry", "SEN2COR_WINDOWS": EXT/"sen2cor",
              "SPATIAL_WINDOWS": EXT/"spatial", "crop": geometry.update}
    previous = {key: getattr(first, key) for key in source}
    old_reference = geometry.ORIGINAL
    geometry.ORIGINAL = EXT/"hls"
    geometry.ORIGINAL.mkdir(exist_ok=True, parents=True)
    for key, value in source.items():
        setattr(first, key, value)
    try:
        yield
    finally:
        for key, value in previous.items():
            setattr(first, key, value)
        geometry.ORIGINAL = old_reference


def collect():
    registered = locked(check_catalogues=True)
    with source_configuration(registered):
        first.collect()


def capture_product(path, arrays):
    with rasterio.open(path) as image:
        old, profile, desc = image.read(), image.profile, image.descriptions
    if len(arrays) != 0 and len(arrays) > 4:
        raise ValueError("Unexpected number of application receiver windows")
    bands = np.full((4, *old.shape[1:]), -9999., dtype=np.float32)
    yy, xx = np.indices(old.shape[1:])
    quadrants = 2*(yy >= old.shape[1]//2) + (xx >= old.shape[2]//2)
    for quadrant, (before, after) in zip(np.unique(quadrants[old[4] == 1]), arrays, strict=True):
        where = (quadrants == quadrant) & (old[4] == 1)
        if len(before) != int(where.sum()):
            raise ValueError("Saved product geometry differs from emitted receiver reflectances")
        official_vi = ndvi(*before.T)
        corrected = np.clip(after, .00005, 1)
        if not np.allclose(old[0][where], official_vi, atol=1e-7, rtol=0) or not np.allclose(
                old[1][where], ndvi(*corrected.T), atol=1e-7, rtol=0):
            raise ValueError("NDVI raster and emitted red or NIR reflectance disagree")
        bands[:, where] = np.column_stack((before, corrected)).T
    pending = path.with_suffix(".part.tif")
    with rasterio.open(pending, "w", **(profile | {"count": 9})) as image:
        image.write(np.concatenate([old, bands], axis=0))
        image.descriptions = desc + ("Official S30 red", "Official S30 narrow NIR",
                                     "Corrected S30 red", "Corrected S30 narrow NIR")
    pending.replace(path)


def reduce_scene(row, prior, *, maps=MAPS, product=True):
    arrays = []

    def for_product(*args):
        output = estimates(*args, diagnostic=False)
        for prediction in output.values():
            arrays.append((prediction["official"], prediction[CANDIDATE]))
            # Preserve the generic raster output slot used by the archived evaluator.
            prediction[ORIGINAL_METHOD], prediction[CANDIDATE] = prediction[CANDIDATE], prediction[ORIGINAL_METHOD]
        return output

    maps.mkdir(exist_ok=True)
    with scoped_estimator(for_product):
        result = joint.score_case(row, row["wrs"], row["alternate"], row, prior, True, maps)
    for fold in result["overlap_folds"]:
        for prediction in fold["limited_donor_scores"].values():
            prediction[ORIGINAL_METHOD], prediction[CANDIDATE] = prediction[CANDIDATE], prediction[ORIGINAL_METHOD]
    if product and result.get("application_product"):
        p = ROOT / result["application_product"]["path"]
        capture_product(p, arrays)
        result["application_product"]["sha256"] = checksum(p)
        result["application_product"]["reflectance_and_ndvi_bands"] = 9
    return result | {"acquisition": "ok"}


def summarize(rows):
    current = stats.CANDIDATE
    stats.CANDIDATE = CANDIDATE
    try:
        return stats.robust_summary(rows)
    finally:
        stats.CANDIDATE = current


def outcome(registered, rows):
    table = stats.date_table(rows, 32)
    summary = summarize(table)
    by_area = {a: summarize([r for r in table if r["area"] == a]) for a in registered["sites"]}
    verdict = {"min_independent_dates": all(s["n_dates"] >= registered["minimum_external_days_each"]
                                            for s in by_area.values())}
    best = None
    if all(s["n_dates"] for s in by_area.values()):
        score = summary["mean_date_scores"]
        best = min(ALL_CONTROLS, key=lambda k: score[k]["ndvi_mae"])
        q = "ndvi_above_point6_area_error_percentage_points"
        official = score["official"]["ndvi_mae"]
        v = score[CANDIDATE]["ndvi_mae"]
        interval = summary["contrasts_to_primary_method"][best]["ndvi_mae"]["paired_dates_preserving_areas_95pct"]
        verdict |= {"overall_gain_at_least_point004_over_official": official-v >= registered["threshold_ndvi_official"],
                    "lower_error_than_refit_published": v < score["published_red"]["ndvi_mae"],
                    "lower_error_than_strongest_same_input": v < score[best]["ndvi_mae"],
                    "positive_for_both_areas_against_official_and_strongest": all(
                        min(s["mean_date_scores"][k]["ndvi_mae"] for k in ("official", best)) >
                        s["mean_date_scores"][CANDIDATE]["ndvi_mae"] for s in by_area.values()),
                    "same_info_date_interval_wholly_positive": interval[0] > 0,
                    "actual_threshold_area_gain_over_official": score["official"][q] > score[CANDIDATE][q]}
    return {"state": "passed_frozen_product_gates" if all(verdict.values()) else "frozen_product_gates_incomplete",
            "freeze_sha256": checksum(REGISTRATION), "operation": CANDIDATE, "strongest_same_input": best,
            "primary_checks": verdict, "paired_summary": summary, "sites": by_area,
            "all_frozen_dates": rows}


def score():
    registered = locked()
    inputs = json.loads(RECEIPT.read_bytes())
    expected = {(s["area"], s["day"]): [s["landsat"], s["sentinel"]] for group in registered["sites"].values() for s in group}
    keys = [(s["area"], s["day"]) for s in inputs["dates"]]
    if inputs["freeze_sha256"] != checksum(REGISTRATION) or len(keys) != len(expected) or set(keys) != expected.keys():
        raise ValueError("The exact external acquisition panel was not recorded")
    prior = pd.read_csv(STUDY_BASIS)
    rows = []
    for item in inputs["dates"]:
        key = item["area"], item["day"]
        if item["status"] == "ok":
            if [item["landsat"], item["sentinel"]] != expected[key]:
                raise ValueError(f"External source identity changed at {key}")
            r = reduce_scene(item, prior)
        else:
            r = {"area": key[0], "day": key[1], "acquisition": item["status"], "overlap_folds": []}
        rows.append(r)
        print(key, r.get("n", 0), len(r["overlap_folds"]), flush=True)
    decision = outcome(registered, rows)
    write_json(OUTCOME, decision)
    print(decision["state"], decision["primary_checks"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "collect", "score"))
    action = parser.parse_args().action
    {"freeze": freeze, "collect": collect, "score": score}[action]()
