"""Independently replay geographic statistics and audit actual product pixels."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import rasterio

import hls_v6_native_external as first
import hls_v6_transfer_external as second
from hls_v5_bandpass import ndvi
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v6_paired_native_statistics import METRICS, date_table, robust_summary
from scientific_replay import ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE, equivalent_json, verify_source


def counts_from_map(path, result, candidate):
    with rasterio.open(path) as source:
        a = source.read()
        if not (source.crs and source.res == (30., 30.) and source.nodata == -9999 and a.shape[0] in (5, 9)):
            raise ValueError("Unexpected 30 m mapped product definition")
    if a.shape[0] == 9:
        mapped = a[4] == 1
        for ndvi_band, red, nir in ((0, 5, 6), (1, 7, 8)):
            actual = ndvi(a[red, mapped], a[nir, mapped])
            if not np.allclose(a[ndvi_band, mapped], actual, atol=2e-7, rtol=0):
                raise AssertionError("Product NDVI cannot be reconstructed from its red and narrow NIR")
    patch_y, patch_x = np.indices(a.shape[-2:])
    zones = (patch_y >= a.shape[1]//2).astype(int)*2+(patch_x >= a.shape[2]//2)
    misclassified = (a[3] == 1) != ((a[1] >= .6) & (a[4] == 1))
    if np.count_nonzero(misclassified & (abs(a[1]-.6) > 5e-8)):
        raise AssertionError("Stored vegetation-area raster differs beyond exact-threshold rounding")
    compared = 0
    for fold in result["overlap_folds"]:
        chosen = (a[2] != -9999) & (zones == fold["quadrant"])
        if chosen.sum() != fold["n"]:
            raise AssertionError("Mapped withheld L30 and processed receiver counts diverge")
        reference = a[2, chosen].astype(np.float64)
        for j, method in ((0, "official"), (1, candidate)):
            output = a[j, chosen].astype(np.float64)
            expected = fold["limited_donor_scores"]["32"][method]
            calculated = np.mean(abs(output-reference))
            if not isclose(calculated, expected["ndvi_mae"], abs_tol=1e-7, rel_tol=0):
                raise AssertionError(f"NDVI MAE from mapped pixels differs at {method}")
            # Float32 DN encoding can straddle the exact threshold by one ULP.
            at_threshold = np.count_nonzero(abs(output-.6) <= 5e-8)+np.count_nonzero(abs(reference-.6) <= 5e-8)
            area = 100*abs(np.mean(output >= .6)-np.mean(reference >= .6))
            if not isclose(area, expected[METRICS[-1]], abs_tol=at_threshold/len(reference)*100+1e-8, rel_tol=0):
                raise AssertionError(f"Vegetation area from mapped pixels differs at {method}")
        compared += int(chosen.sum())
    return compared


def with_asset_receipts(receipt):
    if receipt["status"] != "ok":
        return ()
    metadata = receipt["alternate"]
    return (*receipt["layers"], *metadata["layers"], *receipt["raw_native_assets"].values(),
            {"path": metadata["metadata"], "sha256": metadata["xml_sha256"]})


def without_raster_encoding(data):
    return {**data, **({"application_product": {k: v for k, v in data["application_product"].items()
                                               if k not in {"path", "sha256"}}} if "application_product" in data else {})}


def replay(science_path, receipt_path, freeze_path, candidate, summary, *, review, second_run=False):
    numerical_tolerance = (ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE)
    recorded = json.loads(science_path.read_bytes())
    verify_source(freeze_path, recorded["freeze_sha256"])
    registration = second.locked(check_catalogues=not review) if second_run else first.locked(check_catalogues=not review)
    dates = date_table(recorded["all_frozen_dates"], 32)
    equivalent_json(recorded["paired_summary"], summary(dates), "$dates", numerical_tolerance)
    for key, site_values in recorded["sites"].items():
        equivalent_json(site_values, summary([r for r in dates if r["area"] == key]), key, numerical_tolerance)
    for method, row in recorded["paired_summary"].get("mean_date_scores", {}).items():
        for metric in METRICS:
            if not isclose(row[metric], fmean(x["scores"][method][metric] for x in dates), abs_tol=1e-12, rel_tol=0):
                raise AssertionError(f"Independent mean mismatch for {method}/{metric}")

    inputs = json.loads(receipt_path.read_bytes())
    cases = {(x["area"], x["day"]): x for x in inputs["dates"]}
    if inputs["freeze_sha256"] != recorded["freeze_sha256"] or set(cases) != {
            (x["area"], x["day"]) for rows in registration["sites"].values() for x in rows}:
        raise AssertionError("Frozen source day and report identifiers disagree")
    mapped = raw = replayed = checked_pixels = 0
    prior = pd.read_csv(second.STUDY_BASIS)
    scratch = ROOT / "tmp"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="native_geo_replay_", dir=scratch) as temp:
        destination = Path(temp).resolve()
        if not destination.is_relative_to(scratch.resolve()):
            raise ValueError("Geographic replay must stay in the workspace")
        for r in recorded["all_frozen_dates"]:
            issued = r.get("application_product")
            if issued and (not review or (ROOT/issued["path"]).is_file()):
                verify_source(ROOT/issued["path"], issued["sha256"])
                checked_pixels += counts_from_map(ROOT/issued["path"], r, candidate)
                mapped += 1
            item = cases[r["area"], r["day"]]
            assets = with_asset_receipts(item)
            if not assets or (review and not all((ROOT/a["path"]).is_file() for a in assets)):
                continue
            for asset in assets:
                verify_source(ROOT/asset["path"], asset["sha256"])
                raw += 1
            if second_run:
                rebuilt = second.reduce_scene(item, prior, maps=destination)
            else:
                rebuilt = first.score_case(item, item["wrs"], item["alternate"], item, prior, True, destination) | {"acquisition": "ok"}
            equivalent_json(without_raster_encoding(r), without_raster_encoding(rebuilt), r["day"], numerical_tolerance)
            replayed += 1
    return {"freeze_sha256": recorded["freeze_sha256"], "recorded_date_means_recalculated": len(dates),
            "recorded_relative_study_checks": recorded["primary_checks"], "packed_rasters_verified": mapped,
            "genuinely_withheld_pixels_replayed_from_maps": checked_pixels, "strict_original_sources_rechecked": raw,
            "raw_product_dates_rescored": replayed}


def pan_replay(review):
    import hls_v6_pan_geographic_validation as pan

    if not pan.OUT.is_file():
        return None
    tolerance = ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE
    result = json.loads(pan.OUT.read_bytes())
    reg = pan.locked(not review)
    verify_source(pan.REGISTRATION, result["freeze_sha256"])
    method = reg["operation"]
    table = date_table(result["all_frozen_dates"], reg["donor_budget"])
    equivalent_json(result["paired_summary"], pan.summarize(table, method), "PAN date effects", tolerance)
    for area, stats in result["sites"].items():
        equivalent_json(stats, pan.summarize([r for r in table if r["area"] == area], method), area, tolerance)
    decision = {"min_independent_dates": all(s["n_dates"] >= reg["min_dates_per_region"] for s in result["sites"].values())}
    if all(s["n_dates"] for s in result["sites"].values()):
        values = {m: {q: fmean(t["scores"][m][q] for t in table) for q in METRICS} for m in table[0]["scores"]}
        ndvi_means = {m: v["ndvi_mae"] for m,v in values.items()}
        leading = min(reg["compare_equal_information"], key=ndvi_means.get)
        if leading != result["strongest_same_input"]:
            raise AssertionError("Recomputed strongest same-observation control differs")
        target = ndvi_means[method]
        paired = result["paired_summary"]["contrasts_to_primary_method"][leading]["ndvi_mae"]
        group = [{m: s["mean_date_scores"][m]["ndvi_mae"] for m in ("official",leading,method)} for s in result["sites"].values()]
        decision.update({"overall_gain_at_least_point004_over_official": ndvi_means["official"]-target>=reg["ndvi_gain_over_official"],
                         "lower_error_than_refit_published": target<ndvi_means["published_red"],
                         "lower_error_than_strongest_same_input": target<ndvi_means[leading],
                         "positive_for_both_areas_against_official_and_strongest":all(min(g["official"],g[leading])>g[method] for g in group),
                         "same_info_date_interval_wholly_positive":paired["paired_dates_preserving_areas_95pct"][0]>0,
                         "actual_threshold_area_gain_over_official":values["official"][METRICS[-1]]>values[method][METRICS[-1]]})
    if decision != result["primary_checks"] or all(decision.values()) != (result["state"]=="passed_frozen_product_gates"):
        raise AssertionError("Independent geographic acceptance calculation disagrees")
    hls = json.loads(pan.HLS_INPUTS.read_bytes())
    photos = json.loads(pan.PAN_INPUTS.read_bytes())
    alignment = json.loads(pan.OBSERVATIONS.read_bytes())
    if any(r["freeze_sha256"]!=result["freeze_sha256"] for r in (hls,photos,alignment)):
        raise AssertionError("PAN measured source registrations diverge")
    raw = {(r["area"],r["day"]):r for r in hls["dates"]}
    required = {("l",b) for b in ("B04","B05","Fmask","SZA","VZA")}
    required |= {("s",b) for b in ("B03","B04","B8A","Fmask","SZA","VZA","SAA","VAA")}
    standard=0
    rescored=0
    pixels=0
    checked=0
    reference=pd.read_csv(pan.REFERENCE)
    for row in result["all_frozen_dates"]:
        product = row.get("application_product")
        if product and (not review or (ROOT/product["path"]).is_file()):
            verify_source(ROOT/product["path"],product["sha256"])
            pixels += counts_from_map(ROOT/product["path"],row,method)
            checked += 1
        key=row["site"],row["day"]
        original=raw[key]
        if original["status"] != "ok":
            continue
        subset=original | {"layers":[r for r in original["layers"] if not review or (r["side"],r["band"]) in required]}
        observed=photos["raw_panchromatic_sources"][key[0]]["days"][key[1]]
        index=":".join(key)
        green=alignment["green_sources"].get(index)
        inputs=[*with_asset_receipts(subset),*observed.values(),green]
        if green is None or (review and not all((ROOT/z["path"]).is_file() for z in inputs)):
            continue
        for z in inputs:
            verify_source(ROOT/z["path"],z["sha256"])
        standard+=len(inputs)
        if index not in alignment["diagnostics"]:
            continue
        measured=pan.original_displacement(subset,green,observed)
        equivalent_json(alignment["diagnostics"][index],measured,index,tolerance)
        rebuilt=pan.assess(subset,measured,reference,guarded=True)
        folded=[{"quadrant":f["quadrant"],"n":f["n"],"donors":f["donor_count"],
                 "limited_donor_scores":{"32":f["metrics"]},"calibration_strength":f["calibration_strength"]} for f in rebuilt["folds"]]
        equivalent_json(row["overlap_folds"],folded,index+" scores",tolerance)
        rescored+=1
    return {"freeze_sha256":result["freeze_sha256"],"recorded_date_means_recalculated":len(table),
            "recorded_relative_study_checks":result["primary_checks"],"packed_rasters_verified":checked,
            "genuinely_withheld_pixels_replayed_from_maps":pixels,"strict_original_sources_rechecked":standard,
            "original_pan_and_hls_dates_rescored":rescored}


def run(review=False):
    r1 = RESULTS/"NATIVE_EXTERNAL_SCIENTIFIC_RESULTS.json"
    response = {"scope": "light review" if review else "full workspace"}
    if r1.is_file():
        response["first_geographic_freeze"] = replay(r1, first.RECEIPTS, first.FROZEN, first.CANDIDATE,
                                                    robust_summary, review=review)
    if second.OUTCOME.is_file():
        response["second_geographic_freeze"] = replay(second.OUTCOME, second.RECEIPT, second.REGISTRATION,
                                                     second.CANDIDATE, second.summarize, review=review, second_run=True)
    prospective_pan=pan_replay(review)
    if prospective_pan is not None:
        response["pan_geographic_freeze"] = prospective_pan
    from hls_v6_pan_simple_validation import OUT as simple_result, settings as simple_settings
    if simple_result.is_file():
        with simple_settings():
            response["direct_pan_geographic_freeze"] = pan_replay(review)
    write_json(RESULTS/"V6_GEOGRAPHIC_REPLAY_AUDIT.json", response)
    print(response, flush=True)
    return response


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", action="store_true")
    run(parser.parse_args().review)
