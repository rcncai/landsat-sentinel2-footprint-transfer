"""Independently replay numeric results and native representative products."""

import json
from statistics import fmean

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling

import hls_v6_blend_branch_attribution as attribution
import hls_v6_blend_external as study
import hls_v6_blend_selection_bound as selection
from hls_v6_direct_pan_alignment import original_displacement
from hls_v6_geographic_replay import with_asset_receipts
from hls_v6_inputs import ROOT
from hls_v6_joint_sampling import read as read_native
from hls_v6_spatial_response import remap
from hls_v6_pareto_case import metrics
from scientific_replay import compare_scientific_result, verify_source


def check(a,b):
    compare_scientific_result(".json",json.dumps(a).encode(),json.dumps(b).encode())


def representative_dates(study_result):
    selected={}
    for row in study_result["all_frozen_dates"]:
        if not row["overlap_folds"]:
            continue
        area=row["area"]
        score=sum(f["n"] for f in row["overlap_folds"])
        if area not in selected or score>sum(f["n"] for f in selected[area]["overlap_folds"]):
            selected[area]=row
    return selected


def verified_map(row, artifact, candidate=study.CANDIDATE):
    path=ROOT/artifact["path"]
    verify_source(path,artifact["sha256"])
    with rasterio.open(path) as source:
        if source.count!=12 or source.res!=(30.,30.) or source.nodata!=-9999.:
            raise ValueError("Georeferenced scientific product bands are inconsistent")
        data=source.read().astype(float)
    y,x=np.indices(data[0].shape)
    q=2*(y>=data.shape[1]//2)+(x>=data.shape[2]//2)
    counted=0
    for fold in row["overlap_folds"]:
        relevant=(q==fold["quadrant"])&(data[4]!=-9999.)
        if np.count_nonzero(relevant)!=fold["n"]:
            raise ValueError("Misidentified held-out Landsat support")
        numbers=metrics(data[2:4,relevant].T,data[4:6,relevant].T)
        expected=fold["limited_donor_scores"]["32"][candidate]
        for name in ("ndvi_mae","nir_mae","red_mae","nirv_mae"):
            np.testing.assert_allclose(numbers[name],expected[name],rtol=0,atol=1e-7)
        counted += fold["n"]
    return counted


def verify_native_product(case, artifact, evidence):
    path = ROOT / artifact["path"]
    verify_source(path, artifact["sha256"])
    radiometry = case["alternate"]["metadata"]
    inputs = {"B8A": case["raw_native_assets"]["B8A"] | {"radiometric_metadata": radiometry}}
    source_data, source_grid = read_native(inputs, case["wrs"]["quantization"], "B8A")
    with rasterio.open(path) as src:
        if src.count != 1 or src.res != (10., 10.) or src.crs != source_grid[2]:
            raise ValueError("The native support intermediate is on the wrong grid")
        data = src.read(1, masked=True).filled(np.nan)
        transform, crs = src.transform, src.crs
    mapped = remap(data, transform, crs, *source_grid, Resampling.average)
    present = np.isfinite(mapped)
    if (int(present.sum()) != evidence["complete_20m_footprints"]
            or int(np.isfinite(data).sum()) != 4 * int(present.sum())):
        raise ValueError("The intermediate does not issue the same complete 20 m footprints")
    difference = float(np.max(np.abs(mapped[present] - source_data[present])))
    if difference > 1e-7:
        raise ValueError("The emitted native raster did not preserve the measured B8A means")
    return int(present.sum()), difference


def verify_independent_means(report):
    scopes = [(None, report["summary"])] + list(report["regions"].items())
    for region, summary in scopes:
        rows = [r for r in report["all_frozen_dates"] if r["overlap_folds"]
                and (region is None or region == r["area"])]
        if len(rows) != summary["n_dates"]:
            raise ValueError("Independent count of qualifying dates disagrees")
        for method, outcomes in summary["mean_date_scores"].items():
            for name, average in outcomes.items():
                date_values = [fmean(f["limited_donor_scores"]["32"][method][name]
                                    for f in row["overlap_folds"]) for row in rows]
                np.testing.assert_allclose(fmean(date_values), average, rtol=0, atol=1e-12)


def run():
    lock, optical, geo=study.cases()
    original=json.loads(study.OUT.read_bytes())
    raw_replay=json.loads(study.REPLAY.read_bytes())
    diagnostics = json.loads(attribution.OUT.read_bytes())
    bounds = json.loads(selection.OUT.read_bytes())
    attribution_rows = {(r["area"], r["day"]): r["overlap_folds"] for r in diagnostics["rows"]}
    check(diagnostics["b8a_support_interaction_at_fixed_atmosphere"],
          attribution.support_interaction(diagnostics["rows"]))
    check(bounds["new_panel_after_unblinding"], selection.audit(original["all_frozen_dates"]))
    verify_source(study.LOCK,original["freeze_sha256"])
    references=representative_dates(original)
    spectral=pd.read_csv(study.REFERENCE)
    measured=0
    originals=0
    pixels=0
    support_count=0
    max_support_error=0.
    for region,row in references.items():
        index=row["site"],row["day"]
        tag=":".join(index)
        case=optical[index]
        source=geo["source_crops"][tag]
        green=geo["green"][tag]
        for asset in (*with_asset_receipts(case),*source.values(),green):
            verify_source(ROOT/asset["path"],asset["sha256"])
            originals+=1
        recovered=original_displacement(case,green,source)
        check(geo["measured"][tag],recovered)
        recalculated=study.methods_and_diagnostics(case,recovered,spectral,identity=row)
        check({k:row[k] for k in recalculated},recalculated)
        check(attribution_rows[index], list(attribution.paired_scores(case, recovered, row)))
        obtained=raw_replay["sample_products"][region]
        pixels += verified_map(row,obtained["geotiff"])
        support=obtained["native_support"]["native_conserved_product"]
        footprints, error = verify_native_product(case, support, obtained["native_support"])
        support_count += footprints
        max_support_error = max(max_support_error, error)
        measured+=1
    verify_independent_means(original)
    decision=study.summarize(original["all_frozen_dates"],lock)
    check({k:original[k] for k in decision},decision)
    print(json.dumps({"independent_representatives":measured,"verified_native_source_hashes":originals,
                      "scored_product_pixel_dates":pixels,"dates_in_paired_statistics":decision["summary"]["n_dates"],
                      "native_footprints_recombined_from_emitted_geotiff":support_count,
                      "maximum_native_mean_error_in_emitted_geotiff":max_support_error,
                      "verified_diagnostic_support_interaction_and_selection_bound":True,
                      "verified_checks":decision["checks"]}),flush=True)


if __name__=="__main__":
    run()



