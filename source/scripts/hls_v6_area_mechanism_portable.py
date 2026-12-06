"""Reproduce the formal score and portable brightness-mechanism evidence."""

from contextlib import redirect_stdout
from io import StringIO
from statistics import fmean
import json

import numpy as np
import rasterio

import hls_v6_area_external as area
import hls_v6_area_nirv_intervals as intervals
import hls_v6_area_matched_replication as operator
import hls_v6_area_paired_temporal as paired
import hls_v6_area_temporal_headroom as headroom
import hls_v6_area_temporal_products as time_products
import hls_v6_area_portable as registered
import hls_v6_area_pan_scope as scope
import hls_v6_area_pan_common_gain as gain
import hls_v6_area_pan_cirrus_audit as cirrus
import hls_v6_area_pan_sparse as pan
import hls_v6_area_pan_registered as prospective
import hls_v6_area_pan_registered_products as independent_products
import hls_v6_area_pan_usgs_score as quality
import hls_v6_blend_area_footprint as footprint
from hls_v6_geographic_replay import with_asset_receipts
from hls_v6_inputs import RESULTS,ROOT
from scientific_replay import verify_source


INDEX=RESULTS/"PAN_AREA_MECHANISM_ARCHIVE_EXAMPLES.json"


def product_measure(row):
    photo=row["actual_30m_geotiff"]
    file=ROOT/photo["path"]
    verify_source(file,photo["sha256"])
    with rasterio.open(file) as f:
        if f.count!=5 or f.res!=(30.,30.):
            raise ValueError("Brightness example must be a real 30 m GeoTIFF")
        data=f.read().astype(float)
    rr,cc=np.indices(data.shape[1:])
    q=2*(rr>=data.shape[1]//2)+(cc>=data.shape[2]//2)
    for entry in row["folds"]:
        have=(q==entry["quadrant"])&(data[3]!=-9999.)
        if int(have.sum())!=entry["n"]:
            raise ValueError("The displayed sample switched receiving pixels")
        for band,key in ((1,footprint.AREA_NO_WARP),(2,gain.RAW)):
            stat=np.mean(abs(data[band,have]-data[3,have]))
            expected=entry["scores"][key]["nir_mae"]
            np.testing.assert_allclose(stat,expected,rtol=0,atol=1e-7)
        red=abs(data[1,have]-data[3,have])-abs(data[2,have]-data[3,have])
        np.testing.assert_allclose(red,data[4,have],rtol=0,atol=1e-7)
    return row["n"]


def observed():
    result=json.loads(scope.OUT.read_bytes())
    all_rows=result["rows"]
    floor=result["prior_hls_nominal_relative_difference"]
    below=[row for row in all_rows if row["relative_discrepancy_scope_indicator"]<=floor]
    above=[row for row in all_rows if row["relative_discrepancy_scope_indicator"]>floor]
    recorded={"all":scope.evaluate(all_rows),
              "inside_previous_hls_nominal_inter_sensor_difference":scope.evaluate(below),
              "above_previous_hls_nominal_inter_sensor_difference":scope.evaluate(above)}
    area.recompare(result["summary"],recorded)
    native_maps=sum(product_measure(r) for r in all_rows if "actual_30m_geotiff" in r)
    wanted={tuple(v) for v in json.loads(INDEX.read_bytes())["additional_mechanism_source_dates"]}
    additional=0
    for _,inputs,geometric,rows in (pan.records_new(),pan.records_older()):
        indexed={(r["site"],r["day"]):r for r in rows}
        for key in inputs.keys() & wanted:
            row=indexed[key]
            tag=":".join(key)
            original=inputs[key]
            anchor={"directions":geometric["measured"][tag],"pan":geometric["source_crops"][tag],
                    "green":geometric["green"][tag]}
            for asset in (*with_asset_receipts(original),*anchor["pan"].values(),anchor["green"]):
                verify_source(ROOT/asset["path"],asset["sha256"])
            ref=next(r for r in all_rows if (r["site"],r["day"])==key)
            unref={k:v for k,v in ref.items() if k!="actual_30m_geotiff"}
            actual=scope.replay_scene(original,row,anchor,False)
            area.recompare(unref,actual)
            qa=json.loads(quality.RECEIPTS.read_bytes())
            pinned=next(r for r in qa["examples"] if (r["area"],r["day"])==key)
            score=quality.measure(pinned,original,row,anchor["directions"],anchor["pan"],anchor["green"])
            reference=next(r for r in json.loads(quality.OUT.read_bytes())["rows"] if (r["area"],r["day"])==key)
            area.recompare(score,reference)
            raw_cirrus=json.loads(cirrus.RECEIPTS.read_bytes())
            raw=next(r for r in raw_cirrus["dates"] if (r["area"],r["day"])==key)
            check=cirrus.paired_features(raw,original,row,anchor["directions"])
            ref=next(r for r in json.loads(cirrus.OUT.read_bytes())["observations"] if (r["area"],r["day"])==key)
            area.recompare(check,ref)
            additional+=1
    if additional!=len(wanted) or not additional:
        raise ValueError("At least one radiometric example must replay from the original sources")
    return {"replayed_mechanism_scenes_from_raw":additional,"measured_mechanism_map_pixel_dates":native_maps,
            "recomputed_disclosed_mechanism_dates":len(all_rows),"predicted_high_discrepancy_dates":len(above)}


def temporal_application():
    observed = json.loads(intervals.OUT.read_bytes())
    verify_source(intervals.PROTOCOL, observed["paired_protocol_sha256"])
    verify_source(area.LOCK, observed["earlier_frozen_study_sha256"])
    linked = observed["all_pair_observations"]
    by_date = {(r["area"], *r["dates"]): r for r in linked}
    disjoint = [by_date[tuple(key)] for key in observed["disjoint_source_keys"]]
    area.recompare(intervals.averages(linked), observed["all_calendar_adjacent_pairs"])
    area.recompare(intervals.averages(disjoint), observed["disjoint_pairs"])
    calibrated = json.loads(paired.OUT.read_bytes())
    verify_source(area.LOCK, calibrated["source_of_frozen_data"])
    filtered = [r for r in calibrated["intervals"] if r["status"] == "ok"]
    if [(r["area"], *r["dates"]) for r in filtered] != [tuple(r) for r in observed["disjoint_source_keys"]]:
        raise ValueError("Temporal calibration switched its registered paired observations")
    scores = {method: {metric: fmean(r["scores"][method][metric] for r in filtered)
                       for metric in ("mae", "direction_disagreement_fraction")} for method in paired.METHODS}
    area.recompare(scores, calibrated["average_by_temporal_interval"])
    return {"recomputed_disjoint_nirv_intervals": len(disjoint),
            "recomputed_temporal_support_cells": sum(r["matched_cells"] for r in filtered)}


def new_independent_panel():
    if not prospective.LOCK.is_file():
        return {}
    frozen = json.loads(prospective.LOCK.read_bytes())
    for category in ("script_and_protocol_sha256", "source_metadata_sha256"):
        for name, digest in frozen[category].items():
            verify_source(ROOT / name, digest)
    verification = {"new_panel_signed_dates": sum(len(v) for v in frozen["sites"].values())}
    if not prospective.OUT.is_file():
        return verification
    baseline = json.loads(prospective.OUT.read_bytes())
    verify_source(prospective.LOCK, baseline["freeze_sha256"])
    high = [r for r in baseline["dates"]
            if r.get("input_support_indicator", 0.) > frozen["threshold_before_opening_receiver_labels"]]
    area.recompare(baseline["all"], prospective.brightness_summary(baseline["dates"], frozen))
    area.recompare(baseline["high_discrepancy"], prospective.brightness_summary(high, frozen))
    area.recompare(baseline["high_dates"], [[r["area"], r["day"]] for r in high])
    if operator.OUT.is_file():
        replicated = json.loads(operator.OUT.read_bytes())
        area.recompare(operator.compute(), replicated)
        verification["matched_operator_dates_recomputed"] = replicated["summary"]["n_dates"]
    if independent_products.OUT.is_file():
        products = json.loads(independent_products.OUT.read_bytes())
        verify_source(prospective.LOCK, products["freeze_sha256"])
        verification["new_panel_measured_30m_map_pixel_dates"] = sum(product_measure(r) for r in products["rows"])
    return verification | {"new_panel_dates_in_paired_statistics": baseline["all"]["summary"]["n_dates"],
                           "new_panel_high_discrepancy_dates": len(high),
                           "new_panel_checks_reproduced": baseline["all"]["checks"]}


def temporal_product_verification():
    if not time_products.OUTPUT.is_file():
        return {}
    recorded = json.loads(time_products.OUTPUT.read_bytes())
    table, paired_stats = time_products.paired_statistics()
    area.recompare(table, recorded["interval_score_table"])
    area.recompare(paired_stats, recorded["paired_all_disjoint_regions"])
    errors = json.loads(headroom.OUT.read_bytes())
    for interval in errors["chronological_intervals"]:
        for v in interval["estimates"].values():
            remainder = (v["endpoint_squared_error_sum"] - v["removed_by_cross_epoch_residual_covariance"]
                         - v["removed_by_cross_epoch_mean_residual_product"])
            statistics = v["nir_component_mse"] + v["ndvi_component_mse"] + v["nir_ndvi_interaction"]
            np.testing.assert_allclose([remainder, statistics], v["change_mse"], atol=1e-13, rtol=0)
    cells = 0
    for row in recorded["representative_real_change_products"]:
        receipt = row["raster"]
        path = ROOT / receipt["path"]
        verify_source(path, receipt["sha256"])
        with rasterio.open(path) as tree:
            if tuple(tree.res) != (90., 90.) or tree.count != 5:
                raise ValueError("The timed product must be a five-band 90 m real GeoTIFF")
            reference, official, area_value, advanced, improvement = tree.read().astype(float)
        keep = reference != -9999.
        cells += int(keep.sum())
        if keep.sum() != row["90m_cells"]:
            raise ValueError("The timed product lost its common evaluation cells")
        residuals = []
        for field, name in ((official, "official"), (area_value, "area"), (advanced, "area_with_pan_trigger")):
            residual = abs(field[keep] - reference[keep])
            np.testing.assert_allclose(residual.mean(), row["scored_maes"][name], rtol=0, atol=1e-7)
            residuals.append(residual)
        np.testing.assert_allclose(residuals[1]-residuals[2], improvement[keep], rtol=0, atol=1e-7)
    return {"area_temporal_paired_intervals_recomputed": len(table),
            "real_90m_temporal_product_cells_verified": cells,
            "temporal_error_identities_reproduced": len(errors["chronological_intervals"])}


def run():
    sink=StringIO()
    with redirect_stdout(sink):
        registered.run()
    main=json.loads(sink.getvalue())
    print(json.dumps(main|observed()|new_independent_panel()|temporal_application()|temporal_product_verification()),flush=True)


if __name__=="__main__":
    run()
