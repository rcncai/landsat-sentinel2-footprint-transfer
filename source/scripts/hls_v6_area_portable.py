"""Replay the frozen area-integrated HLS archive from independent native sources."""

import json

import pandas as pd

import hls_v6_area_external as study
import hls_v6_area_overlap_audit as overlap
import hls_v6_blend_external as route
from hls_v6_blend_portable import representative_dates, verified_map, verify_independent_means, verify_native_product
from hls_v6_geographic_replay import with_asset_receipts
from hls_v6_inputs import ROOT
from scientific_replay import verify_source


def run():
    with study.alternate_paths():
        frozen, optical, alignment = route.cases()
    source = json.loads(study.OUT.read_bytes())
    issued = json.loads(study.REPLAY.read_bytes())
    witnesses = json.loads(overlap.OUT.read_bytes())["raw_source_geometry_witnesses"]
    verify_source(study.LOCK, source["freeze_sha256"])
    representative = representative_dates(source)
    reference = pd.read_csv(study.REFERENCE)
    count = {"independent_representatives":0, "verified_native_source_hashes":0,
             "scored_product_pixel_dates":0, "native_footprints_recombined_from_emitted_geotiff":0,
             "maximum_native_mean_error_in_emitted_geotiff":0.}
    for region, row in representative.items():
        key = row["site"], row["day"]
        tag = ":".join(key)
        case = optical[key]
        pan = alignment["source_crops"][tag]
        green = alignment["green"][tag]
        for receipt in (*with_asset_receipts(case), *pan.values(), green):
            verify_source(ROOT/receipt["path"], receipt["sha256"])
            count["verified_native_source_hashes"] += 1
        study.recompare(witnesses[region]["compared"], overlap.numerical_witness(case))
        directions = route.original_displacement(case, green, pan)
        study.recompare(directions, alignment["measured"][tag])
        recovered = study.evaluate(case, directions, reference, row)
        study.recompare(recovered, {key:value for key,value in row.items() if key in recovered})
        product = issued["sample_products"][region]
        count["scored_product_pixel_dates"] += verified_map(row, product["geotiff"], study.CANDIDATE)
        native = product["native_support"]
        footprints, error = verify_native_product(case, native["native_conserved_product"], native)
        count["native_footprints_recombined_from_emitted_geotiff"] += footprints
        count["maximum_native_mean_error_in_emitted_geotiff"] = max(count["maximum_native_mean_error_in_emitted_geotiff"], error)
        count["independent_representatives"] += 1
    verify_independent_means(source)
    checked = study.summarize(source["all_frozen_dates"], frozen)
    study.recompare(checked, {k:source[k] for k in checked})
    count["dates_in_paired_statistics"] = checked["summary"]["n_dates"]
    count["verified_checks"] = checked["checks"]
    count["verified_rectangular_overlap_witnesses"] = len(witnesses)
    print(json.dumps(count), flush=True)


if __name__=="__main__":
    run()

