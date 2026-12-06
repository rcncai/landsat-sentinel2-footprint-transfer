"""Capture exact full native inputs for the paired panchromatic HLS dates."""

import argparse
from contextlib import contextmanager
import json

import hls_v6_native_external as original
from hls_v5_products import checksum
from hls_v6_inputs import R6, RESULTS, ROOT, timestamp_id, write_json
from hls_v6_pan_hls_transfer_probe import AREA, CATALOG
from hls_v6_pan_registration_probe import EXPANDED_RECEIPTS, RECEIPTS as PAN_RECEIPTS
from hls_v6_transfer_acquisition_recovery import metadata_offset


NATIVE = R6 / "pan_hls_native_development"
TRIAL = RESULTS / "PAN_NATIVE_DEVELOPMENT_INPUT_LOCK.json"
RECEIPT = RESULTS / "PAN_NATIVE_DEVELOPMENT_RECEIPTS.json"
TRIAL_FULL = RESULTS / "PAN_NATIVE_DEVELOPMENT_FULL_INPUT_LOCK.json"
RECEIPT_FULL = RESULTS / "PAN_NATIVE_DEVELOPMENT_FULL_RECEIPTS.json"


def fixed_development(full=False):
    lock = TRIAL_FULL if full else TRIAL
    archive = EXPANDED_RECEIPTS if full else PAN_RECEIPTS
    if lock.is_file():
        return json.loads(lock.read_bytes())
    observed = json.loads(archive.read_bytes())
    catalog = {x["id"]: x for x in json.loads(CATALOG.read_bytes())["records"]}
    rows = []
    for d, r in sorted(observed["paired_hls"].items()):
        l, s = catalog[r["l"]], catalog[r["s"]]
        rows.append({"area": AREA, "day": d, "nominated_gap_minutes": r["reported_catalogue_gap_minutes"],
                     "landsat": l["id"], "sentinel": s["id"], "landsat_platform": l["properties"]["platform"],
                     "sentinel_platform": s["properties"]["platform"],
                     "true_granule_gap_minutes": abs((timestamp_id(l) - timestamp_id(s)).total_seconds())/60})
    result = {"scope": "development; no new date-selection based on pixel outcomes",
              "operation": original.CANDIDATE, "sites": {AREA: rows}, "center": observed["catalog_point"],
              "source_metadata_sha256": {CATALOG.relative_to(ROOT).as_posix(): checksum(CATALOG)},
              "script_and_protocol_sha256": {archive.relative_to(ROOT).as_posix(): checksum(archive)}}
    write_json(lock, result)
    return result


@contextmanager
def configuration(p, full=False):
    local = {"EXTERNAL_AREAS": (AREA,), "AREAS": {AREA: p["center"]}, "FROZEN": TRIAL_FULL if full else TRIAL,
             "RECEIPTS": RECEIPT_FULL if full else RECEIPT, "HLS_WINDOWS": NATIVE/"hls",
             "SEN2COR_WINDOWS": NATIVE/"sen2cor", "SPATIAL_WINDOWS": NATIVE/"spatial", "quantification": metadata_offset}
    old = {key: getattr(original, key) for key in local}
    for key, value in local.items():
        setattr(original, key, value)
    try:
        yield
    finally:
        for key, value in old.items():
            setattr(original, key, value)


def collect(full=False):
    settings = fixed_development(full)
    with configuration(settings, full):
        original.collect()


if __name__ == "__main__":
    CLI = argparse.ArgumentParser(description=__doc__)
    CLI.add_argument("--all-dates", action="store_true")
    collect(CLI.parse_args().all_dates)
