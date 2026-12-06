"""Resume native companion ingestion from the immutable mosaic-footprint audit."""

import json
from unittest.mock import patch

import hls_v6_area_native_fresh_execution as fresh
import hls_v6_area_native_mosaic_source_audit as audited
from hls_v5_products import checksum
from hls_v6_inputs import ROOT
from scientific_replay import verify_source


def run():
    proof = json.loads(audited.OUT.read_bytes())
    verify_source(fresh.PLAN, proof["freeze_sha256"])
    verify_source(audited.PRIOR, proof["original_optical_manifest_sha256"])
    rows = {(r["area"], r["day"]): r for r in proof["mosaic_sources"]}
    original_verify = fresh.optical.verify_landsat_identity
    original_lock = fresh.optical.route.lock

    def verify(case, expected):
        record = rows.get((case["area"], case["day"]))
        if record is None:
            return original_verify(case, expected)
        if expected != record["original_nearest_timestamp_l1_scene"] or case["wrs"]["landsat_c2"] != record["local_grid_product"]:
            raise ValueError("The registered WRS scene or its local footprint evidence changed")
        for name, digest in record["source_file_hashes"].items():
            verify_source(ROOT/name, digest)
        return record["source_file_hashes"]

    def fixed():
        # Here the scientific scene plan and native execution lock are the same file.
        return original_lock() | {"fixed_scene_plan_sha256": checksum(fresh.PLAN)}

    with fresh.paths():
        hls = json.loads(fresh.shared.audit.OUT.read_bytes())
        verify_source(fresh.optical.HLS, hls["optical_receipt_sha256"])
        with patch.object(fresh.optical, "verify_landsat_identity", verify), patch.object(fresh.optical.route, "lock", fixed):
            fresh.shared.acquisition.run()


if __name__ == "__main__":
    run()
