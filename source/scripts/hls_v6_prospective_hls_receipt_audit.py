"""Verify the complete HLS receipt, preserving read-only exclusions for registered dates."""

import json

import hls_v6_blend_external as route
import hls_v6_prospective_geometry_execution as execution
from hls_v5_products import checksum
from hls_v6_geographic_replay import with_asset_receipts
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v6_pan_source_headers import normalize
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_PROSPECTIVE_GEOMETRY_HLS_AUDIT.json"
IDENTITY = ("landsat", "sentinel", "landsat_platform", "sentinel_platform")


def run():
    with execution.paths():
        plan = route.lock()
    fixed = {(r["area"], r["day"]): r for r in execution.candidates(plan)}
    original = json.loads(execution.HLS.read_bytes())
    if (original["freeze_sha256"] != checksum(execution.LOCK)
            or original["n_frozen_requests"] != len(fixed) or len(original["dates"]) != len(fixed)):
        raise ValueError("The optical acquisition is incomplete or has the wrong registration")
    initial = {(r["area"], r["day"]): r for r in original["dates"]}
    if initial.keys() != fixed.keys():
        raise ValueError("The optical acquisition omitted or substituted a registered date")
    normalized = execution.HLS.with_name(execution.HLS.stem + "_ORIGINAL_HEADERS.json")
    if not normalized.exists():
        normalize(execution.HLS, execution.EXT / "normalized_headers", keep_original=True)
    manifest = json.loads(execution.HLS.read_bytes())
    counts = {a: {"hash_verified_ok": 0, "exact_landsat_grid": 0} for a in plan["sites"]}
    hashes, exclusions = {}, []
    for row in manifest["dates"]:
        key = row["area"], row["day"]
        planned = fixed[key]
        marker = ":".join(key)
        if row["status"] != "ok":
            exclusions.append({k: row[k] for k in ("area", "day", "status", "error_type") if k in row})
            # The previous reader retains only date and status on a read error. Reattach its frozen identity.
            for field in IDENTITY:
                row.setdefault(field, planned[field])
        if any(row[k] != planned[k] for k in IDENTITY):
            raise ValueError(f"Unexpected original acquisition at {marker}")
        if row["status"] != "ok":
            continue
        geometry = execution.verify_landsat_identity(row, planned["landsat_level1_scene"])
        source_hashes = {r["path"]: r["sha256"] for r in with_asset_receipts(row)} | geometry
        for path, digest in source_hashes.items():
            verify_source(ROOT / path, digest)
        hashes[marker] = source_hashes
        counts[key[0]]["hash_verified_ok"] += 1
        counts[key[0]]["exact_landsat_grid"] += 1
    write_json(execution.HLS, manifest)
    write_json(OUT, {"scope": "optical acquisition and header provenance; no product errors calculated",
                     "execution_sha256": checksum(execution.LOCK), "optical_receipt_sha256": checksum(execution.HLS),
                     "original_header_receipt_sha256": checksum(normalized), "regions": counts,
                     "excluded_dates": exclusions, "retained_input_hashes": hashes})
    print(counts, exclusions, flush=True)


if __name__ == "__main__":
    run()
