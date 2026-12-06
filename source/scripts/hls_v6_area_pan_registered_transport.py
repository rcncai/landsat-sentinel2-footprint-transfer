"""Recover only previously registered HLS source identities after transport errors."""

from concurrent.futures import ThreadPoolExecutor
import json

from requests import RequestException

import hls_v6_area_external as area
import hls_v6_area_pan_registered as panel
import hls_v6_blend_external as route
from hls_v5_products import checksum
from hls_v6_inputs import write_json


def original_source(geometry, row, coords):
    for _ in range(3):
        try:
            return geometry.exact_usgs_geometry(row, coords)
        except RequestException as exc:
            last_type = type(exc).__name__
    return {"prefix": row["area"] + "_" + row["day"], "status": "transport_exhausted", "error_type": last_type}


def run():
    with panel.settings(), area.alternate_paths(), route.settings():
        reader = route.hls_transfer
        fixed = reader.locked()
        source = json.loads(panel.HLS.read_bytes())
        if source["freeze_sha256"] != checksum(panel.LOCK) or len(source["dates"]) != sum(map(len, fixed["sites"].values())):
            raise ValueError("The completed first collection must match every frozen date")
        failed = [r for r in source["dates"] if r["status"] == "read_error"]
        with reader.reader_settings(fixed):
            with ThreadPoolExecutor(max_workers=3) as pool:
                outcomes = list(pool.map(lambda r: original_source(reader.repair, r, fixed["centers"][r["area"]]), failed))
            write_json(panel.RECOVERY, {"freeze_sha256": checksum(panel.LOCK), "source_checks": outcomes})
            if any(r["status"] == "verified_exact_source_scene" for r in outcomes):
                reader.native.collect()
            reader.normalize(panel.HLS, panel.DATA / "normalized_headers", keep_original=True)
    print([(r["prefix"], r["status"]) for r in outcomes], flush=True)


if __name__ == "__main__":
    run()
