"""Repair an equivalent zero-false-northing CRS tag in blind southern HLS masks."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyproj import Transformer
import rasterio

import hls_v6_landsat8_collection1_source as source
import hls_v6_prospective_quality as quality
from hls_v5_products import checksum
from hls_v6_external_geometry_recovery import same_projected_mapping, save_like
from hls_v6_inputs import RESULTS, ROOT, write_json
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_LANDSAT8_C1_BLIND_GEOMETRY_RECOVERY.json"
DATA = source.DATA / "verified_equal_georeference"
HEADER_ERROR = "The ancillary raster does not use its nominal MGRS UTM projection"


def recover(row, center):
    before = row["ancillary_qualification"]
    if before.get("detail") != HEADER_ERROR:
        return row
    tile = row["sentinel"].split(".")[2]
    if tile[3] >= "N" or center[1] >= 0.:
        raise ValueError("The saved zero-northing repair only applies to a Southern Hemisphere HLS window")
    canonical = rasterio.crs.CRS.from_epsg(32600 + int(tile[1:3]))
    old = next(r for r in row["layers"] if r["side"] == "s" and r["band"] == "Fmask")
    path = ROOT / old["path"]
    verify_source(path, old["sha256"])
    with rasterio.open(path) as original:
        if original.transform.f >= 0 or original.crs.to_epsg() is not None:
            raise ValueError("The original header does not have the reported negative-northing ambiguity")
        if not same_projected_mapping(original.crs.to_wkt(), canonical.to_wkt()):
            raise ValueError("The candidate EPSG tag changes the physical projection")
        xy = original.transform * (original.width / 2., original.height / 2.)
        coordinates = [Transformer.from_crs(crs, 4326, always_xy=True).transform(*xy) for crs in (original.crs, canonical)]
        np.testing.assert_allclose(coordinates[0], coordinates[1], rtol=0, atol=1e-9)
        if source.GEODESIC.inv(*center, *coordinates[1])[2] > 150.:
            raise ValueError("The physical center of the HLS crop differs from the blind nomination")
        values, profile = original.read(1), original.profile.copy()
        prior_crs = original.crs.to_wkt()
    local = DATA / path.name
    save_like(local, values, profile | {"crs": canonical})
    with rasterio.open(local) as replay:
        np.testing.assert_array_equal(replay.read(1), values)
        if replay.transform != profile["transform"] or replay.crs != canonical:
            raise ValueError("Re-encoding the blind quality TIFF changed its support")
    replacement = old | {"path": local.relative_to(ROOT).as_posix(), "sha256": checksum(local), "bytes": local.stat().st_size,
                         "equivalent_source_header": old, "original_crs_wkt": prior_crs,
                         "unchanged_geographic_crop_center": coordinates[1], "identical_integer_quality_bits": True}
    fixed = row | {"layers": [replacement if r is old else r for r in row["layers"]], "pre_recovery_quality": before}
    status = quality.evaluate_record(fixed)
    if status["status"] == "ok":
        print(fixed["area"], fixed["day"], status["possible_held_quadrants"], status["joint_clear_angle_area_fraction"], flush=True)
    return fixed | {"ancillary_qualification": status}


def run():
    start = json.loads(source.OUT.read_bytes())
    DATA.mkdir(exist_ok=True)
    rows = [recover(row, start["centers"][row["area"]]) for row in start["records"]]
    with patch.object(quality.recent, "AREAS", start["centers"]):
        outcome = quality.summarize(rows)
    write_json(OUT, {"scope": "blind official quality windows with mathematically equivalent Southern Hemisphere projection metadata",
                     "original_qualification_sha256": checksum(source.OUT), "script_sha256": checksum(Path(__file__)),
                     "n_reencoded_without_moving_values": sum("pre_recovery_quality" in r for r in rows),
                     "target_red_or_nir_values_opened": 0, "centers": start["centers"], "areas": outcome, "records": rows})
    print({area: row["dates_passing_necessary_masks_and_angles"] for area, row in outcome.items()}, flush=True)


if __name__ == "__main__":
    run()
