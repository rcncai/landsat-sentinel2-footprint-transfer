"""Prepare blind C1 PAN reflectance on the real C2 grid using measured blue-band offsets."""

import json
from math import radians, sin
from pathlib import Path

from affine import Affine
import numpy as np
import rasterio
from rasterio.enums import Resampling

import hls_v6_landsat8_c1_frozen_sources as cohort
import hls_v6_landsat8_c1_native_ties_recovery as recovery
from hls_v5_products import checksum
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from hls_v6_pan_registration_probe import hp
from hls_v6_pareto_case import asset, write_raster
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


DATA = R6 / "landsat8_c1_c2_aligned_pan"
OUT = RESULTS / "PAN_AREA_LANDSAT8_C1_ALIGNED_PAN_INPUTS.json"
BAD_LANDSAT_QUALITY = 0b10111111


def converted_pan(record):
    scene = record["original_c1_mtl"]
    verify_source(ROOT / scene["path"], scene["sha256"])
    fields = {}
    for line in (ROOT / scene["path"]).read_text(encoding="ascii").splitlines():
        name, sep, value = line.partition("=")
        if sep:
            fields[name.strip()] = value.strip().strip('"')
    relevant = record["original_c1_rasters"]["B8"]
    verify_source(ROOT / relevant["path"], relevant["sha256"])
    with rasterio.open(ROOT / relevant["path"]) as raw:
        dn = raw.read(1).astype(np.float64)
        grid = raw.shape, raw.transform, raw.crs
    factor = float(fields["REFLECTANCE_MULT_BAND_8"])
    intercept = float(fields["REFLECTANCE_ADD_BAND_8"])
    return np.where(dn > 0., (dn * factor + intercept) / sin(radians(float(fields["SUN_ELEVATION"]))), np.nan), grid


def verification(reference, baseline, aligned, quality):
    common = quality & np.isfinite(reference + baseline + aligned) & (reference > 0.) & (aligned > 0.) & (baseline > 0.)
    ref, old, new = (hp(np.where(common, part, np.nan)) for part in (reference, baseline, aligned))
    common &= np.isfinite(ref + old + new)
    if common.sum() < 500:
        raise ValueError("Insufficient independent green support to verify the new PAN grid")
    return {"n_common_native_30m_green_pixels": int(common.sum()),
            "pan_and_independent_green_highpass_correlation_before_after":
                [float(np.corrcoef(ref[common], image[common])[0, 1]) for image in (old, new)]}


def prepare(record):
    area, day = record["area"], record["day"]
    original, source = converted_pan(record)
    qa, destination = asset(record["original_c2_rasters"], "l", "qa_pixel")
    green, green_grid = asset(record["original_c2_rasters"], "l", "green")
    if destination != green_grid or destination[1].a != 30 or destination[1].e != -30:
        raise ValueError("The reference green band is off the original C2 30 m grid")
    good = np.isfinite(qa) & ((np.nan_to_num(qa, nan=255.).astype(np.uint16) & BAD_LANDSAT_QUALITY) == 0)
    shape, frame, crs = destination
    fine = (2 * shape[0], 2 * shape[1]), frame * Affine.scale(.5, .5), crs
    displacement = np.mean([r["shift_c1_to_c2_row_col_metres"] for r in record["opposite_half_spectral_cross_checks"]], axis=0)
    dy, dx = displacement
    # An output pixel reads the original C1 image at its C2 position minus the measured displacement.
    translated = Affine.translation(-float(dx), float(dy)) * fine[1]
    native = remap(original, *source[1:], *fine, Resampling.bilinear)
    actual = remap(original, *source[1:], fine[0], translated, crs, Resampling.bilinear)
    fixed = np.repeat(np.repeat(good, 2, axis=0), 2, axis=1)
    valid = fixed & np.isfinite(actual) & (actual > 0.)
    pan_file = DATA / f"{area}_{day}_c1_to_c2_grid_pan.tif"
    mask_file = DATA / f"{area}_{day}_c1_to_c2_grid_mask.tif"
    pan = write_raster(pan_file, fine, np.where(valid, actual * 10000., -9999.)[None],
                       ("Landsat 8 archived C1 PAN TOA x10000 on the measured C2-equivalent grid",))
    mask = write_raster(mask_file, fine, (~valid).astype(np.int16)[None], ("Original C2 QA and valid recorded C1 PAN, 0 clear",), dtype="int16")
    lat = json.loads((ROOT / record["c2_catalogue"]["path"]).read_bytes())
    units = lat["assets"]["green"]["raster:bands"][0]
    reference = green * units["scale"] + units["offset"]
    unaligned30, transfer30 = [remap(field, *fine[1:], *destination, Resampling.average) for field in (native, actual)]
    proof = verification(reference, unaligned30, transfer30, good)
    return {"area": area, "day": day, "p_bands": pan, "p_mask": mask,
            "n_valid_pan_15m": int(valid.sum()), "c1_to_c2_average_blind_displacement_row_col_m": displacement.tolist(),
            "pan_crs_wkt": fine[2].to_wkt(), "pan_transform": list(fine[1])[:6],
            "native_c2_transform": list(frame)[:6], "independent_green_verification": proof}


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    plan = json.loads(cohort.PLAN.read_bytes())
    for name, digest in plan["source_receipts_sha256"].items():
        verify_source(ROOT / name, digest)
    details = {(r["area"], r["day"]): r for r in json.loads(recovery.OUT.read_bytes())["dates"]}
    DATA.mkdir(exist_ok=True)
    rows = [prepare(details[area, row["day"]]) for area, scenes in plan["sites"].items() for row in scenes]
    write_json(OUT, {"scope": "actual C1 PAN aligned using C2 blue from each cross-fit half and original C2 quality",
                     "source_plan_sha256": checksum(cohort.PLAN), "source_alignment_sha256": checksum(recovery.OUT),
                     "script_sha256": checksum(Path(__file__)), "target_reflectance_pixels_opened": 0, "dates": rows})
    for row in rows:
        print(row["area"], row["day"], row["n_valid_pan_15m"], row["independent_green_verification"], flush=True)


if __name__ == "__main__":
    run()
