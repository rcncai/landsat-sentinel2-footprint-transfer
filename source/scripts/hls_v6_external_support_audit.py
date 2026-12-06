"""Attribute frozen external exclusions to observable quality and geometry tests."""

import json

import numpy as np

from hls_v5_bandpass import ndvi
from hls_v6_atmosphere import CODES, prepared_alternative
from hls_v6_inputs import RESULTS, write_json
from hls_v6_native_external import RECEIPTS, locked


def audit(receipt):
    a, raw, _, common, _, _, _ = prepared_alternative(receipt["alternate"], receipt)
    q = {side: a[side, "Fmask"] for side in "sl"}
    sza = {side: a[side, "SZA"] for side in "sl"}
    vza = {side: a[side, "VZA"] for side in "sl"}
    vi = ndvi(a["s", "B04"], a["s", "B8A"])
    masks = {
        "s30_radiometric_data": np.isfinite(a["s", "B04"]),
        "l30_radiometric_data": np.isfinite(a["l", "B04"]),
        "s30_fmask_clear": ((q["s"] & 63) == 0) & ((q["s"] >> 6) <= 2),
        "l30_fmask_clear": ((q["l"] & 63) == 0) & ((q["l"] >> 6) <= 2),
        "s30_view_zenith_at_most_12": vza["s"] <= 12,
        "l30_view_zenith_at_most_12": vza["l"] <= 12,
        "view_zenith_difference_at_most_6": abs(vza["s"] - vza["l"]) <= 6,
        "solar_zenith_difference_at_most_6": abs(sza["s"] - sza["l"]) <= 6,
        "core_reflectance_bounds": np.logical_and.reduce([
            np.isfinite(a[k]) & (a[k] > 0) & (a[k] <= 1)
            for k in (("s", "B03"), ("s", "B04"), ("s", "B8A"), ("l", "B04"), ("l", "B05"))
        ]),
        "s30_ndvi_in_frozen_range": (vi >= .45) & (vi <= .90),
        "sen2cor_clear_scl": raw["SCL"] >= .9999,
        "sen2cor_available_auxiliaries": np.logical_and.reduce([np.isfinite(raw[b]) for b in CODES]),
    }
    condition_in_order = {}
    remaining = np.ones_like(common)
    for name, condition in masks.items():
        remaining &= condition
        condition_in_order[name] = int(remaining.sum())
    if not np.array_equal(remaining, common):
        raise ValueError("Support count does not reproduce the frozen joint mask")
    observed_geometry = {f"{side}_{quantity}_median": float(np.nanmedian(values[side]))
                         if np.isfinite(values[side]).any() else None
                         for side in "sl" for quantity, values in (("sza", sza), ("vza", vza))}
    return {
        "area": receipt["area"], "day": receipt["day"], "total_pixels": common.size,
        "independent_masks": {name: int(mask.sum()) for name, mask in masks.items()},
        "successive_masks": condition_in_order, "joint_core_support": int(common.sum()),
        "observed_geometry_degrees": observed_geometry,
    }


def main():
    locked(False)
    manifest = json.loads(RECEIPTS.read_bytes())
    dates = [audit(r) for r in manifest["dates"] if r["status"] == "ok"]
    write_json(RESULTS / "NATIVE_EXTERNAL_SUPPORT_ATTRIBUTION.json", {
        "freeze_sha256": manifest["freeze_sha256"], "cases": dates,
    })
    for row in dates:
        count = row["independent_masks"]
        angles = row["observed_geometry_degrees"]
        print(row["area"], row["day"], row["joint_core_support"],
              "joint-view", count["view_zenith_difference_at_most_6"],
              "joint-solar", count["solar_zenith_difference_at_most_6"],
              "clear-S/L", count["s30_fmask_clear"], count["l30_fmask_clear"], angles, flush=True)


if __name__ == "__main__":
    main()
