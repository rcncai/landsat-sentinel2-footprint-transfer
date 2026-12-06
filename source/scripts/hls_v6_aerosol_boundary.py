"""Test whether medium-aerosol QA boundaries carry an extra visible-band step."""

import json

import numpy as np
import pandas as pd

from hls_v6_inputs import RESULTS, write_json
from hls_v6_multiband import core_support, read_native


CONTEXT = {"s": (("B06", .015), ("B07", .015), ("B8A", .015), ("B11", .025)),
           "l": (("B05", .015), ("B06", .025), ("B07", .025))}
VISIBLE = ("B01", "B02", "B03", "B04")


def scene_arrays():
    for phase in ("original", "expanded"):
        manifest = json.loads((RESULTS / f"{phase}_native_manifest.json").read_bytes())
        if len(manifest["pairs"]) != sum(map(len, manifest["selection"].values())):
            raise ValueError(f"Incomplete native HLS input at {phase}")
        for p in manifest["pairs"]:
            a, _, missing = read_native(p)
            if not missing:
                yield p, a


def steps(a, support, side, mode):
    """Return oriented same-scene adjacent pairs with matching longwave structure."""
    own, other = (a[t, "Fmask"] >> 6 for t in (side, "l" if side=="s" else "s"))
    paired = []
    for before, after in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        finite = support[before] & support[after]
        for band, tolerance in CONTEXT[side]:
            v = a[side, band]
            finite &= np.isfinite(v[before]) & np.isfinite(v[after]) & (abs(v[before]-v[after]) <= tolerance)
        for band in ("SZA", "VZA"):
            v = a[side, band]
            finite &= abs(v[before]-v[after]) <= .12
        direction = np.where(own[before] == 2, -1, 1)
        if mode == "medium_edge":
            finite &= ((own[before] == 2) != (own[after] == 2))
        elif mode == "same_low_negative_control":
            finite &= (own[before] == 1) & (own[after] == 1)
        else:
            raise ValueError("Unrecognized aerosol transition mode")
        finite &= (other[before] == 1) & (other[after] == 1)
        v = {f"{t}_{band}": direction*(a[t, band][after]-a[t, band][before])
             for t in ("l", "s") for band in VISIBLE}
        finite &= np.logical_and.reduce([np.isfinite(k) for k in v.values()])
        rr, cc = np.where(finite)
        paired.append(pd.DataFrame({"row": rr, "col": cc, **{key: val[finite] for key, val in v.items()}}))
    return pd.concat(paired, ignore_index=True)


def row_summary(p, m, side, mode):
    other = "l" if side=="s" else "s"
    b = {
        band: {"coded_sensor_median_step": float(m[f"{side}_{band}"].median()),
               "other_sensor_median_step": float(m[f"{other}_{band}"].median()),
               "difference_in_steps_median": float((m[f"{side}_{band}"]-m[f"{other}_{band}"]).median())}
        for band in VISIBLE
    }
    return {"area": p["area"], "date": p["day"], "changed_flag_sensor": side, "mode": mode,
            "adjacent_pairs": len(m), "spatial_32px_blocks": int(m.assign(r=m.row//32, c=m.col//32)[["r","c"]].drop_duplicates().shape[0]),
            "bands": b}


def main():
    reports, blocks = [], []
    for pair, source in scene_arrays():
        support, _, _ = core_support(source)
        if support.sum() < 100:
            continue
        for side in ("s", "l"):
            for mode in ("medium_edge", "same_low_negative_control"):
                here = steps(source, support, side, mode)
                if len(here) < 10:
                    continue
                report = row_summary(pair, here, side, mode)
                reports.append(report)
                if mode == "medium_edge":
                    print(report["area"], report["date"], side, len(here),
                          f'R step={report["bands"]["B04"]["difference_in_steps_median"]:+.5f}',
                          f'blue step={report["bands"]["B02"]["difference_in_steps_median"]:+.5f}')
                for (row, col), subset in here.groupby([here.row//32, here.col//32]):
                    if len(subset) >= 6:
                        feat = row_summary(pair, subset, side, mode)
                        b = feat.pop("bands")
                        blocks.append(feat | {"row": int(row), "col": int(col),
                                             **{band: b[band]["difference_in_steps_median"] for band in VISIBLE}})
    write_json(RESULTS / "aerosol_edge_controlled_checks.json",
               {"applies_to": "real paired scenes, same pixel grid; L30 helps diagnose only", "date_reports": reports})
    pd.DataFrame(blocks).to_csv(RESULTS / "aerosol_edge_spatial_blocks.csv", index=False, float_format="%.10g", lineterminator="\n")


if __name__ == "__main__":
    main()
