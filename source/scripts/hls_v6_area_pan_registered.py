"""Register and score independent HLS scenes for the PAN brightness increment."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from pyproj import Transformer

import hls_v6_area_external as area
import hls_v6_area_pan_common_gain as common
import hls_v6_area_pan_panel as panel
import hls_v6_area_pan_scope as scope
import hls_v6_area_pan_sparse as pan
import hls_v6_blend_external as route
import hls_v6_paired_native_statistics as stats
import hls_v6_pareto_statistics as rules
from hls_v5_products import checksum
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from hls_v6_pareto_case import NIRV_STATISTIC
from scientific_replay import verify_source


LOCK = RESULTS / "PAN_AREA_BRIGHTNESS_EXTERNAL_FREEZE.json"
PROTOCOL = RESULTS / "PAN_AREA_BRIGHTNESS_EXTERNAL_PROTOCOL.md"
HLS = RESULTS / "PAN_AREA_BRIGHTNESS_EXTERNAL_HLS.json"
PAN = RESULTS / "PAN_AREA_BRIGHTNESS_EXTERNAL_PAN.json"
ALIGN = RESULTS / "PAN_AREA_BRIGHTNESS_EXTERNAL_ALIGNMENT.json"
RECOVERY = RESULTS / "PAN_AREA_BRIGHTNESS_EXTERNAL_RECOVERY.json"
OUT = RESULTS / "PAN_AREA_BRIGHTNESS_EXTERNAL_RESULTS.json"
DATA = R6 / "pan_brightness_external"


def settings():
    return patch.multiple(area, LOCK=LOCK, PROTOCOL=PROTOCOL, HLS=HLS, PAN=PAN, ALIGN=ALIGN, REPAIR=RECOVERY,
                          OUT=OUT, EXT=DATA)


def freeze():
    if LOCK.exists() or DATA.exists():
        raise FileExistsError("An existing independent freeze and its source directory are preserved")
    feasibility = json.loads(panel.OUT.read_bytes())
    novel_angles, manitoba_angles = (
        json.loads(p.read_bytes()) for p in (panel.ANGLES, RESULTS / "PAN_AREA_FUTURE_ANGLE_SCREEN.json")
    )
    exact_pan = [json.loads(p.read_bytes()) for p in (panel.PAN_PROVIDER, RESULTS / "PAN_AREA_ESRI_CATALOGUE.json")]
    old = json.loads(area.LOCK.read_bytes())
    chosen = sorted(feasibility["exact_tier1_pan_source_counts"],
                    key=lambda a: (-feasibility["exact_tier1_pan_source_counts"][a], a))[:2]
    centers = novel_angles["centers"] | manitoba_angles["centers"]
    centers = {a: centers[a] for a in chosen}
    distance = {a: min(route.GEODESIC.inv(*xy, *other)[2] / 1000 for other in panel.known_centers().values())
                for a, xy in centers.items()}
    between = route.GEODESIC.inv(*centers[chosen[0]], *centers[chosen[1]])[2] / 1000
    if min(distance.values()) < 150 or between < 500:
        raise ValueError("Insufficient geographical separation of independent sites")
    screened = {(a, row["day"]): row for manifest in (novel_angles, manitoba_angles)
                for a, rows in manifest["qualified_without_pan_pixels"].items() if a in chosen for row in rows}
    selected = {a: [] for a in chosen}
    for archive in exact_pan:
        for source in archive["dates"]:
            a, day = source["area"], source["day"]
            if a not in selected or day not in feasibility["exact_tier1_pan_source_dates"][a]:
                continue
            s = screened[a, day]
            epsg = 32600 + int(s["landsat"].split(".")[2][1:3])
            x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(*centers[a])
            x, y = round(x / 15) * 15, round(y / 15) * 15
            if (s["landsat"], s["sentinel"]) != (source["hls_l30"], source["hls_s30"]):
                raise ValueError("A public PAN source differs from its nominated HLS pair")
            selected[a].append(s | {"pan_record": source["pan_record"], "pan_epsg": epsg,
                                     "pan_bbox": [x-4950, y-4950, x+4950, y+4950]})
    if any(len(v) != feasibility["exact_tier1_pan_source_counts"][k] for k, v in selected.items()):
        raise ValueError("The freeze omitted a fully metadata-eligible date")
    pinned = (Path(__file__), PROTOCOL, area.LOCK, panel.ANGLES, panel.PAN_IDENTITY, panel.PAN_PROVIDER, panel.OUT,
              scope.OUT, common.OUT, ROOT / "scripts" / "hls_v6_area_pan_common_gain.py",
              ROOT / "scripts" / "hls_v6_area_radiometric_headroom.py",
              ROOT / "scripts" / "hls_v6_area_pan_radiometry.py", ROOT / "scripts" / "hls_v6_area_pan_sparse.py",
              ROOT / "scripts" / "hls_v6_area_pan_scope.py", ROOT / "scripts" / "hls_v6_area_pan_panel.py")
    pinned = tuple(p if p.exists() else ROOT / "scripts" / "hls_v6_area_radiometric_headroom.py" for p in pinned)
    script_hashes = old["script_and_protocol_sha256"] | {p.relative_to(ROOT).as_posix(): checksum(p) for p in pinned}
    metadata = novel_angles["hls_sources"] | manitoba_angles["hls_sources"]
    metadata = {p: digest for p, digest in metadata.items() if any(p.endswith(f"_{a}.json") for a in chosen)}
    extra = (pan.AVERAGE, *pan.CANDIDATES, *[k for k in common.CANDIDATES if k != common.RAW])
    controls = sorted(set(old["same_information_controls"]) | {area.CANDIDATE, *extra})
    record = {k: old[k] for k in ("min_dates_per_region", "desired_dates_per_region", "donor_budget",
                                  "ndvi_gain_over_official", "ndvi_noninferiority_margin", "nir_date_win_fraction",
                                  "pan_source", "pan_interpolation", "earlier_same_information_controls")}
    record.update({"sites": selected, "centers": centers, "script_and_protocol_sha256": script_hashes,
                   "source_metadata_sha256": metadata, "same_information_controls": old["same_information_controls"],
                   "brightness_controls": controls, "operation": area.CANDIDATE, "brightness_candidate": common.RAW,
                   "threshold_before_opening_receiver_labels": scope.HLS_DIFFERENCE_NOMINAL,
                   "nearest_previous_window_km": distance, "between_regions_km": between,
                   "no_new_optical_values_read_at_freeze": True, "time_utc": datetime.now(timezone.utc).isoformat()})
    for category in ("script_and_protocol_sha256", "source_metadata_sha256"):
        for filename, digest in record[category].items():
            verify_source(ROOT / filename, digest)
    write_json(LOCK, record)
    print(checksum(LOCK), {a: len(v) for a, v in selected.items()}, distance, flush=True)


def brightness_summary(rows, fixed):
    dates = rules.table(rows)
    with patch.multiple(stats, CANDIDATE=common.RAW, METRICS=stats.METRICS + (NIRV_STATISTIC,)):
        total = stats.robust_summary(dates)
    names = ("red_mae", "nir_mae", "ndvi_mae", NIRV_STATISTIC)
    checks = {"min_independent_dates": all(sum(r["area"] == a for r in dates) >= fixed["min_dates_per_region"]
                                            for a in fixed["sites"])}
    if not dates:
        return {"checks": checks, "summary": total}
    means = total["mean_date_scores"]
    strongest = {m: min(fixed["brightness_controls"], key=lambda k: means[k][m]) for m in names}
    effects = total["contrasts_to_primary_method"]

    def positive(effect):
        return set(effect["average_by_area"]) == set(fixed["sites"]) and (
            min(effect["average_by_area"].values()) > 0 and rules.supported_gain(effect)
        )

    checks["red_gain_against_strongest"] = positive(effects[strongest["red_mae"]]["red_mae"])
    nir = effects[strongest["nir_mae"]]["nir_mae"]
    checks["nir_gain_against_strongest"] = positive(nir) and nir["n_dates_won"] >= fixed["nir_date_win_fraction"] * len(dates)
    checks["nirv_gain_against_strongest"] = positive(effects[strongest[NIRV_STATISTIC]][NIRV_STATISTIC])
    margin = -fixed["ndvi_noninferiority_margin"]
    ndvi = effects[strongest["ndvi_mae"]]["ndvi_mae"]
    checks["ndvi_noninferiority"] = (set(ndvi["average_by_area"]) == set(fixed["sites"])
                                      and min(ndvi["average_by_area"].values()) > margin
                                      and rules.supported_gain(ndvi, margin))
    current = effects["official"]["ndvi_mae"]
    checks["official_ndvi_gain"] = current["gain_over_control"] >= fixed["ndvi_gain_over_official"] and positive(current)
    return {"checks": checks, "strongest_per_metric": strongest, "summary": total}


def score():
    with settings(), area.alternate_paths():
        fixed, inputs, geo = route.cases()
    spectral = pd.read_csv(route.REFERENCE)
    rows = []
    for (a, day), case in inputs.items():
        tag = f"{a}:{day}"
        identity = {"area": a, "site": a, "day": day}
        if tag not in geo["measured"]:
            rows.append(identity | {"exclusion": geo["missing"].get(tag, case["status"]), "overlap_folds": []})
            continue
        setup = {"directions": geo["measured"][tag], "pan": geo["source_crops"][tag], "green": geo["green"][tag]}
        row = area.evaluate(case, setup["directions"], spectral, identity)
        row.update({k: case[k] for k in ("landsat", "sentinel", "landsat_platform", "sentinel_platform")})
        if row["overlap_folds"]:
            probe = scope.replay_scene(case, row, setup, False)
            result = pan.inspect(case, row, setup["directions"], setup["pan"], setup["green"],
                                 additional_predictions=common.extend)
            row["input_support_indicator"] = probe["relative_discrepancy_scope_indicator"]
            row["input_support_by_quadrant"] = probe["input_only_receiver_support_by_quadrant"]
            for old, new in zip(row["overlap_folds"], result["overlap_folds"], strict=True):
                if (old["quadrant"], old["n"]) != (new["quadrant"], new["n"]):
                    raise ValueError("An improved product switched the registered evaluation support")
                old["limited_donor_scores"]["32"].update(new["limited_donor_scores"]["32"])
        rows.append(row)
        print(a, day, len(row["overlap_folds"]), row.get("input_support_indicator"), flush=True)
    high = [r for r in rows if r.get("input_support_indicator", 0.) > fixed["threshold_before_opening_receiver_labels"]]
    result = {"freeze_sha256": checksum(LOCK), "dates": rows, "all": brightness_summary(rows, fixed),
              "high_discrepancy": brightness_summary(high, fixed), "high_dates": [[r["area"], r["day"]] for r in high]}
    write_json(OUT, result)
    print(result["all"]["checks"], result["high_dates"], result["high_discrepancy"]["checks"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "collect-pan", "collect-hls", "align", "score"))
    command = parser.parse_args().action
    if command == "freeze":
        freeze()
    elif command == "score":
        score()
    else:
        with settings():
            area.download(command)
