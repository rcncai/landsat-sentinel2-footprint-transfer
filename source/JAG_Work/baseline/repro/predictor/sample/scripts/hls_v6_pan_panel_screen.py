"""Precheck unseen PAN areas using only product identities and angle layers."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import json

import numpy as np

from hls_v5_products import checksum, credentials
from hls_v6_external_geometry_screen import angular_window
from hls_v6_inputs import R6, RESULTS, ROOT, available_pairs, get_catalogue, timestamp_id, write_json
from hls_v6_pan_archive_catalogue import OUT as ARCHIVE_INDEX


REGIONS = ("southern_iberia", "southeastern_europe")
OUT = RESULTS / "PAN_FRESH_HLS_GEOMETRY_SCREEN.json"


def catalogue(row):
    site = row["area"]
    c = get_catalogue(site.lower(), region=(row["center"], ("2022-01-01", "2022-12-31")), branch="pan_panel")
    tile = "T"+site.split("_")[0]
    c["records"] = [x for x in c["records"] if x["id"].split(".")[2] == tile]
    known = available_pairs(c, site, location=row["center"])
    selected = {x["day"]: x["source_area_min_clear"] for x in row["dates"] if x["source_area_min_clear"] >= .5}
    return [(known[day][0], known[day][1], selected[day]) for day in sorted(known.keys() & selected.keys())]


def angular_measurement(matching, site, center, token):
    rank, (day, gap, l, s), scene_clear = matching
    entry = {"area": site.lower(), "day": day, "landsat": l["id"], "sentinel": s["id"],
             "landsat_platform": l["properties"]["platform"], "sentinel_platform": s["properties"]["platform"],
             "true_granule_gap_minutes": abs((timestamp_id(l)-timestamp_id(s)).total_seconds())/60,
             "nominated_gap_minutes": gap, "coincident_published_clear_fraction": scene_clear, "rank": list(rank)}
    try:
        lv, ls = [angular_window(l, b, center, token) for b in ("VZA", "SZA")]
        sv, ss = [angular_window(s, b, center, token) for b in ("VZA", "SZA")]
        keep = (lv[0] <= 12) & (sv[0] <= 12) & (abs(lv[0]-sv[0]) <= 6) & (abs(ls[0]-ss[0]) <= 6)
        return entry | {"source_geometry_fraction": float(np.mean(keep)), "status": "measured",
                        "angle_sources": {"l_view":lv[1],"s_view":sv[1],"l_sun":ls[1],"s_sun":ss[1]}}
    except (ValueError, OSError) as e:
        return entry | {"source_geometry_fraction": 0.0, "status": type(e).__name__}


def regional_selection(rows):
    ranked = sorted((r for r in rows if r["source_geometry_fraction"] >= .50),
                    key=lambda r: (-r["coincident_published_clear_fraction"], r["rank"], r["area"], r["day"]))
    different_dates = []
    for row in ranked:
        stamp = date.fromisoformat(row["day"])
        if len(different_dates) == 16:
            break
        if any(abs((stamp - date.fromisoformat(old["day"])).days) < 7 for old in different_dates):
            continue
        different_dates.append({n:v for n,v in row.items() if n not in {"rank", "angle_sources"}})
    return sorted(different_dates, key=lambda r: r["day"])


def run():
    raw = json.loads(ARCHIVE_INDEX.read_bytes())["groups"]
    regions = {g: [s for s in raw[g] if sum(d["source_area_min_clear"] >= .5 for d in s["dates"]) >= 3] for g in REGIONS}
    which = {s["area"]: g for g, sites in regions.items() for s in sites}
    centers = {s["area"]: s["center"] for sites in regions.values() for s in sites}
    with ThreadPoolExecutor(max_workers=7) as pool:
        retrieved = {s["area"]: pool.submit(catalogue, s) for sites in regions.values() for s in sites}
        inventory = {site: f.result() for site, f in retrieved.items()}
    print("source and HLS paired", {k: len(v) for k,v in inventory.items()}, flush=True)
    token = credentials([r[1] for choices in inventory.values() for r in choices])
    grouped = {g: [] for g in REGIONS}
    with ThreadPoolExecutor(max_workers=12) as pool:
        jobs = {pool.submit(angular_measurement, p, site, centers[site], token): which[site]
                for site, cases in inventory.items() for p in cases}
        for p in as_completed(jobs):
            grouped[jobs[p]].append(p.result())
    fixed = {g: regional_selection(c) for g, c in grouped.items()}
    path = [R6/f"stac_pan_panel_{a.lower()}.json" for a in centers]
    write_json(OUT, {"scope": "archive indexes, STAC dates and angle windows only; optical pixels remain sealed",
                     "coordinates": {a.lower(): v for a, v in centers.items()},
                     "source_metadata_sha256": {p.relative_to(ROOT).as_posix():checksum(p) for p in path},
                     "joint_eligible": fixed, "all_geometry_checks": {g: sorted(rows, key=lambda r:(r["area"], r["day"]))
                                                                            for g, rows in grouped.items()}})
    print("regional date counts", {g: len(s) for g,s in fixed.items()}, flush=True)


if __name__ == "__main__":
    run()
