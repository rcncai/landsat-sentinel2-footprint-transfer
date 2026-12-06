"""Qualify public PAN archives against exact HLS identities, masks and angles."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from unittest.mock import patch

import hls_v6_area_native_fresh_screen as established
import hls_v6_prospective_quality as quality
import hls_v6_sedoo_pan_archive as archive
from hls_v5_products import checksum, credentials
from hls_v6_inputs import R6, RESULTS, ROOT, available_pairs, get_catalogue, timestamp_id, write_json
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_SEDOO_HLS_QUALITY_INITIAL.json"
RAW = R6 / "sedoo_pan_independent_quality"
BRANCH = "sedoo_pan_external"


def archive_sites(path):
    index = json.loads(path.read_bytes())
    points, locks = established.historical_centers()
    selected, decision = {}, {}
    for row in index["source_archives"]:
        source = row.get("metadata")
        if not source:
            continue
        code, center = source["area"].lower(), source["center"]
        distance, closest = min((established.history.established.GEODESIC.inv(*center, *other)[2]/1000., label)
                                for label, other in points.items())
        count = len(source["dates"])
        decision[code] = {"center": center, "nearest_prior_site_km": distance, "nearest_prior_site": closest,
                          "n_date_members": count, "source_archive": row["archive"], "qualifies": count >= 5 and distance >= 150.}
        if decision[code]["qualifies"]:
            selected[code] = row
    return selected, decision, locks


def pairs_for_archive(code, row):
    source = row["metadata"]
    original = archive.META / f"{source['area']}_m_{source['area']}.json"
    expected = source["original_member_sha256"][source["source_indices"]["m"]]
    verify_source(original, expected)
    location = json.loads(original.read_bytes())
    raw_dates = {d["day"]: d["source_area_min_clear"] for d in source["dates"]}
    begin = min(raw_dates)
    end = max(raw_dates)
    collection = get_catalogue(code, region=(source["center"], (begin, end)), branch=BRANCH)
    hls_pairs = available_pairs(collection, code, location=source["center"])
    retained = []
    for day in sorted(raw_dates.keys() & hls_pairs.keys()):
        _, (day, minutes, l30, s30) = hls_pairs[day]
        retained.append((code, {
            "area": code, "day": day, "landsat": l30["id"], "sentinel": s30["id"],
            "landsat_platform": l30["properties"]["platform"], "sentinel_platform": s30["properties"]["platform"],
            "nominated_gap_minutes": minutes, "archive_min_clear_fraction": raw_dates[day],
            "true_granule_gap_minutes": abs((timestamp_id(l30)-timestamp_id(s30)).total_seconds())/60.,
            "archive_area": source["area"], "source_archive": row["archive"], "archive_window_start": location.get("start_date"),
            "archive_window_end": location.get("end_date"),
        }, l30, s30))
    traced = R6 / f"stac_{BRANCH}_{code}.json"
    return retained, traced, {"n_archive_coincident": len(raw_dates), "n_exact_hls_pairs": len(retained),
                              "archive_pairs_missing_from_hls": sorted(raw_dates.keys() - hls_pairs.keys())}


def qualify(indexfile, destination):
    if destination.exists():
        raise FileExistsError(destination)
    selected, scope, original_centers = archive_sites(indexfile)
    centers = {key: entry["metadata"]["center"] for key, entry in selected.items()}
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = {area: pool.submit(pairs_for_archive, area, row) for area, row in selected.items()}
        current = {key: f.result() for key, f in tasks.items()}
    matches = [r for records, _, _ in current.values() for r in records]
    print({key: status["n_exact_hls_pairs"] for key, (_, _, status) in current.items()}, flush=True)
    auth = credentials([(r["day"], r["nominated_gap_minutes"], l30, s30) for _, r, l30, s30 in matches])
    RAW.mkdir(parents=True, exist_ok=True)
    with patch.multiple(quality, DATA=RAW, crop=established.masked_grid_crop), patch.object(quality.recent, "AREAS", centers):
        with ThreadPoolExecutor(max_workers=9) as pool:
            calls = [pool.submit(established.inspect, *scene, auth) for scene in matches]
            rows = [call.result() for call in calls]
        counts = quality.summarize(rows)
    for key, item in current.items():
        counts[key].update(item[-1])
    result = {
        "scope": "archived PAN titles, valid dates, HLS source headers and blind quality rasters",
        "catalogue_screen_sha256": checksum(indexfile), "earlier_centers_source_sha256": original_centers,
        "frozen_before_target_errors_utc": datetime.now(timezone.utc).isoformat(),
        "archive_geographic_eligibility": scope, "centers": centers,
        "source_metadata_sha256": {item[1].relative_to(ROOT).as_posix(): checksum(item[1]) for item in current.values()},
        "pan_pixels_opened": 0, "target_reflectance_pixels_opened": 0,
        "summary": counts, "records": rows,
    }
    write_json(destination, result)
    print({a: r["dates_passing_necessary_masks_and_angles"] for a, r in counts.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default=archive.OUT.name)
    parser.add_argument("--output", default=OUT.name)
    args = parser.parse_args()
    qualify(RESULTS / args.index, RESULTS / args.output)
