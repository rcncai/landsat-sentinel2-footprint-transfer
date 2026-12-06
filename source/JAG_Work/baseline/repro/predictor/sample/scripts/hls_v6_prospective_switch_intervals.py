"""Register one-end Sentinel/Landsat switches using dates, metadata, and quality rasters."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from pathlib import Path

import numpy as np
import rasterio
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point, shape

from hls_v5_products import checksum, credentials, crop
from hls_v6_area_nirv_intervals import MAXIMUM_GAP, PIXELS_PER_90M_CELL
from hls_v6_area_prospective_plan import OUT as PLAN
from hls_v6_area_temporal_coverage import stable_source
from hls_v6_external_geometry_recovery import same_projected_mapping
from hls_v6_inputs import R6, RESULTS, ROOT, timestamp_id, write_json
from hls_v6_prospective_quality import ANCILLARY, OUT as ANCHORS
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_PROSPECTIVE_SWITCH_INTERVALS.json"
DATA = R6 / "prospective_switch_masks"


def gap(first, second):
    a, b = date.fromisoformat(first), date.fromisoformat(second)
    days = abs((b-a).days)
    return days if a.year == b.year and 0 < days <= MAXIMUM_GAP else None


def endpoint_inventory(plan):
    endpoints, sources = {}, {}
    for area, point in plan["centers"].items():
        anchors = plan["sites"][area]
        days = {row["day"] for row in anchors}
        location = Point(*point)
        for path in sorted(R6.glob(f"stac_band_blend_*_{area}.json")):
            year = path.stem.split("_")[3]
            near = [row for row in anchors if row["day"].startswith(year)]
            if not near:
                continue
            sources[path.relative_to(ROOT).as_posix()] = checksum(path)
            for item in json.loads(path.read_bytes())["records"]:
                item_id = item["id"].split(".")
                if item_id[1] != "L30" or item_id[-2:] != ["v2", "0"]:
                    continue
                props = item["properties"]
                if props["platform"] not in ("landsat-8", "landsat-9") or props.get("eo:cloud_cover", 101) > 65:
                    continue
                day = timestamp_id(item).date().isoformat()
                if day in days or not any(item_id[2] == r["landsat"].split(".")[2] and gap(day, r["day"]) for r in near):
                    continue
                if shape(item["geometry"]).covers(location):
                    endpoints.setdefault((area, day), {})[item["id"]] = item
    inventory = {key: sorted(group.values(), key=lambda v: (v["properties"]["eo:cloud_cover"], v["id"]))
                 for key, group in sorted(endpoints.items())}
    return inventory, sources


def collect(key, items, center, tokens):
    area, day = key
    row = {"area": area, "day": day, "attempts": []}
    for item in items:
        stem = item["id"].split(".")[3]
        header = stable_source(area, {"day": day, "landsat": item["id"], "sentinel": None}, item, tokens)
        row["attempts"].append(header)
        if not header["level1_candidates"]:
            continue
        scene = header["level1_candidates"][0]["level1_scene"]
        if not (scene.startswith(("LC08_L1TP_", "LC09_L1TP_")) and scene.endswith("_02_T1")):
            continue
        layers = [crop(area, f"{day}_{stem}", "l", name, item, tokens, destination=DATA,
                       center=center, path_root=ROOT) for name in ANCILLARY]
        if all(layer["status"] == "ok" for layer in layers):
            return row | {"status": "quality_read", "landsat": item["id"], "level1_scene": scene, "layers": layers}
        header["unavailable_quality_layers"] = [v["band"] for v in layers if v["status"] != "ok"]
    return row | {"status": "no_readable_exact_source"}


def read_quality(layers):
    data, grid = {}, None
    for layer in layers:
        path = ROOT / layer["path"]
        verify_source(path, layer["sha256"])
        with rasterio.open(path) as source:
            current = source.shape, source.transform, source.crs.to_wkt()
            if grid is None:
                grid = current
            if current[:2] != grid[:2] or not same_projected_mapping(current[2], grid[2]):
                raise ValueError("The original quality layers have incompatible pixel coordinates")
            band = layer["band"]
            pixels = source.read(1)
            data[layer["side"], band] = pixels if band == "Fmask" else np.where(pixels != source.nodata, pixels*.01, np.nan)
    return data, grid


def clear(fmask):
    return ((fmask & 63) == 0) & ((fmask >> 6) <= 2)


def anchor_support(row):
    data, grid = read_quality(row["layers"])
    vs, vl = data["s", "VZA"], data["l", "VZA"]
    ss, sl = data["s", "SZA"], data["l", "SZA"]
    usable = clear(data["s", "Fmask"]) & clear(data["l", "Fmask"])
    usable &= (vs <= 12) & (vl <= 12) & (abs(vs-vl) <= 6) & (abs(ss-sl) <= 6)
    rr, cc = np.indices(usable.shape)
    quadrants = 2*(rr >= usable.shape[0]//2) + (cc >= usable.shape[1]//2)
    supported = [q["quadrant"] for q in row["ancillary_qualification"]["fold_upper_bounds"]
                 if q["passes_necessary_sample_counts"]]
    return usable & np.isin(quadrants, supported), grid


def l30_support(row):
    data, grid = read_quality(row["layers"])
    return clear(data["l", "Fmask"]) & (data["l", "VZA"] <= 12) & np.isfinite(data["l", "SZA"]), grid


def common_cells(first, second):
    a, ga = first
    b, gb = second
    if ga[:2] != gb[:2] or not same_projected_mapping(ga[2], gb[2]):
        return None
    y, x = np.where(a & b)
    x, y = ga[1] * (x+.5, y+.5)
    cells = (np.floor(x/30).astype(np.int64)//3)*1_000_000 + np.floor(y/30).astype(np.int64)//3
    _, counts = np.unique(cells, return_counts=True)
    enough = counts >= PIXELS_PER_90M_CELL
    return int(enough.sum()), int(counts[enough].sum())


def select_disjoint(anchors, dates, edges):
    # The assignment first maximizes the number of intervals, then minimizes their total duration.
    count = len(anchors)
    dummy = MAXIMUM_GAP * (count+1)
    weights = np.full((count, len(dates)+count), 10*dummy, dtype=float)
    weights[:, len(dates):] = dummy
    for a, anchor in enumerate(anchors):
        for b, day in enumerate(dates):
            item = edges.get((anchor, day))
            if item is not None:
                weights[a, b] = item["gap_days"] + b/(len(dates)*max(1, count)*10)
    selection = [edges[anchors[a], dates[b]] for a, b in zip(*linear_sum_assignment(weights), strict=True)
                 if b < len(dates) and (anchors[a], dates[b]) in edges]
    selected_dates = [day for row in selection for day in (row["switch_day"], row["l30_only_day"])]
    if len(set(selected_dates)) != len(selected_dates):
        raise ValueError("A registered pair of intervals reuses a date")
    return selection


def summarize(plan, qualified, records):
    audited = {(r["area"], r["day"]): r for r in qualified["records"]}
    by_area = defaultdict(list)
    for row in records:
        by_area[row["area"]].append(row)
    result = {}
    for area, anchors in plan["sites"].items():
        dates = sorted(row["day"] for row in anchors)
        quality = {row["day"]: l30_support(row) for row in by_area[area] if row["status"] == "quality_read"}
        edges = {}
        for anchor in dates:
            a = anchor_support(audited[area, anchor])
            for day, endpoint in quality.items():
                duration = gap(anchor, day)
                if duration is None:
                    continue
                cells = common_cells(a, endpoint)
                if cells is not None and cells[0] > 0:
                    edges[anchor, day] = {"switch_day": anchor, "l30_only_day": day, "gap_days": duration,
                                          "potential_common_90m_cells": cells[0], "potential_common_30m_pixels": cells[1]}
        selected = select_disjoint(dates, sorted(quality), edges)
        result[area] = {"registered_anchor_dates": len(anchors), "candidate_l30_only_dates": len(by_area[area]),
                        "exact_l30_t1_ancillary_dates": len(quality), "qualified_edges": len(edges),
                        "selected_nonoverlapping_intervals": selected}
    return result


def run(action):
    plan = json.loads(PLAN.read_bytes())
    anchors = json.loads(ANCHORS.read_bytes())
    inventory, archives = endpoint_inventory(plan)
    if action == "inventory":
        print({area: sum(key[0] == area for key in inventory) for area in plan["sites"]})
        return
    keys = {"plan_sha256": checksum(PLAN), "anchor_quality_sha256": checksum(ANCHORS),
            "source_catalogue_sha256": archives, "qualification_code_sha256": checksum(Path(__file__))}
    if action == "replay":
        saved = json.loads(OUT.read_bytes())
        if any(saved[name] != value for name, value in keys.items()):
            raise ValueError("The registration source changed")
        records = saved["l30_only_source_records"]
    else:
        if OUT.exists():
            raise FileExistsError("This interval selection is already registered")
        DATA.mkdir(parents=True, exist_ok=True)
        # The preexisting pairs supply both native HLS collections on the same host.
        registered_assets = {}
        for name in archives:
            registered_assets.update((item["id"], item) for item in json.loads((ROOT/name).read_bytes())["records"])
        registered = [row for rows in plan["sites"].values() for row in rows]
        region_tokens = credentials([(r["day"], 0, registered_assets[r["landsat"]], registered_assets[r["sentinel"]]) for r in registered])
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(collect, key, items, plan["centers"][key[0]], region_tokens) for key, items in inventory.items()]
            records = []
            for index, future in enumerate(futures, 1):
                records.append(future.result())
                if index % 30 == 0:
                    print(f"Checked {index}/{len(futures)} endpoint dates", flush=True)
    result = summarize(plan, anchors, records)
    if action == "replay":
        if result != saved["site_summary"]:
            raise ValueError("The selected intervals failed independent recomputation")
    else:
        write_json(OUT, keys | {"study": "supplementary one-end sensor switch, land reference at both ends, no change to two-Sentinel study",
                               "max_gap_days": MAXIMUM_GAP, "minimum_pixels_per_90m_cell": PIXELS_PER_90M_CELL,
                               "pan_pixels_opened": 0, "target_reflectance_pixels_opened": 0,
                               "site_summary": result, "l30_only_source_records": records})
    for area, site in result.items():
        n = len(site["selected_nonoverlapping_intervals"])
        gaps = [v["gap_days"] for v in site["selected_nonoverlapping_intervals"]]
        print(area, site["candidate_l30_only_dates"], site["exact_l30_t1_ancillary_dates"], site["qualified_edges"], n, gaps)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("inventory", "register", "replay"))
    run(cli.parse_args().action)
