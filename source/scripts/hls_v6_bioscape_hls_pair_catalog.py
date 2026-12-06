"""Find actual same-day AVIRIS-NG, S30, and L30 footprints before opening target reflectance."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from pathlib import PurePosixPath
import re
from urllib.parse import urlsplit

from pyproj import Geod
import requests
from shapely.geometry import Point, box, shape

from hls_v6_airborne_response_sources import NASA_ROOT, OUT
from hls_v6_inputs import STAC, write_json


DESTINATION = OUT / "BIOSCAPE_SAME_DAY_METADATA_TRIADS.json"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
COLLECTION = "C4284537664-ORNL_CLOUD"
BEGIN = "2023-10-22T00:00:00Z"
END = "2023-11-23T23:59:59Z"
BBOX = "17.77,-34.93,26.28,-31.23"
MINUTES = 90.
MAX_CLOUD = 65.
GEO = Geod(ellps="WGS84")


def utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def items_cmr():
    options = {"collection_concept_id": COLLECTION, "temporal": f"{BEGIN},{END}", "page_size": 500}
    findings, files = [], []
    next_page = {}
    with requests.Session() as session:
        while True:
            with session.get(CMR, params=options, headers=next_page, timeout=(10, 30)) as reply:
                reply.raise_for_status()
                body = reply.json()["feed"]["entry"]
                files.append({"url": reply.url, "bytes": len(reply.content), "sha256": sha256(reply.content).hexdigest(), "n": len(body)})
                following = reply.headers.get("CMR-Search-After")
            for row in body:
                linked = [link["href"] for link in row.get("links", ()) if link.get("href", "").split("?")[0].endswith("RFL_ORT.nc")]
                if row.get("boxes") and linked:
                    south, west, north, east = map(float, row["boxes"][0].split())
                    granule = PurePosixPath(urlsplit(linked[0]).path).name
                    findings.append({"concept": row["id"], "file": granule, "aop_utc": row["time_start"], "end": row["time_end"],
                                     "extent_degrees": [west, south, east, north]})
            if len(body) < options["page_size"]:
                break
            if not following or next_page.get("CMR-Search-After") == following:
                raise RuntimeError("NASA CMR pagination terminated before the archive was exhausted")
            next_page = {"CMR-Search-After": following}
    return findings, files


def items_stac():
    query = {"collections": "hls2-l30,hls2-s30", "bbox": BBOX, "datetime": f"{BEGIN}/{END}", "fields": "-assets,-links", "limit": 100}
    gathered, docs = [], []
    url, params = STAC, query
    with requests.Session() as session:
        while url:
            with session.get(url, params=params, timeout=(10, 35)) as reply:
                reply.raise_for_status()
                response = reply.json()
                docs.append({"url": reply.url, "bytes": len(reply.content), "sha256": sha256(reply.content).hexdigest(), "n": len(response["features"])})
            gathered.extend(response["features"])
            url = next((r["href"] for r in response["links"] if r.get("rel") == "next"), None)
            params = None
    return gathered, docs


def names_available():
    with requests.get(NASA_ROOT, timeout=(9, 22)) as reply:
        reply.raise_for_status()
        names = set(re.findall(r'ang\d{8}t\d{6}_[^"<>\s/]*RFL_ORT\.nc', reply.text))
        return names, {"source": NASA_ROOT, "content_sha256": sha256(reply.content).hexdigest(), "file_count": len(names)}


def pairs(satellite):
    by_date_tile = {}
    for scene in satellite:
        p = scene["properties"]
        if not p.get("datetime") or p.get("eo:cloud_cover", 100.) > MAX_CLOUD:
            continue
        key = utc(p["datetime"]).date().isoformat(), scene["id"].split(".")[2]
        by_date_tile.setdefault(key, {"s": [], "l": []})["s" if scene["collection"] == "hls2-s30" else "l"].append(scene)
    possible = {}
    for (day, _), group in by_date_tile.items():
        for l in group["l"]:
            for s in group["s"]:
                common = shape(l["geometry"]).intersection(shape(s["geometry"]))
                if common.is_empty:
                    continue
                record = {letter: {"id": scene["id"], **{k: scene["properties"][k] for k in ("datetime", "eo:cloud_cover", "platform")}}
                          for letter, scene in (("l", l), ("s", s))}
                possible.setdefault(day, []).append((common, record))
    return possible


def select(airborne, compatible, public):
    matched = []
    for scene in airborne:
        air = utc(scene["aop_utc"])
        bounds = box(*scene["extent_degrees"])
        center = bounds.centroid
        if scene["file"] not in public:
            continue
        for tile, pair in compatible.get(air.date().isoformat(), ()):
            gaps = {name: (air - utc(item["datetime"])).total_seconds() / 60. for name, item in pair.items()}
            if max(abs(t) for t in gaps.values()) <= MINUTES and tile.covers(Point(center.x, center.y)):
                matched.append(scene | {"url": NASA_ROOT+scene["file"], "centre": [center.x, center.y], "satellite": pair,
                                        "airborne_minus_hls_minutes": gaps})
    return sorted(matched, key=lambda r: (max(abs(x) for x in r["airborne_minus_hls_minutes"].values()),
                                         max(x["eo:cloud_cover"] for x in r["satellite"].values()), r["file"]))


def geographically_separated(matched):
    used = []
    for r in matched:
        a, b = r["centre"]
        if all(GEO.inv(a, b, *v["centre"])[2] >= 50_000 for v in used):
            used.append(r)
        if len(used) == 6:
            break
    return used


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(f) for f in (items_cmr, items_stac, names_available)]
        (airborne, cmr), (satellite, pc), (published, public_archive) = [task.result() for task in jobs]
    compatible = pairs(satellite)
    matched = select(airborne, compatible, published)
    dispersed = geographically_separated(matched)
    result = {"scope": "metadata qualification before HLS spectral evaluation; CMR bounds need independent numeric QA",
              "n_cmr_aviation_observations_with_reflectance_and_extent": len(airborne), "n_hls_records": len(satellite),
              "maximum_minutes_to_either_satellite": MINUTES, "maximum_scene_cloud_metadata_percent": MAX_CLOUD,
              "cmr_query_pages": cmr, "hls_query_pages": pc, "jpl_public_file_listing": public_archive,
              "actual_metadata_triads": matched, "spatially_separated_first_reads": dispersed}
    write_json(DESTINATION, result)
    print(len(airborne), len(satellite), len(matched), len({r['aop_utc'][:10] for r in matched}), flush=True)
    for record in dispersed:
        print(record["file"], record["centre"], record["airborne_minus_hls_minutes"],
              {k: (v["id"], v["eo:cloud_cover"]) for k, v in record["satellite"].items()}, flush=True)


if __name__ == "__main__":
    run()
