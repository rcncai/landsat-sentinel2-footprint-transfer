"""Check native Landsat PAN availability for two unopened HLS panels."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import requests
from shapely.geometry import Point, shape

from hls_v6_blend_future_panel import OUT as SCREEN
from hls_v6_inputs import RESULTS, write_json
import json

USGS = "https://landsatlook.usgs.gov/stac-server/search"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
OUT = RESULTS/"PAN_BLEND_LEVEL1_METADATA_SCREEN.json"


def catalogue(value):
    area, center, case = value
    x,y = center
    day = case["day"]
    time = datetime.strptime(case["landsat"].split(".")[3], "%Y%jT%H%M%S")
    bbox = ",".join(f"{n:.5f}" for n in (x-.035,y-.035,x+.035,y+.035))
    parameters = {"collections": "landsat-c2l1", "bbox":bbox,
                  "datetime": f"{day}T00:00:00Z/{day}T23:59:59Z","limit":30}
    with requests.get(USGS,params=parameters,timeout=(7,20)) as reply:
        reply.raise_for_status()
        data = reply.json()
        source_url = reply.url
    plausible = []
    for item in data["features"]:
        attrs = item["properties"]
        platform = attrs.get("platform","").lower().replace("_","-")
        if platform != case["landsat_platform"] or not shape(item["geometry"]).covers(Point(*center)):
            continue
        stamp = datetime.fromisoformat(attrs["datetime"].replace("Z","+00:00")).replace(tzinfo=None)
        difference = abs((stamp-time).total_seconds())
        band = next((r.get("href") for r in item["assets"].values() if r.get("href","").endswith("_B8.TIF")),None)
        if band and difference < 300:
            plausible.append({"level1_scene":item["id"], "exact_relative_time_difference_seconds":difference,
                              "published_panchromatic_asset":band, "collection_category":attrs.get("landsat:collection_category")})
    ranked = sorted(plausible,key=lambda row:(row["exact_relative_time_difference_seconds"],row["level1_scene"]))
    return {"area":area,"hls_l30":case["landsat"],"hls_s30":case["sentinel"],"day":day,
            "catalogue_query":source_url,"level1_candidates":ranked}


def public_response(url):
    try:
        with requests.get(url,headers={"Range":"bytes=0-127"},allow_redirects=False,stream=True,timeout=(8,17)) as reply:
            content_range = reply.headers.get("Content-Range")
            image_header = next(reply.iter_content(128),b"").hex()[:16] if reply.status_code==206 else None
            nxt = reply.headers.get("Location","")
            return {"status_code":reply.status_code,"destination_host":urlsplit(nxt).hostname,
                    "server_content_range":content_range,"exact_file_header":image_header}
    except requests.exceptions.RequestException as issue:
        return {"transport":type(issue).__name__}


def alternate(route, sample):
    name = sample["level1_candidates"][0]["level1_scene"]
    with requests.get(CDSE,params={"$filter":f"contains(Name,'{name}')","$select":"Id,Name,S3Path","$top":4},timeout=(6,22)) as reply:
        matches = reply.json().get("value",[]) if reply.ok else []
    direct = sample["level1_candidates"][0]["published_panchromatic_asset"]
    return {"area":sample["area"],"day":sample["day"],"exact_usgs_scene":name,
            "archive_asset_status":public_response(direct), "copernicus_catalogue_matches":matches,
            "provider":route}


def esri_sources():
    stems = (
        "https://landsat2.arcgis.com/arcgis/rest/services/Landsat8_PanSharpened/ImageServer",
        "https://landsat2.arcgis.com/arcgis/rest/services/Landsat8_Views/ImageServer",
        "https://landsat.arcgis.com/arcgis/rest/services/Landsat/PS/ImageServer",
    )
    records = []
    for url in stems:
        try:
            with requests.get(url,params={"f":"json"},timeout=(5,12)) as reply:
                data = reply.json()
                info = {"url":url,"status":reply.status_code,"band_count":data.get("bandCount"),
                        "source_functions":[f["name"] for f in data.get("rasterFunctionInfos",[])],
                        "bands":[f for f in data.get("fields",[]) if "band" in f["name"].lower()]}
        except (requests.exceptions.RequestException,ValueError) as issue:
            info = {"url":url,"transport":type(issue).__name__}
        records.append(info)
    return records


def run():
    screen = json.loads(SCREEN.read_bytes())
    jobs = [(a,screen["centers"][a],row) for a,dates in screen["qualified_without_pan_pixels"].items() for row in dates]
    with ThreadPoolExecutor(max_workers=4) as pool:
        found = list(pool.map(catalogue,jobs))
    probes = []
    for area in screen["centers"]:
        example = next((v for v in found if v["area"]==area and v["level1_candidates"]),None)
        if example:
            probes.append(alternate("official_L1TP",example))
    write_json(OUT,{"scope":"catalogue/authorization only; no reflectance evaluation started","hls_angular_qualification":screen["entry_count"],
                    "level1_catalogue_candidates":found,"transport_examples":probes,"esri_public_product_types":esri_sources()})
    print("Published native B8 candidate acquisitions", {a:sum(bool(r["level1_candidates"]) and r["area"]==a for r in found) for a in screen["centers"]},flush=True)
    print("Native B8 probes (status and destination only)",probes,flush=True)


if __name__ == "__main__":
    run()
