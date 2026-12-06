"""Recover closed missing WRS metadata from its publishing agency."""

from concurrent.futures import ThreadPoolExecutor
import json

import pandas as pd
from pyproj import Transformer
import rasterio
import requests
from shapely.geometry import box,shape
from shapely.ops import transform

from hls_v5_products import AREAS,checksum
from hls_v6_inputs import RESULTS,ROOT,write_json
from hls_v6_native_external import HLS_WINDOWS,SPATIAL_WINDOWS,locked


URL="https://landsatlook.usgs.gov/stac-server/search"


def search(collection,center,day):
    x,y=center
    query={"collections":collection,"bbox":f"{x-.025},{y-.025},{x+.025},{y+.025}",
           "datetime":f"{day}T00:00:00Z/{day}T23:59:59Z","limit":24}
    with requests.get(URL,params=query,timeout=(8,21)) as r:
        r.raise_for_status()
        raw=r.json()
    return raw


def find_match(choices,scene,window,tag):
    sources={tuple(s.strip().split("_")[2:4]) for s in tag["LANDSAT_PRODUCT_ID"].split(";")}
    sensing=[pd.Timestamp(t.strip()) for t in tag["SENSING_TIME"].split(";")]
    platform=scene["landsat_platform"].upper().replace("-","_")
    valid=[]
    for x in choices["features"]:
        p=x["properties"]
        if p["platform"]!=platform or not x["id"].endswith(("T1","T1_SR")):
            continue
        wrs=str(p["landsat:wrs_path"]).zfill(3),str(p["landsat:wrs_row"]).zfill(3)
        if wrs not in sources or shape(x["geometry"]).intersection(window).area<=0:
            continue
        delta=min(abs((pd.Timestamp(p["datetime"])-t).total_seconds()) for t in sensing)
        if delta>2:
            continue
        valid.append((delta,x["id"],x))
    return min(valid,key=lambda r:r[:2])[2] if valid else None


def missing_grid(scene):
    area,day=scene["area"],scene["day"]
    prefix=f"{area}_{day}"
    hls_orig=SPATIAL_WINDOWS/f"hls_tags_{prefix}.json"
    output=SPATIAL_WINDOWS/f"{prefix}_landsat_stac.json"
    if not hls_orig.is_file() or output.is_file():
        return None
    center=AREAS[area]
    reference=HLS_WINDOWS/f"{prefix}_l_B04.tif"
    with rasterio.open(reference) as grid:
        world=Transformer.from_crs(grid.crs,4326,always_xy=True)
        window=transform(world.transform,box(*grid.bounds))
    p=json.loads(hls_orig.read_bytes())["tags"]
    original,corrected=(search(c,center,day) for c in ("landsat-c2l1","landsat-c2l2-sr"))
    l1,l2=(find_match(v,scene,window,p) for v in (original,corrected))
    if l1 is None or l2 is None:
        print(prefix,"no identical original sensing time and footprint in the two USGS catalogues",flush=True)
        return None
    keys=("proj:epsg","proj:shape","proj:transform")
    if any(l1["properties"][k]!=l2["properties"][k] for k in keys):
        raise ValueError(f"Source USGS Level 1 and Level 2 grids differ at {prefix}")
    p1,p2=(SPATIAL_WINDOWS/f"{prefix}_usgs_{kind}_catalogue.json" for kind in ("l1","l2"))
    write_json(p1,original)
    write_json(p2,corrected)
    write_json(output,l2|{"verified_source":"USGS LandsatLook",
                         "identical_acquisition_l1_id":l1["id"]})
    meta={"fixed_position":center,"source_hls_product":scene["landsat"],"original_hls_tags":p,
          "fraction_of_fixed_grid_intersecting_original":float(window.intersection(shape(l2["geometry"])).area/window.area),
          "recovered_origins":list(l2["properties"]["proj:transform"]),"verified_scene":l2["id"],"same_scene_l1":l1["id"],
          "l1_catalogue":[p1.relative_to(ROOT).as_posix(),checksum(p1)],
          "l2_catalogue":[p2.relative_to(ROOT).as_posix(),checksum(p2)],
          "wrs_metadata":[output.relative_to(ROOT).as_posix(),checksum(output)]}
    write_json(SPATIAL_WINDOWS/f"{prefix}_usgs_wrs_recovery_receipt.json",meta)
    print(prefix,meta["verified_scene"],"exact verified source geometry",flush=True)
    return meta


def main():
    pkg=locked()
    cases=[p for rows in pkg["sites"].values() for p in rows]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(missing_grid,cases))


if __name__=="__main__":
    main()
