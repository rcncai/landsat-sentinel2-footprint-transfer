"""Read numeric single-band Landsat B8 exports and catalogue identities from Esri."""

import argparse
from hashlib import sha256
import json
from urllib.parse import urlsplit

import numpy as np
import rasterio
from rasterio.io import MemoryFile
import requests

from hls_v6_blend_level1_screen import OUT as LEVEL1
from hls_v6_inputs import RESULTS, R6, ROOT, write_json
from hls_v6_pan_registration_probe import hp
from scientific_replay import verify_source

SOURCE = "https://landsat2.arcgis.com/arcgis/rest/services/Landsat8_Panchromatic/ImageServer"
INDEX = RESULTS/"PAN_BLEND_ESRI_CATALOGUE.json"
CONFIRM = RESULTS/"PAN_BLEND_ESRI_SOURCE_EQUIVALENCE.json"
EXAMPLES = R6/"provider_pan_examples"


def checked_get(path, params, *, timeout=25):
    with requests.get(path,params=params,timeout=(8,timeout)) as answer:
        answer.raise_for_status()
        return answer.content


def lookup(names):
    items = {}
    for first in range(0,len(names),14):
        members = names[first:first+14]
        selected = ",".join("'"+item+"'" for item in members)
        reply = json.loads(checked_get(SOURCE+"/query", {"f":"json","where":f"LANDSAT_PRODUCT_ID IN ({selected})",
             "outFields":"OBJECTID,Name,LANDSAT_PRODUCT_ID,LANDSAT_SCENE_ID,AcquisitionDate","returnGeometry":"false"}))
        if "features" not in reply:
            raise ValueError(f"The panchromatic catalogue query returned {reply.get('error')}")
        for item in reply["features"]:
            fields = item["attributes"]
            name = fields["LANDSAT_PRODUCT_ID"]
            if name not in members or name in items:
                raise ValueError("A Landsat B8 catalogue match is not uniquely attributable")
            items[name] = fields
    return items


def export(bbox, size, epsg, object_id, interpolation="RSP_NearestNeighbor"):
    params = {"f":"image","bbox":",".join(f"{v:.6f}" for v in bbox),"bboxSR":epsg,"imageSR":epsg,
              "size":",".join(map(str,size)),"format":"tiff","pixelType":"S16","noData":-9999,
              "mosaicRule":json.dumps({"mosaicMethod":"esriMosaicLockRaster","lockRasterIds":[object_id]}),
              "renderingRule":json.dumps({"rasterFunction":"None"}),"interpolation":interpolation}
    raw = checked_get(SOURCE+"/exportImage",params,timeout=45)
    if raw[:4] not in (b"II*\x00",b"MM\x00*"):
        raise ValueError(f"The numeric export is not a TIFF: {raw[:220]!r}")
    with MemoryFile(raw) as memory, memory.open() as f:
        if f.crs.to_epsg()!=epsg or (f.width,f.height)!=size or f.count!=1 or f.res!=(15.,15.):
            raise ValueError(f"The numeric export changed panchromatic spatial support: {f.profile}")
    return raw, params


def index():
    receipts = json.loads(LEVEL1.read_bytes())
    raw = json.loads(checked_get(SOURCE,{"f":"json"}))
    if raw["bandCount"]!=1 or abs(raw["pixelSizeY"]-15)>.01:
        raise ValueError("The provider no longer describes a native 15 m single-band product")
    preferred = [(r,r["level1_candidates"][0]) for r in receipts["level1_catalogue_candidates"] if r["level1_candidates"]]
    names = sorted({v["level1_scene"] for _,v in preferred})
    catalogue = lookup(names)
    qualified = [r|{"pan_record":catalogue[head["level1_scene"]]} for r,head in preferred if head["level1_scene"] in catalogue]
    counts = {a:sum(r["area"]==a for r in qualified) for a in receipts["hls_angular_qualification"]}
    write_json(INDEX,{"scope":"scene identities only, no new reflectance opened","provider":SOURCE,
                      "service_metadata":{"bands":raw["bandNames"],"pixel_sizes":[raw["pixelSizeX"],raw["pixelSizeY"]],
                                          "default_native_pixel_type":raw["pixelType"],"render_filters":raw["rasterFunctionInfos"]},
                      "counts":counts,"dates":qualified})
    print("Verified exact ArcGIS B8 scenes",counts,flush=True)


def compare():
    from hls_v6_pareto_validation import study_data
    _, hls, _, available = study_data()
    recorded = []
    EXAMPLES.mkdir(parents=True,exist_ok=True)
    for key in (("32una_12","2022-04-11"),("30suh_17","2022-04-21")):
        site,day = key
        actual = hls[key]["wrs"]["landsat_c2"]
        satellite,_,orbit,date,*_ = actual.split("_")
        prefix = f"{satellite}_L1TP_{orbit}_{date}_"
        options = json.loads(checked_get(SOURCE+"/query",{"f":"json","where":f"Name LIKE '{prefix}%'",
                    "outFields":"OBJECTID,Name,LANDSAT_PRODUCT_ID,LANDSAT_SCENE_ID","returnGeometry":"false"}))["features"]
        unique = [x["attributes"] for x in options if x["attributes"]["Name"].endswith("_T1")]
        if len(unique)!=1:
            raise ValueError(f"The historical B8 comparison needs one exact L1TP source for {key}")
        item = unique[0]
        known = available[site]["days"][day]
        for asset in known.values():
            verify_source(ROOT/asset["path"],asset["sha256"])
        with rasterio.open(ROOT/known["p_bands"]["path"]) as f:
            old = f.read(1).astype(float)
            blob, params = export(tuple(f.bounds),(f.width,f.height),f.crs.to_epsg(),item["OBJECTID"])
            original_grid = f.transform
        with rasterio.open(ROOT/known["p_mask"]["path"]) as f:
            clear = f.read(1)==0
        with MemoryFile(blob) as memory, memory.open() as f:
            new = f.read(1).astype(float)
            if f.transform!=original_grid:
                raise ValueError("Provider export and prior native window are not exactly on the same raster grid")
            good = clear & (old>0)&(new>0)
            high = [hp(np.where(good,a,np.nan)) for a in (old,new)]
            supported = np.isfinite(high[0])&np.isfinite(high[1])
            correlation = float(np.corrcoef(*[a[supported] for a in high])[0,1])
            ordinary = float(np.corrcoef(old[good],new[good])[0,1])
            saved=EXAMPLES/f"{site}_{day}_esri_panchromatic.tif"
            saved.write_bytes(blob)
            recorded.append({"area":site,"date":day,"product":item,"parameters":params,
                             "ls2s2_source":known["p_bands"],"provider_export":{"path":saved.relative_to(ROOT).as_posix(),
                             "sha256":sha256(blob).hexdigest()},"n_clear_pixels":int(good.sum()),
                             "n_highpass_pixels":int(supported.sum()),"highpass_correlation":correlation,
                             "raw_image_correlation":ordinary,"published_raw_export_range":[float(new[good].min()),float(new[good].max())]})
            print(site,day,ordinary,correlation, supported.sum(),flush=True)
    write_json(CONFIRM,{"scope":"two previously opened real source comparisons; the new external panels were not opened",
                        "source":SOURCE,"paired_provider_check":recorded})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("index","compare"))
    {"index":index,"compare":compare}[cli.parse_args().action]()
