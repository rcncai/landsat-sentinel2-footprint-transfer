"""Link the ESA per-detector responses to exact native Level-1C footprints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from xml.etree import ElementTree
import json
import warnings

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import array_bounds
from rasterio.warp import Resampling,reproject,transform_bounds
from rasterio.windows import Window,from_bounds
import requests

from hls_v5_products import checksum
from hls_v6_inputs import R6,RESULTS,ROOT,write_json
from hls_v6_native_toa import PUBLIC,catalog
from scientific_replay import verify_source


TARGET = R6/"detector_footprints"
BANDS = {"B03":10,"B04":10,"B05":20,"B8A":20}
INPUT = RESULTS/"native_msi_l1c_receipts.json"
RECEIPT = RESULTS/"detector_footprint_receipts.json"


def materialize(address,target,high):
    if not target.is_file():
        with requests.get(address,timeout=(8,24),stream=True) as answer:
            answer.raise_for_status()
            data = answer.raw.read(high+1)
        if not data or len(data)>high:
            raise ValueError(f"Unexpected official source size for {target.name}")
        target.write_bytes(data)
    return {"source":address,"path":target.relative_to(ROOT).as_posix(),
            "sha256":checksum(target),"bytes":target.stat().st_size}


def collect():
    TARGET.mkdir(exist_ok=True)
    exact = [s for s in json.loads(INPUT.read_bytes())["pairs"] if s["status"]=="ok"]

    def fetch(scene):
        prefix = scene["exact_assets"]["B04"]["name"].split("/IMG_DATA/")[0]
        part = f"{scene['area']}_{scene['day']}"
        metadata = materialize(PUBLIC+"/"+quote(prefix+"/MTD_TL.xml",safe="/"),
                               TARGET/f"{part}_MTD_TL.xml",3_000_000)
        native_sources = catalog(prefix+"/QI_DATA/").get("items",[])
        masks = []
        for b in BANDS:
            n = [r for r in native_sources if r["name"].endswith(f"/MSK_DETFOO_{b}.jp2")]
            if len(n)!=1:
                raise ValueError(f"Missing exact footprint asset {part} {b}")
            n = n[0]
            loc = PUBLIC+"/"+quote(n["name"],safe="/")+f"?generation={n['generation']}"
            out = materialize(loc,TARGET/f"{part}_DETFOO_{b}.jp2",220_000)
            if out["bytes"]!=int(n["size"]):
                raise ValueError(f"Actual detector data length mismatch for {part} {b}")
            masks.append(out|{"band":b,"source_gcs_generation":n["generation"],"source_crc32c":n["crc32c"]})
        return {"area":scene["area"],"day":scene["day"],"sentinel":scene["sentinel"],"l1c_safe":scene["l1c_safe"],
                "tile_metadata":metadata,"masks":masks}

    with ThreadPoolExecutor(max_workers=4) as work:
        rows = list(work.map(fetch,exact))
    write_json(RECEIPT,{"scenes":rows})
    for row in rows:
        print(row["area"],row["day"],len(row["masks"]),sum(p["bytes"] for p in row["masks"]),flush=True)


def geography(meta,res):
    verify_source(ROOT/meta["path"],meta["sha256"])
    root = ElementTree.parse(ROOT/meta["path"]).getroot()
    geo = next(x for x in root.iter() if x.tag.rsplit("}",1)[-1]=="Tile_Geocoding")
    p = next(x for x in geo if x.tag.rsplit("}",1)[-1]=="Geoposition" and int(x.attrib["resolution"])==res)
    xy = {x.tag.rsplit("}",1)[-1]:float(x.text) for x in p}
    coordinate = next(n.text.strip() for n in geo if n.tag.rsplit("}",1)[-1]=="HORIZONTAL_CS_CODE")
    return Affine(xy["XDIM"],0,xy["ULX"],0,xy["YDIM"],xy["ULY"]),CRS.from_string(coordinate)


def load_fraction(r,geometry,grid):
    filename = ROOT/r["path"]
    verify_source(filename,r["sha256"])
    native,crs = geometry
    dimensions,aff,dst_crs = grid
    bbox = transform_bounds(dst_crs,crs,*array_bounds(*dimensions,aff))
    target = from_bounds(*bbox,transform=native)
    x,y = int(np.floor(target.col_off))-1,int(np.floor(target.row_off))-1
    w,h = int(np.ceil(target.col_off+target.width))-x+1,int(np.ceil(target.row_off+target.height))-y+1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",NotGeoreferencedWarning)
        with rasterio.open(filename) as src:
            roi = Window(x,y,w,h).intersection(Window(0,0,src.width,src.height))
            ids = src.read(1,window=roi)
            if src.count!=1 or ids.min()<0 or ids.max()>12:
                raise ValueError(f"Unexpected detector assignment format in {filename.name}")
            if src.crs is not None and (src.crs!=crs or src.transform!=native):
                raise ValueError("Embedded detector position differs from official tile XML")
    use = native*Affine.translation(roi.col_off,roi.row_off)
    present = [int(x) for x in np.unique(ids) if x>0]
    fractions = np.zeros((12,*dimensions),dtype=np.float32)
    for detector in present:
        datum = np.where(ids>0,(ids==detector).astype(np.float32),np.nan)
        reproject(datum,fractions[detector-1],src_transform=use,src_crs=crs,src_nodata=np.nan,
                  dst_transform=aff,dst_crs=dst_crs,dst_nodata=0,resampling=Resampling.average)
    return fractions


def summarize():
    exact = {(p["area"],p["day"]):p for p in json.loads(INPUT.read_bytes())["pairs"] if p["status"]=="ok"}
    rows = []
    for scene in json.loads(RECEIPT.read_bytes())["scenes"]:
        key = scene["area"],scene["day"]
        s = exact[key]
        file = next(x["path"] for x in s["layers"] if x["band"]=="B04")
        with rasterio.open(ROOT/file) as ref:
            grid = ref.shape,ref.transform,ref.crs
        maps = {}
        n = {}
        for r in scene["masks"]:
            band = r["band"]
            maps[band] = f = load_fraction(r,geography(scene["tile_metadata"],BANDS[band]),grid)
            covered = f.sum(axis=0)>.999
            counts = {detector:int(((f[detector-1]>.999)&covered).sum()) for detector in range(1,13)
                      if (f[detector-1]>0).any()}
            n[band] = {"fully_covered":int(covered.sum()),"pure_detector_pixels":counts,
                       "mixed_30m_pixels":int((covered&(f.max(axis=0)<.999)).sum())}
        output = TARGET/f"{key[0]}_{key[1]}_fractions.npz"
        np.savez_compressed(output,**maps)
        result = {"area":key[0],"day":key[1],"sentinel":scene["sentinel"],"measurements":n,
                  "derived_fraction_path":output.relative_to(ROOT).as_posix(),"sha256":checksum(output)}
        rows.append(result)
        print(key,n,flush=True)
    write_json(RESULTS/"detector_native_footprint_development.json",{"scenes":rows})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("collect","score"))
    action = parser.parse_args().action
    collect() if action=="collect" else summarize()
