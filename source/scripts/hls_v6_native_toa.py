"""Read small windows of the exact original MSI Level-1C red and narrow NIR."""

from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from xml.etree import ElementTree
import json

import numpy as np
import rasterio
from rasterio.transform import array_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds
import requests

from hls_v5_products import checksum
from hls_v6_aod_radiative import independent_dates
from hls_v6_atmosphere import path_for, scene_inputs
from hls_v6_inputs import R6, RESULTS, ROOT, write_json


BUCKET = "gcp-public-data-sentinel-2"
PUBLIC = f"https://storage.googleapis.com/{BUCKET}"
CATALOGUE = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
FOLDER = R6/"sentinel_l1c"
BANDS = {"B04":(3,10),"B8A":(8,20),"B09":(9,60),"B10":(10,60)}


def catalog(prefix, **extra):
    with requests.get(CATALOGUE,params={"prefix":prefix,"maxResults":250,
                                        "fields":"prefixes,items(name,size,crc32c,generation),nextPageToken"} | extra,
                      timeout=(8,25)) as reply:
        reply.raise_for_status()
        data = reply.json()
    if data.get("nextPageToken"):
        raise ValueError("Original source catalogue is ambiguous")
    return data


def find_l1c(pair):
    key = pair["area"],pair["day"]
    local = FOLDER/f"{key[0]}_{key[1]}_catalogue.json"
    if local.is_file():
        saved = json.loads(local.read_bytes())
        if set(BANDS) <= saved["exact_assets"].keys():
            return saved
    metadata = json.loads(path_for(pair,"stac.json").read_bytes())["properties"]
    s2,level,sensing,baseline,orbit,tile,_ = metadata["s2:product_uri"].split("_")
    if level!="MSIL2A" or tile[1:] != pair["sentinel"].split(".")[2][1:]:
        raise ValueError("Non-matching original Level-2A metadata")
    tile = tile[1:]
    branch = f"tiles/{tile[:2]}/{tile[2]}/{tile[3:]}/"
    imaging_prefix = f"{branch}{s2}_MSIL1C_{sensing}_"
    proposals = catalog(imaging_prefix,delimiter="/").get("prefixes",[])
    counterparts = [p for p in proposals if f"_{orbit}_T{tile}_" in p]
    if not counterparts:
        return None
    chosen = max(counterparts,key=lambda x:(f"_{baseline}_" in x,x))
    members = catalog(chosen+"GRANULE/").get("items",[])
    granules = {v["name"][len(chosen+"GRANULE/"):].split("/")[0] for v in members
                if "/IMG_DATA/" in v["name"] and v["name"].endswith(".jp2")}
    orbit_absolute = metadata["s2:datatake_id"].split("_")[2]
    matching = {v for v in granules if v.startswith(f"L1C_T{tile}_A{orbit_absolute}_")}
    if len(matching)!=1:
        raise ValueError(f"Ambiguous or mismatching L1C granule {key}: {granules}")
    subtree = chosen+"GRANULE/"+matching.pop()+"/IMG_DATA/"
    exact_assets = {}
    for band in BANDS:
        found = [x for x in members if x["name"].startswith(subtree) and x["name"].endswith(f"_{band}.jp2")]
        if len(found)!=1:
            raise ValueError(f"Expected exactly one {band} in {chosen}")
        exact_assets[band] = found[0] | {"url":PUBLIC+"/"+quote(found[0]["name"],safe="/")}
    result = {"l1c_safe":chosen.split("/")[-2],"s2_datatake_id":metadata["s2:datatake_id"],
              "xml":PUBLIC+"/"+quote(chosen+"MTD_MSIL1C.xml",safe="/"),
              "exact_assets":exact_assets}
    write_json(local,result)
    return result


def quantize(path):
    root = ElementTree.parse(path).getroot()
    values = [(x.tag.rsplit("}",1)[-1],x) for x in root.iter()]
    q = float(next(x.text.strip() for k,x in values if k == "QUANTIFICATION_VALUE"))
    offsets = {int(x.attrib["band_id"]):float(x.text.strip()) for k,x in values if k=="RADIO_ADD_OFFSET"}
    if q != 10_000 or set(b for b,_ in BANDS.values()) - offsets.keys():
        raise ValueError("Unexpected Sentinel L1C radiometric definition or unavailable band offsets")
    return {band:(q,offsets[b]) for band,(b,_) in BANDS.items()}


def band_window(asset,grid,out,band,convert):
    src_url = asset["url"]+f"?generation={asset['generation']}"
    if out.is_file():
        return {"status":"ok","source":src_url,"band":band,"sha256":checksum(out),
                "path":out.relative_to(ROOT).as_posix(),"bytes":out.stat().st_size}
    destination_shape,destination_transform,destination_crs = grid
    bbox = array_bounds(*destination_shape,destination_transform)
    q, offset = convert
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT="30",
                      GDAL_HTTP_CONNECTTIMEOUT="9",GDAL_HTTP_MAX_RETRY="1",
                      CPL_VSIL_CURL_CHUNK_SIZE="32768",GDAL_NUM_THREADS="2",
                      GDAL_HTTP_MULTIRANGE="SERIAL"):
        with rasterio.open(src_url) as src:
            expected = BANDS[band][1]
            if src.crs is None or not np.allclose(src.res,(expected,expected),atol=1e-6,rtol=0):
                raise ValueError(f"Invalid L1C native spatial reference {src.crs}, {src.res}")
            w = from_bounds(*transform_bounds(destination_crs,src.crs,*bbox),transform=src.transform)
            col,row = int(np.floor(w.col_off))-1,int(np.floor(w.row_off))-1
            width,height = int(np.ceil(w.col_off+w.width))+1-col,int(np.ceil(w.row_off+w.height))+1-row
            crop = Window(col,row,width,height).intersection(Window(0,0,src.width,src.height))
            info = {"native_shape":list(src.shape),"window":[int(v) for v in crop.flatten()],
                    "native_pixel_m":expected,"asset_generation":asset["generation"],
                    "source_size":int(asset["size"]),"source_crc32c":asset["crc32c"]}
            x = src.read(1,window=crop)
            reflectance = np.where((x>0)&(x<65_535),(x.astype(np.float32)+offset)/q,-9999.)
            y = np.full(destination_shape,-9999.,np.float32)
            reproject(reflectance,y,src_transform=src.window_transform(crop),src_crs=src.crs,src_nodata=-9999,
                      dst_transform=destination_transform,dst_crs=destination_crs,dst_nodata=-9999,
                      resampling=Resampling.average)
    if np.sum(y != -9999) < 50:
        raise ValueError("Native TOA crop contains insufficient valid support")
    temporary = out.with_suffix(".part.tif")
    with rasterio.open(temporary,"w",driver="GTiff",height=destination_shape[0],width=destination_shape[1],
                       count=1,crs=destination_crs,transform=destination_transform,dtype="float32",nodata=-9999,
                       compress="deflate") as saved:
        saved.write(y,1)
        saved.update_tags(**{k:json.dumps(v) for k,v in info.items()})
    temporary.replace(out)
    return {"status":"ok","source":src_url,"band":band,"sha256":checksum(out),
            "path":out.relative_to(ROOT).as_posix(),"bytes":out.stat().st_size}


def capture(setting):
    key = setting["area"],setting["day"]
    row = {k:setting[k] for k in ("area","day","sentinel","landsat")}
    try:
        original = find_l1c(setting)
        if original is None:
            return row|{"status":"no_exact_public_match"}
        row |= original
        xml = FOLDER/f"{key[0]}_{key[1]}_mtd.xml"
        if not xml.is_file():
            with requests.get(original["xml"],timeout=(8,17),stream=True) as reply:
                reply.raise_for_status()
                raw = reply.raw.read(2_000_001)
            if len(raw)>2_000_000:
                raise ValueError("Unexpected size of original L1C product metadata")
            xml.write_bytes(raw)
        scale = quantize(xml)
        row |= {"native_xml":{"path":xml.relative_to(ROOT).as_posix(),"sha256":checksum(xml),"scale":scale}}
        example = next(x for x in setting["layers"] if x["side"]=="s" and x["band"]=="B04")
        with rasterio.open(ROOT/example["path"]) as ref:
            grid = ref.shape,ref.transform,ref.crs
        row["layers"] = [band_window(original["exact_assets"][b],grid,FOLDER/f"{key[0]}_{key[1]}_{b}.tif",b,scale[b])
                         for b in BANDS]
        return row|{"status":"ok"}
    except (OSError,ValueError,requests.RequestException,rasterio.errors.RasterioError) as exc:
        return row|{"status":"read_failed","message":str(exc)[:500]}


def collect():
    FOLDER.mkdir(exist_ok=True)
    ground = independent_dates()
    targets = [s for s in scene_inputs() if (s["area"],s["day"]) in ground]
    window_receipts = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        for result in executor.map(capture,targets):
            window_receipts.append(result)
            print(result["area"],result["day"],result["status"],result.get("message",""),flush=True)
            write_json(RESULTS/"native_msi_l1c_receipts.json",{"source":PUBLIC,"pairs":window_receipts})
    print("Native satellite acquisitions with both real band windows:",sum(x["status"]=="ok" for x in window_receipts))


if __name__=="__main__":
    collect()
