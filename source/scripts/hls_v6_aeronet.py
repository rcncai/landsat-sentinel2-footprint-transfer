"""Get independent near-overpass AERONET aerosol observations in the development areas."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
from io import StringIO
import json
import re

import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
import requests

from hls_v6_atmosphere import scene_inputs
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from scientific_replay import verify_source


URL = "https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3"
SITES = {"julich": ("FZJ-JOYCE", "HOPE-Krauthausen", "HOPE-Hambach"),
         "konz": ("NEON_KONZ", "Konza", "KONZA_EDC"),
         "cper": ("NEON-CPER",),
         "harv": ("NEON_Harvard", "Harvard_Forest", "NEON_HarvardForest")}
SAVE = R6 / "aeronet"


def window(path, center):
    plain = re.sub(r"(?i)<br\s*/?>", "\n", path.read_text(encoding="utf-8", errors="replace"))
    lines = plain.splitlines()
    header = next((i for i,line in enumerate(lines) if "Date(dd:mm:yyyy)" in line and "Time(hh:mm:ss)" in line), None)
    if header is None:
        return {}
    data = pd.read_csv(StringIO("\n".join(lines[header:])))
    utc = pd.to_datetime(data["Date(dd:mm:yyyy)"].astype(str)+" "+data["Time(hh:mm:ss)"].astype(str),
                         format="%d:%m:%Y %H:%M:%S", errors="coerce", utc=True)
    x = data[(utc-center).abs() <= timedelta(minutes=60)].copy()
    if x.empty:
        return {}
    def band(key):
        return pd.to_numeric(x[key], errors="coerce").where(lambda a:a > 0) if key in x else pd.Series(np.nan, index=x.index)
    exponent = band("440-870_Angstrom_Exponent")
    at_500 = band("AOD_500nm")
    at_550 = band("AOD_550nm")
    interpolated = at_550.fillna(at_500*(550/500)**(-exponent))
    if not interpolated.notna().any():
        return {}
    return {"n": int(interpolated.notna().sum()), "aod_550_median":float(interpolated.median()),
            "aod_550_range": [float(interpolated.min()), float(interpolated.max())],
            "median_angstrom_440_870":float(exponent.median()) if exponent.notna().any() else None}


def point(job):
    p,site = job
    stamp = pd.to_datetime(p["sentinel"].split(".")[3], format="%Y%jT%H%M%S", utc=True)
    correct = f"{p['area']}_{p['day']}_{site}"
    request = {"site": site, "year": stamp.year, "month": stamp.month, "day": stamp.day,
               "year2": stamp.year, "month2": stamp.month, "day2": stamp.day, "AVG": 10, "if_no_html": 1}
    result = {"area":p["area"], "date":p["day"], "station":site, "msi_start":stamp.isoformat(), "observations":[]}
    for key in ("AOD20", "AOD15"):
        path = SAVE / f"{correct}_{key}.txt"
        try:
            if not path.is_file():
                with requests.get(URL, params=request|{key:1}, timeout=(9, 23), stream=True) as reply:
                    reply.raise_for_status()
                    raw = reply.raw.read(1_000_001)
                    if len(raw) > 1_000_000:
                        raise IOError("AERONET service exceeded one-day read budget")
                    path.write_bytes(raw)
            values = window(path, stamp)
            result["observations"].append({"quality":key,"path":path.name,"sha256":sha256(path.read_bytes()).hexdigest(),
                                           "result":values})
            if values:
                break
        except (OSError, ValueError, requests.RequestException) as problem:
            result["observations"].append({"quality":key,"error":type(problem).__name__})
    return result


def collect():
    SAVE.mkdir(exist_ok=True)
    tasks = [(v,site) for v in scene_inputs() for site in SITES[v["area"]]]
    with ThreadPoolExecutor(max_workers=5) as pool:
        data = list(pool.map(point, tasks))
    write_json(RESULTS / "independent_near_overpass_aeronet.json",
               {"source": URL, "minutes_each_side": 60, "data": data})
    for row in data:
        for result in row["observations"]:
            if result.get("result"):
                print(row["area"], row["date"], row["station"], result["quality"], result["result"])
    print("checked scene-station requests",len(data))


def check_over_station():
    raw = json.loads((RESULTS/"independent_near_overpass_aeronet.json").read_bytes())["data"]
    products = json.loads((RESULTS/"same_msi_alternate_atmosphere_receipts.json").read_bytes())["pairs"]
    alt = {(p["area"],p["day"]):p for p in products if p["status"]=="ok"}
    native = {(p["area"],p["day"]):p for p in scene_inputs()}
    sites = {}
    for line in (R6/"aeronet_sites_v3_master.txt").read_text(encoding="utf8").splitlines():
        entry = line.split(",")
        if entry[0] in {item["station"] for item in raw}:
            sites[entry[0]] = (float(entry[1]),float(entry[2]))
    rows = []
    for record in raw:
        result = next((r for r in record["observations"] if r.get("result")),None)
        if result is None:
            continue
        p = record["area"],record["date"]
        x,y = sites[record["station"]]
        verify_source(SAVE/result["path"],result["sha256"])
        meter = next(r for r in alt[p]["layers"] if r["band"]=="AOT")
        masks = [next(q for q in native[p]["layers"] if q["side"]==side and q["band"]=="Fmask") for side in ("s","l")]
        arrays = []
        for idx, info in enumerate((meter,*masks)):
            filename = ROOT/info["path"]
            verify_source(filename,info["sha256"])
            with rasterio.open(filename) as raster:
                east,north = Transformer.from_crs(4326,raster.crs,always_xy=True).transform(x,y)
                offset = raster.index(east,north)
                if min(offset)<2 or offset[0]>=raster.height-2 or offset[1]>=raster.width-2:
                    arrays.append(None)
                    continue
                row,col = offset
                a = raster.read(1)[row-2:row+3,col-2:col+3]
                if idx==0:
                    eligible = (a!=raster.nodata)&(a>=0)
                    arrays.append(float(np.median(a[eligible])) if eligible.any() else None)
                else:
                    clear = (a & 63)==0
                    q = a[clear] >> 6
                    values, counts = np.unique(q,return_counts=True)
                    arrays.append({str(value):int(n) for value,n in zip(values,counts,strict=True)})
        altitude = result["result"]["aod_550_median"]
        aot, s, l = arrays
        rows.append({"area":p[0],"date":p[1],"site":record["station"],"direct_aeronet":altitude,
                     "source_quality":result["quality"],"sen2cor_stencil_median":aot,
                     "difference":None if aot is None else aot-altitude,"hls_qa_s30":s,"hls_qa_l30":l})
    write_json(RESULTS/"independent_aod_colocated_check.json",{"scope":"5 × 5 HLS pixels centered on independent photometer; angular and time support in original record",
               "paired_rows":rows})
    for row in rows:
        print(row["area"],row["date"],row["site"],row["direct_aeronet"],row["sen2cor_stencil_median"],row["hls_qa_s30"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check_over_station() if parser.parse_args().check else collect()
