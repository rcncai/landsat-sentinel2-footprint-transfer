"""Stage actual two-GOES land-temperature pixels and independent SURFRAD minutes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import gettempdir
from xml.etree import ElementTree

import h5py
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
import requests

from acquire_pilot import RAW, ROOT, download, receipt, request, verified_cache, write_manifest


PRODUCT = "ABI-L2-LSTC"
SURFRAD = "https://gml.noaa.gov/aftp/data/radiation/surfrad"
NOAA_LST = "https://www.star.nesdis.noaa.gov/goesr/product_land_lst.php"
NOAA_STATIONS = "https://gml.noaa.gov/grad/surfrad/sitepage.html"
SITES = {"dra": (36.62373, -116.01947, .966), "fpk": (48.30783, -105.10170, .979)}
BLIND = {"sxf": (43.73403, -96.62328), "bon": (40.05192, -88.37309), "tbl": (40.12498, -105.23680)}
NEON_GEOMETRY = {"JORN": (32.59069, -106.84254), "SRER": (31.91068, -110.83549)}
DATES = pd.date_range("2024-06-01", "2024-07-19", freq="3D", tz="UTC")
HOURS = (2, 6, 10, 14, 16, 18, 20, 22)
DEST = RAW / "goes_land_heat"
CATALOG = ROOT / "data/catalog/goes_land_heat_inputs.json"
TIME = re.compile(r"_s(\d{13})\d_e(\d{13})\d_")
CACHE_ID = sha256(json.dumps([str(ROOT), PRODUCT, SITES, BLIND, NEON_GEOMETRY]).encode()).hexdigest()[:16]
TEMP_SCENES = Path(gettempdir()) / f"codex-goes-land-heat-{CACHE_ID}"


def archive(satellite):
    return f"https://noaa-goes{satellite}.s3.amazonaws.com"


def station_url(station, day):
    return f"{SURFRAD}/{station}/{day.year}/{station}{day.strftime('%y%j')}.dat"


def station_file(job):
    station, day = job
    url = station_url(station, day)
    path = DEST / url.rsplit("/", 1)[-1]
    if not verified_cache(path):
        download(path, url, maximum=2_000_000)
        with path.open(encoding="ascii") as reader:
            header = next(reader).strip()
            next(reader)
            first = next(reader).split()
        if len(first) != 48 or first[:2] != [str(day.year), str(day.dayofyear)]:
            raise ValueError(f"Unexpected native SURFRAD header for {path.name}")
        receipt(path, url, NOAA_STATIONS, "SURFRAD minute version 1", "NOAA public data",
                "Independent radiation development reference", f"Original daily 1-minute observations; {header}")
    return {"station": station, "day": day.date().isoformat(), "path": path.relative_to(ROOT).as_posix(), "source": url}


def list_products(satellite, stamp):
    prefix = f"{PRODUCT}/{stamp.year}/{stamp.dayofyear:03d}/{stamp.hour:02d}/"
    with request(archive(satellite), params={"list-type": 2, "prefix": prefix}) as response:
        tree = ElementTree.fromstring(response.content)
    items = []
    for obj in tree.findall("{*}Contents"):
        key = obj.findtext("{*}Key")
        fields = TIME.search(key)
        if fields and key.endswith(".nc"):
            start, end = [pd.to_datetime(raw, format="%Y%j%H%M%S", utc=True) for raw in fields.groups()]
            size = int(obj.findtext("{*}Size"))
            items.append({"key": key, "bytes": size, "etag": obj.findtext("{*}ETag"), "start_key": start, "end_key": end})
    return items


def list_product(satellite, stamp):
    return min(list_products(satellite, stamp),
               key=lambda obj: (abs((obj["start_key"] - stamp).total_seconds()), obj["key"]), default=None)


def scalar(attrs, field, default=None):
    value = attrs.get(field, default)
    return np.asarray(value).item()


def values(data, region):
    raw = data[region]
    fill = scalar(data.attrs, "_FillValue", None)
    scale = scalar(data.attrs, "scale_factor", 1.)
    offset = scalar(data.attrs, "add_offset", 0.)
    return np.where(raw == fill, np.nan, raw * scale + offset)


def extract(image, source):
    attrs = image["goes_imager_projection"].attrs
    longitude = float(scalar(attrs, "longitude_of_projection_origin"))
    height = float(scalar(attrs, "perspective_point_height"))
    semimajor = float(scalar(attrs, "semi_major_axis"))
    semiminor = float(scalar(attrs, "semi_minor_axis"))
    crs = CRS.from_proj4(f"+proj=geos +h={height} +lon_0={longitude} +a={semimajor} +b={semiminor} +sweep=x +units=m")
    forward = Transformer.from_crs(4326, crs, always_xy=True)
    inverse = Transformer.from_crs(crs, 4326, always_xy=True)
    x_rad, y_rad = (values(image[key], slice(None)) for key in ("x", "y"))
    start, end = (pd.Timestamp(scalar(image.attrs, key).decode("ascii")) for key in ("time_coverage_start", "time_coverage_end"))
    if abs((start - source["start_key"]).total_seconds()) > 1.2 or abs((end - source["end_key"]).total_seconds()) > 1.2:
        raise ValueError("ABI timestamps disagree with S3 object name")
    records, coverage = [], {}
    for site, (lat, lon, *_) in {**SITES, **BLIND, **NEON_GEOMETRY}.items():
        x, y = np.asarray(forward.transform(lon, lat)) / height
        spacing_x, spacing_y = np.abs(np.diff(x_rad)).mean(), np.abs(np.diff(y_rad)).mean()
        if not (x_rad.min() - spacing_x / 2 <= x <= x_rad.max() + spacing_x / 2 and
                y_rad.min() - spacing_y / 2 <= y <= y_rad.max() + spacing_y / 2):
            coverage[site] = False
            continue
        coverage[site] = True
        if site not in SITES:
            continue
        row, col = int(np.argmin(np.abs(y_rad-y))), int(np.argmin(np.abs(x_rad-x)))
        rr = np.arange(max(row - 1, 0), min(row + 2, len(y_rad)))
        cc = np.arange(max(col - 1, 0), min(col + 2, len(x_rad)))
        window = (slice(rr[0], rr[-1] + 1), slice(cc[0], cc[-1] + 1))
        lst, dqf, pqi = [values(image[key], window) for key in ("LST", "DQF", "PQI")]
        px, py = np.meshgrid(x_rad[cc] * height, y_rad[rr] * height)
        lons, lats = inverse.transform(px, py)
        for i, line in enumerate(rr):
            for j, sample in enumerate(cc):
                records.append({"station": site, "x_index": int(sample), "y_index": int(line), "x_offset": int(sample-col),
                                "y_offset": int(line-row), "pixel_lon": float(lons[i,j]), "pixel_lat": float(lats[i,j]),
                                "lst_k": float(lst[i,j]), "dqf": float(dqf[i,j]), "pqi": float(pqi[i,j])})
    return records, {"scan_start": start.isoformat(), "scan_end": end.isoformat(), "projection_lon": longitude,
                     "full_native_grid": [len(y_rad), len(x_rad)], "native_angular_pixel_rad": [spacing_x, spacing_y],
                     "science_object": scalar(image.attrs, "dataset_name", b"").decode("ascii"), "coverage": coverage}


def scene(job):
    satellite, stamp = job
    task = {"satellite": satellite, "request_hour": stamp.isoformat()}
    cached = TEMP_SCENES / f"{satellite}-{stamp.strftime('%Y%j%H')}.json"
    if cached.is_file():
        return tuple(json.loads(cached.read_text(encoding="ascii")))
    source = list_product(satellite, stamp)
    if source is None:
        return {**task, "status": "no_original_scene"}, []
    output = crop_original(satellite, source, stamp)
    pending = cached.with_suffix(".part")
    pending.write_text(json.dumps(output), encoding="ascii")
    pending.replace(cached)
    return output


def crop_original(satellite, source, stamp):
    url = f"{archive(satellite)}/{source['key']}"
    if source["bytes"] > 12_000_000:
        raise ValueError(f"Unexpectedly large original CONUS NetCDF: {source['bytes']} bytes")
    with request(url) as response:
        raw = response.content
    if len(raw) != source["bytes"]:
        raise OSError(f"Incomplete original NetCDF for {source['key']}")
    with h5py.File(BytesIO(raw)) as image:
        rows, run = extract(image, source)
    task = {
        "satellite": satellite, "request_hour": stamp.isoformat(), "status": "cropped",
        "source_url": url, "source_etag": source["etag"], "original_bytes": source["bytes"],
        "original_sha256": sha256(raw).hexdigest(), "access": "original_netcdf_in_memory", **run,
    }
    return task, [{**row, "satellite": satellite, "request_hour": task["request_hour"], "scan_start": run["scan_start"],
                   "scan_end": run["scan_end"], "projection_lon": run["projection_lon"], "source_url": url} for row in rows]


def blind_catalog(dates, scene_meta):
    status = {}
    for site in BLIND:
        selected = [dates[0], dates[-1]]
        files = {}
        for day in selected:
            url = station_url(site, day)
            with requests.head(url, allow_redirects=True, timeout=20) as response:
                files[day.date().isoformat()] = {"status": response.status_code, "length_header": response.headers.get("Content-Length"), "url": url}
        status[site] = {"independent_reference_headers_only": files,
                        "geometric_scene_counts": {str(sat): sum(meta["satellite"] == sat and bool(meta.get("coverage", {}).get(site))
                                                                  for meta in scene_meta) for sat in (16,18)}}
    for site, (lat, lon) in NEON_GEOMETRY.items():
        status[site] = {"site_approximate_lat_lon": [lat, lon], "net_radiation_source": "NEON DP1.00023.001",
                        "geometric_scene_counts": {str(sat): sum(meta["satellite"] == sat and bool(meta.get("coverage",{}).get(site))
                                                                  for meta in scene_meta) for sat in (16,18)}}
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", help="Stage two dated sample hours in an isolated output directory.")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    section = DEST / "probe" if args.probe else DEST
    section.mkdir(parents=True, exist_ok=True)
    TEMP_SCENES.mkdir(parents=True, exist_ok=True)
    days = DATES[:2] if args.probe else DATES
    hours = (14,18) if args.probe else HOURS
    pixels = section / "native_lst_pixels.parquet"
    report_path = section / "input_probe.json" if args.probe else CATALOG
    if verified_cache(pixels) and report_path.is_file():
        return
    jobs = [(satellite, day + pd.Timedelta(hours=hour)) for day in days for hour in hours for satellite in (16,18)]
    with ThreadPoolExecutor(max_workers=10) as pool:
        station_futures = pool.map(station_file, [(station, day) for day in days for station in SITES])
        got = []
        for result in pool.map(scene, jobs):
            got.append(result)
            if len(got) % 32 == 0:
                print(f"Read {len(got)} of {len(jobs)} scheduled object cuts", flush=True)
        station_assets = list(station_futures)
    all_rows = [row for _, piece in got for row in piece]
    if not all_rows:
        raise ValueError("The documented product did not yield station-pixel cuts")
    pd.DataFrame(all_rows).to_parquet(pixels, index=False)
    metadata = [item for item,_ in got]
    report = {"product": PRODUCT, "scene_records": metadata, "ground_files": station_assets,
              "external_numeric_reference_read": False, "station_development_attributes_lat_lon_epsilon": SITES,
              "blind_external_coverage": blind_catalog(days, metadata)}
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    receipt(pixels, "https://registry.opendata.aws/noaa-goes/", NOAA_LST, "2024 original LSTC indexed 3×3 station crops", "NOAA public data",
            "Paired native geostationary temperature and quality values", f"Individual original objects and ETags in {report_path.relative_to(ROOT).as_posix()}")
    write_manifest()
    print(f"{sum(item['status']=='cropped' for item in metadata)} scenes, {len(all_rows)} native pixel rows, {len(station_assets)} raw SURFRAD files", flush=True)
    print(report["blind_external_coverage"], flush=True)


if __name__ == "__main__":
    main()
