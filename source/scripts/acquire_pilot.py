"""Acquire only the named public files needed for the SWOT and DEM feasibility tests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
import time
from zipfile import ZipFile

import requests


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RECEIPTS = ROOT / "data" / "receipts"
HYDROCRON = "https://soto.podaac.earthdatacloud.nasa.gov/hydrocron/v1/timeseries"
COP_TIMESTAMP = "AWS public GLO-30 COG instance, pinned by checksum"
COP_URL = (
    "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N39_00_W106_00_DEM/"
    "Copernicus_DSM_COG_10_N39_00_W106_00_DEM.tif"
)
LIDAR_URL = (
    "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/CO_DRCOG_2020_B20/"
    "TIFF/USGS_1M_13_x47y441_CO_DRCOG_2020_B20.tif"
)
GAUGE_URL = "https://zenodo.org/api/records/20781336/files/global_lake_gauge_data.zip/content"
HALF_URL = "https://zenodo.org/api/records/20782248"
GOLDEN_ROI = (-105.311, 39.759, -105.246, 39.808)
WORLDCOVER_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_N39W108_Map.tif"
)
FABDEM_URL = (
    "https://data.bris.ac.uk/datasets/s5hqmjcdj8yo2ibzi9b4ew3sn/"
    "N30W110-N40W100_FABDEM_V1-2.zip"
)
CANOPY_URL = (
    "https://libdrive.ethz.ch/index.php/s/cO8or7iOe5dT2Rt/download?path=%2F3deg_cogs"
    "&files=ETH_GlobalCanopyHeight_10m_2020_N39W108_Map.tif"
)


def request(url, headers=None, params=None, stream=False):
    for attempt in range(4):
        try:
            response = requests.get(url, headers=headers, params=params, stream=stream, timeout=(15, 90))
            if response.status_code in {429, 500, 502, 503, 504} and attempt < 3:
                response.close()
                time.sleep(2 ** (attempt + 1))
                continue
            response.raise_for_status()
            return response
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"Failed to fetch {url}")


def receipt_path(path):
    original = RECEIPTS / (path.name + ".json")
    if original.is_file():
        relative = path.relative_to(ROOT).as_posix()
        saved = json.loads(original.read_text(encoding="utf-8"))
        if saved["local_path"] != relative:
            suffix = sha256(relative.encode("utf-8")).hexdigest()[:20]
            return RECEIPTS / f"{path.name}.{suffix}.json"
    return original


def receipt(path, url, doi, version, license_text, role, notes):
    with path.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    entry = {
        "asset": path.stem,
        "local_path": path.relative_to(ROOT).as_posix(),
        "source_url": url,
        "doi_or_catalog": doi,
        "version": version,
        "license": license_text,
        "role": role,
        "bytes": path.stat().st_size,
        "sha256": digest,
        "accessed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notes": notes,
    }
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    out = receipt_path(path)
    tmp = out.with_suffix(".json.part")
    tmp.write_text(json.dumps(entry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    print(f"{entry['local_path']}: {entry['bytes']:,} bytes, SHA-256 {digest}", flush=True)


def verified_cache(path):
    sidecar = receipt_path(path)
    if not path.is_file() or not sidecar.is_file():
        return False
    saved = json.loads(sidecar.read_text(encoding="utf-8"))
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != saved["sha256"]:
            raise IOError(f"Cached asset does not match its receipt: {path}")
    print(f"verified cached {path.name}", flush=True)
    return True


def download(path, url, *, maximum, expected_size=None, expected_md5=None):
    temporary = path.with_suffix(path.suffix + ".part")
    with request(url, stream=True) as response, temporary.open("wb") as out:
        count = 0
        for chunk in response.iter_content(1 << 20):
            count += len(chunk)
            if count > maximum:
                raise ValueError(f"Download exceeds predefined byte limit: {url}")
            out.write(chunk)
    if expected_size is not None and count != expected_size:
        raise IOError(f"Incomplete download of {url}: {count} bytes")
    if expected_md5:
        with temporary.open("rb") as stream:
            if file_digest(stream, "md5").hexdigest() != expected_md5:
                raise IOError(f"Publisher checksum mismatch: {url}")
    temporary.replace(path)


def swot_pilot():
    output = RAW / "swot"
    output.mkdir(parents=True, exist_ok=True)
    gauge = output / "global_lake_gauge_v1.zip"
    if not verified_cache(gauge):
        download(gauge, GAUGE_URL, maximum=141_000_000, expected_size=135_341_847,
                 expected_md5="09e8372a64b67c4514fda2f5d5610659")
        receipt(gauge, GAUGE_URL, "10.5281/zenodo.20781336", "1.0", "CC BY 4.0; check origin terms by country",
                "in-situ reference archive", "Role assignment before any lake-level error analysis")

    half_meta = request(HALF_URL).json()
    half_file = next(file for file in half_meta["files"] if file["key"].endswith(".zip"))
    source = half_file["links"]["self"]
    archive = output / "half_v1_source.zip"
    if not verified_cache(archive):
        download(archive, source, maximum=5_000_000, expected_size=half_file["size"],
                 expected_md5=half_file["checksum"].removeprefix("md5:"))
        receipt(archive, source, "10.5281/zenodo.20782248", "1.0", "MIT per author repository",
                "published comparator code", "Archive only; read code before using it")

    checks = {
        "lake_example": {
            "feature": "PriorLake",
            "feature_id": "6350036102",
            "start_time": "2024-07-20T00:00:00Z",
            "end_time": "2024-08-04T00:00:00Z",
            "collection_name": "SWOT_L2_HR_LakeSP_D",
            "fields": "lake_id,time_str,wse,area_total,quality_f,collection_shortname,crid,PLD_version,range_start_time",
        },
        "river_example": {
            "feature": "Reach",
            "feature_id": "57203000041",
            "start_time": "2026-04-19T00:00:00Z",
            "end_time": "2026-04-20T00:00:00Z",
            "collection_name": "SWOT_L2_HR_RiverSP_D",
            "fields": "reach_id,time_str,wse,slope,collection_shortname",
            "node_fields": "node_id,time_str,wse,wse_sm,node_q,geometry",
        },
    }
    for name, query in checks.items():
        csv_path = output / f"{name}.csv"
        if verified_cache(csv_path):
            continue
        result = request(HYDROCRON, params={**query, "output": "csv"})
        payload = result.json()
        if payload["hits"] <= 0 or not payload["results"]["csv"]:
            raise RuntimeError(f"Hydrocron has no records for example: {name}")
        csv_path.write_bytes(payload["results"]["csv"].encode("utf-8"))
        receipt(csv_path, result.url, "https://podaac.github.io/hydrocron/", query["collection_name"],
                "NASA Earthdata open access", "API schema and data integrity check", f"{payload['hits']} rows")


def dem_pilot():
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    output = RAW / "dem"
    output.mkdir(parents=True, exist_ok=True)
    cop = output / "cop30_n39w106.tif"
    if not verified_cache(cop):
        download(cop, COP_URL, maximum=90_000_000)
        with rasterio.open(cop) as raster:
            if raster.crs.to_epsg() != 4326 or raster.count != 1 or raster.width < 1500:
                raise ValueError("Unexpected Copernicus raster grid")
            pixel_value = raster.read(1, window=((700, 702), (700, 702)))
            if pixel_value.size != 4:
                raise ValueError("Copernicus file cannot be read")
        receipt(cop, COP_URL, "https://registry.opendata.aws/copernicus-dem/", COP_TIMESTAMP,
                "COP-DEM-GLO-30-F; attribution applies", "satellite elevation input", "EGM2008 orthometric metres")

    lidar = output / "3dep_golden_co_1m_crop.tif"
    if verified_cache(lidar):
        return
    roi = GOLDEN_ROI
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MAX_RETRY="2"):
        with rasterio.open(f"/vsicurl/{LIDAR_URL}") as raster:
            native_bounds = transform_bounds("EPSG:4326", raster.crs, *roi, densify_pts=21)
            window = from_bounds(*native_bounds, transform=raster.transform).round_offsets().round_lengths()
            data = raster.read(1, window=window, masked=True)
            if data.size == 0 or data.count() < 0.9 * data.size:
                raise ValueError(f"Reference coverage is incomplete: {data.count()}/{data.size}")
            profile = raster.profile.copy()
            profile.update(width=data.shape[1], height=data.shape[0],
                           transform=raster.window_transform(window), compress="deflate", predictor=3)
            temp = lidar.with_suffix(".part.tif")
            with rasterio.open(temp, "w", **profile) as out:
                out.write(data.filled(raster.nodata), 1)
                out.update_tags(**raster.tags())
            temp.replace(lidar)
    receipt(lidar, LIDAR_URL, "ScienceBase 620de543d34e6c7e83baa08e", "CO_DRCOG_2020_B20; USGS publication 2022-02-10",
            "USGS public domain", "independent airborne terrain reference", f"1 m native-resolution crop {roi}; NAVD88 metres")


def acquire_grid(name, max_bytes, reference):
    path = RAW / "dem" / name
    if not verified_cache(path):
        url = f"https://cdn.proj.org/{name}"
        download(path, url, maximum=max_bytes)
        receipt(path, url, "https://cdn.proj.org/", reference, "open PROJ datum grid from NOAA/NGA",
                "vertical transformation", "Source grid stored intact")


def worldcover_crop():
    import rasterio
    from rasterio.windows import from_bounds

    path = RAW / "dem" / "worldcover_golden_10m_crop.tif"
    if verified_cache(path):
        return
    bounds = tuple(value + margin for value, margin in zip(GOLDEN_ROI, (-0.002, -0.002, 0.002, 0.002)))
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="35", GDAL_HTTP_MAX_RETRY="2"):
        with rasterio.open(f"/vsicurl/{WORLDCOVER_URL}") as source:
            window = from_bounds(*bounds, transform=source.transform).round_offsets().round_lengths()
            data = source.read(1, window=window)
            profile = source.profile.copy()
            profile.update(width=data.shape[1], height=data.shape[0], transform=source.window_transform(window),
                           compress="deflate")
            with rasterio.open(path, "w", **profile) as out:
                out.write(data, 1)
    receipt(path, WORLDCOVER_URL, "10.5281/zenodo.7254221", "WorldCover 2021 v200", "CC BY 4.0",
            "land cover stratification", "Native 10 m angular grid crop")


def fabdem_tile():
    import fsspec
    import rasterio

    path = RAW / "dem" / "fabdem_n39w106.tif"
    if verified_cache(path):
        return
    temporary = path.with_suffix(".part.tif")
    with fsspec.open(FABDEM_URL, mode="rb", block_size=1 << 20) as remote:
        with ZipFile(remote) as archive:
            name = "N39W106_FABDEM_V1-2.tif"
            member = next(item for item in archive.infolist() if Path(item.filename).name == name)
            if member.file_size > 90_000_000:
                raise ValueError(f"Unexpected FABDEM tile size: {member.file_size}")
            with archive.open(member) as source, temporary.open("wb") as out:
                shutil.copyfileobj(source, out, length=1 << 20)
    with rasterio.open(temporary) as source:
        if source.crs.to_epsg() != 4326 or source.width != 3600:
            raise ValueError("Unexpected FABDEM raster grid")
    temporary.replace(path)
    receipt(path, FABDEM_URL, "10.5523/bris.s5hqmjcdj8yo2ibzi9b4ew3sn", "FABDEM V1-2",
            "CC BY-NC-SA 4.0", "strong product comparator", f"One archived member {name}; EGM2008 metres")


def dem_auxiliary():
    with ThreadPoolExecutor(max_workers=4) as executor:
        jobs = [
            executor.submit(acquire_grid, "us_noaa_g2018u0.tif", 50_000_000, "NOAA GEOID18 for CONUS"),
            executor.submit(acquire_grid, "us_nga_egm08_25.tif", 100_000_000, "NGA EGM2008 2.5 arc minutes"),
            executor.submit(worldcover_crop),
            executor.submit(fabdem_tile),
        ]
        for job in jobs:
            job.result()


def canopy_crop():
    import rasterio
    from rasterio.windows import from_bounds

    path = RAW / "dem" / "canopy_eth_golden_10m_crop.tif"
    if verified_cache(path):
        return
    bounds = tuple(value + margin for value, margin in zip(GOLDEN_ROI, (-0.003, -0.003, 0.003, 0.003)))
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="35", GDAL_HTTP_MAX_RETRY="2"):
        with rasterio.open(f"/vsicurl/{CANOPY_URL}") as source:
            if source.crs.to_epsg() != 4326:
                raise ValueError("Unexpected ETH canopy CRS")
            window = from_bounds(*bounds, transform=source.transform).round_offsets().round_lengths()
            data = source.read(1, window=window, masked=True)
            if not data.count() or data.max() <= 2:
                raise ValueError("ETH canopy crop does not cover the study area")
            profile = source.profile.copy()
            profile.update(width=data.shape[1], height=data.shape[0], transform=source.window_transform(window),
                           compress="deflate")
            with rasterio.open(path, "w", **profile) as out:
                out.write(data, 1, masked=True)
    receipt(path, CANOPY_URL, "10.3929/ethz-b-000609802", "ETH Global Canopy Height 2020 v1", "CC BY 4.0",
            "GEDI/Sentinel-2 canopy height predictor", "Native 10 m angular grid crop")


def write_manifest():
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(RECEIPTS.glob("*.json"))]
    if not rows:
        raise RuntimeError("No source data receipts")
    with (ROOT / "DATA_MANIFEST.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("swot", "dem", "dem_aux", "canopy", "manifest"))
    args = parser.parse_args()
    if args.action == "swot":
        swot_pilot()
    elif args.action == "dem":
        dem_pilot()
    elif args.action == "dem_aux":
        dem_auxiliary()
    elif args.action == "canopy":
        canopy_crop()
    else:
        write_manifest()


if __name__ == "__main__":
    main()
