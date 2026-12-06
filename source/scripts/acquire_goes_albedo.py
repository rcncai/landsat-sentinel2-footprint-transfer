"""Read small site windows from the public NOAA ABI albedo and BRF archives."""

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO, RawIOBase
import json
from pathlib import Path
from xml.etree import ElementTree

import h5py
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
import requests

from acquire_goes_land_heat import BLIND, SITES, TIME, archive, scalar, values
from acquire_pilot import RAW, request


DEST = RAW / "albedo_transitions"
SITES = {"fpk": SITES["fpk"][:2], "sxf": BLIND["sxf"]}
REFLECTIVE = (1, 2, 3, 5, 6)
CHANNELS = {"LSA": ("LSA", "DQF"), "BRF": (*[f"BRF{n}" for n in REFLECTIVE], "DQF"),
            "MCMIP": tuple(k for n in REFLECTIVE for k in (f"CMI_C{n:02d}", f"DQF_C{n:02d}")),
            "ACM": ("BCM", "DQF"), "AOD": ("AOD", "DQF")}


class SceneRanges(RawIOBase):
    """Bounded, version-pinned reads for chunked public NetCDF images."""

    block_size = 1 << 19

    def __init__(self, url, etag, size):
        super().__init__()
        self.url, self.etag, self.size = url, etag, size
        self.position = 0
        self.blocks = OrderedDict()
        self.receipts = {}
        self.http = requests.Session()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        start = (0, self.position, self.size)[whence]
        target = start + offset
        if target < 0:
            raise OSError("Invalid negative offset in the NOAA source")
        self.position = target
        return target

    def block(self, index):
        if index not in self.blocks:
            start = index * self.block_size
            stop = min(self.size, start + self.block_size) - 1
            headers = {"Range": f"bytes={start}-{stop}", "If-Match": self.etag, "Accept-Encoding": "identity"}
            with self.http.get(self.url, headers=headers, timeout=(8, 18)) as response:
                wanted = f"bytes {start}-{stop}/{self.size}"
                if response.status_code != 206 or response.headers.get("Content-Range") != wanted:
                    raise OSError(f"Unexpected range response for {wanted}: HTTP {response.status_code}")
                raw = response.content
            if len(raw) != stop-start+1:
                raise OSError("Incomplete NOAA original byte range")
            self.receipts[index] = sha256(raw).hexdigest()
            self.blocks[index] = raw
            if len(self.blocks) > 24:
                self.blocks.popitem(last=False)
        self.blocks.move_to_end(index)
        return self.blocks[index]

    def readinto(self, buffer):
        output = memoryview(buffer).cast("B")
        remaining = min(len(output), self.size-self.position)
        written = 0
        while remaining > 0:
            index, offset = divmod(self.position, self.block_size)
            data = self.block(index)
            length = min(remaining, len(data)-offset)
            output[written:written+length] = data[offset:offset+length]
            written += length
            self.position += length
            remaining -= length
        return written

    def close(self):
        self.http.close()
        super().close()


def find_object(product, satellite, stamp, sector):
    prefix = f"ABI-L2-{product}{sector}/{stamp.year}/{stamp.dayofyear:03d}/{stamp.hour:02d}/"
    with request(archive(satellite), params={"list-type": 2, "prefix": prefix, "max-keys": 2}) as response:
        index = ElementTree.fromstring(response.content)
    records = []
    for item in index.findall("{*}Contents"):
        key = item.findtext("{*}Key")
        timed = TIME.search(key)
        if timed and key.endswith(".nc"):
            start, end = [pd.to_datetime(v, format="%Y%j%H%M%S", utc=True) for v in timed.groups()]
            records.append((start, end, key, int(item.findtext("{*}Size")), item.findtext("{*}ETag")))
    return min(records, default=None)


def sample_file(image, product, sample_channels=None):
    mapping = image["goes_imager_projection"].attrs
    longitude = scalar(mapping, "longitude_of_projection_origin")
    height = scalar(mapping, "perspective_point_height")
    axes = (scalar(mapping, "semi_major_axis"), scalar(mapping, "semi_minor_axis"))
    crs = CRS.from_proj4(f"+proj=geos +h={height} +lon_0={longitude} +a={axes[0]} +b={axes[1]} +sweep=x +units=m")
    forward = Transformer.from_crs(4326, crs, always_xy=True)
    inverse = Transformer.from_crs(crs, 4326, always_xy=True)
    x, y = [values(image[key], slice(None)) for key in ("x", "y")]
    rows = []
    for site, (lat, lon) in SITES.items():
        gx, gy = np.asarray(forward.transform(lon, lat)) / height
        if not (x.min()-.000028 <= gx <= x.max()+.000028 and y.min()-.000028 <= gy <= y.max()+.000028):
            continue
        c, r = int(np.argmin(np.abs(x-gx))), int(np.argmin(np.abs(y-gy)))
        r0, c0, r1, c1 = max(0, r-1), max(0, c-1), min(len(y), r+2), min(len(x), c+2)
        window = (slice(r0, r1), slice(c0, c1))
        sampled = {channel: values(image[channel], window) for channel in (sample_channels or CHANNELS[product])}
        mx, my = np.meshgrid(x[c0:c1] * height, y[r0:r1] * height)
        lons, lats = inverse.transform(mx, my)
        for i, j in np.ndindex(lons.shape):
            record = {"site": site, "row_offset": r0+i-r, "col_offset": c0+j-c,
                      "pixel_lat": float(lats[i, j]), "pixel_lon": float(lons[i, j])}
            for channel, data in sampled.items():
                record[channel] = float(data[i, j]) if np.isfinite(data[i, j]) else None
            rows.append(record)
    return rows


def inspect(image, product, start, end, key, sample_channels=None):
    clocks = {name: pd.Timestamp(scalar(image.attrs, f"time_coverage_{name}").decode("ascii")) for name in ("start", "end")}
    if abs((clocks["start"]-start).total_seconds()) > 1.2 or abs((clocks["end"]-end).total_seconds()) > 1.2:
        raise ValueError(f"Inconsistent original timestamps for {key}")
    return clocks, sample_file(image, product, sample_channels)


def acquire(product, satellite, stamp, sector="C", spectral_pair=False, destination=DEST):
    mode = product if sector == "C" else f"{product}_{sector}"
    if spectral_pair:
        mode += "_VIS_SWIR"
    dest = destination / "native" / mode / str(satellite)
    dest.mkdir(parents=True, exist_ok=True)
    cached = dest / f"{stamp:%Y%m%dT%H%M}.json"
    if cached.is_file():
        return json.loads(cached.read_bytes())
    obj = find_object(product, satellite, stamp, sector)
    description = {"satellite": satellite, "request": stamp.isoformat(), "product": product, "sector": sector}
    if obj is None:
        return {**description, "status": "no_native_scene", "windows": []}
    start, end, key, volume, etag = obj
    url = f"{archive(satellite)}/{key}"
    if product == "MCMIP":
        sample_channels = ("CMI_C02", "DQF_C02", "CMI_C05", "DQF_C05") if spectral_pair else None
        with SceneRanges(url, etag, volume) as stream:
            with h5py.File(stream, "r") as image:
                clocks, rows = inspect(image, product, start, end, key, sample_channels=sample_channels)
            description.update(range_block_bytes=stream.block_size, range_sha256=stream.receipts)
        source_digest, access = None, "ETag-pinned HTTP native-array ranges"
    else:
        if volume > (40_000_000 if sector == "C" else 90_000_000):
            raise ValueError(f"Unexpected original product size for {key}: {volume}")
        with request(url) as response:
            raw = response.content
        if len(raw) != volume:
            raise OSError(f"Original byte count mismatch for {key}")
        with h5py.File(BytesIO(raw)) as image:
            clocks, rows = inspect(image, product, start, end, key)
        source_digest, access = sha256(raw).hexdigest(), "complete original in memory"
    description.update(status="cropped", url=url, source_etag=etag, source_bytes=volume,
                       sha256=source_digest, access=access, windows=rows,
                       scan_start=clocks["start"].isoformat(), scan_end=clocks["end"].isoformat())
    atom = cached.with_suffix(".part")
    atom.write_text(json.dumps(description, allow_nan=False), encoding="utf-8")
    atom.replace(cached)
    return description


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("product", choices=CHANNELS)
    cli.add_argument("--begin", default="2024-01-09")
    cli.add_argument("--end", default="2024-02-14")
    cli.add_argument("--satellites", nargs="+", type=int, default=[16, 18])
    cli.add_argument("--sector", choices=["C", "F"], default="C")
    cli.add_argument("--spectral-pair", action="store_true", help="Only read the actual red and shortwave-infrared image fields.")
    cli.add_argument("--requests-file", type=Path, help="Optional list of exact request times and satellites to retrieve")
    args = cli.parse_args()
    if args.spectral_pair and args.product != "MCMIP":
        cli.error("--spectral-pair needs the unmodeled MCMIP source")
    if args.requests_file:
        jobs = [(int(o["satellite"]), pd.Timestamp(o["request"])) for o in json.loads(args.requests_file.read_bytes())]
    else:
        days = pd.date_range(args.begin, args.end, tz="UTC")
        jobs = [(sat, day+pd.Timedelta(hours=hour)) for day in days for hour in (18, 19, 20) for sat in args.satellites]
    status = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        work = {pool.submit(acquire, args.product, sat, clock, args.sector, args.spectral_pair): (sat, clock) for sat, clock in jobs}
        for future in as_completed(work):
            satellite, clock = work[future]
            try:
                record = future.result()
                status.append({**{k: v for k, v in record.items() if k != "windows"}, "pixels": len(record["windows"])})
            except (OSError, RuntimeError, ValueError) as error:
                status.append({"satellite": satellite, "request": clock.isoformat(), "status": "failed", "reason": str(error)[:350]})
            if len(status) % 25 == 0:
                print(args.product, len(status), "of", len(jobs), "scheduled files checked", flush=True)
    result = sorted(status, key=lambda row: (row["request"], row["satellite"]))
    file_label = args.product.lower() if args.sector == "C" else f"{args.product.lower()}_{args.sector.lower()}"
    if args.spectral_pair:
        file_label += "_vis_swir"
    output = DEST / f"{file_label}_acquisition.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(result).groupby(["satellite", "status"]).size().to_string(), flush=True)


if __name__ == "__main__":
    main()
