"""Read a version-pinned local subset of a publicly mirrored NASA EMIT L2A product."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import re

import h5py
import numpy as np
import requests

from acquire_goes_albedo import SceneRanges
from hls_v6_inputs import R6, write_json


GRANULE = "EMIT_L2A_RFL_001_20240404T161230_2409511_009"
ORIGIN = "https://github.com/opengeos/datasets/releases/download/hypercoast/" + GRANULE + ".nc"
TUTORIAL = "https://hypercoast.org/workshops/emit/"
MAXIMUM_FETCH = 48_000_000
PATCHES = {"gulf_coast": (-89.82, 29.98), "barataria": (-90.115526, 29.783954)}


class LimitedRanges(SceneRanges):
    """Count total remote bytes before any range is read."""

    block_size = 1 << 20

    def __init__(self, url, etag, size):
        super().__init__(url, etag, size)
        self.transfer_bytes = 0

    def block(self, index):
        if index not in self.blocks:
            self.transfer_bytes += min(self.block_size, self.size-index*self.block_size)
            if self.transfer_bytes > MAXIMUM_FETCH:
                raise OSError("EMIT remote subset byte budget exhausted")
        return super().block(index)

    def close(self):
        if hasattr(self, "http"):
            self.http.close()
        super().close()


def remote(url):
    headers = {"Range": "bytes=0-16383", "Accept-Encoding": "identity"}
    with requests.get(url, headers=headers, stream=True, timeout=(10, 20)) as reply:
        size = re.fullmatch(r"bytes 0-16383/([0-9]+)", reply.headers.get("Content-Range", ""))
        etag = reply.headers.get("ETag")
        if reply.status_code != 206 or not size or not etag:
            raise IOError("The exact EMIT release cannot be pinned for a sequential read")
        if reply.raw.read(8) != b"\x89HDF\r\n\x1a\n":
            raise ValueError("The mirror does not provide native EMIT HDF5 bytes")
        return LimitedRanges(reply.url, etag, int(size[1]))


def scalar(value):
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf8", errors="replace")
    if isinstance(value, np.ndarray):
        return [scalar(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def geo(data):
    coords = data["location"]
    return coords["lat"], coords["lon"]


def inventory(data):
    groups = {"/": list(data.keys())}
    for name in data:
        if isinstance(data[name], h5py.Group):
            groups[name] = list(data[name])
    band = data["reflectance"]
    lat, lon = geo(data)
    info = {
        "source": ORIGIN, "official_granule_id": GRANULE, "mirror_documentation": TUTORIAL, "groups": groups,
        "shape": list(band.shape), "dtype": str(band.dtype), "chunks": band.chunks,
        "reflectance_attributes": {k: scalar(v) for k, v in band.attrs.items() if k not in ("DIMENSION_LIST", "REFERENCE_LIST")},
        "lat_lon_shape": [lat.shape, lon.shape], "lat_lon_chunks": [lat.chunks, lon.chunks],
        "geospatial_and_date_attributes": {k: scalar(v) for k, v in data.attrs.items()
                                           if any(t in k.lower() for t in ("time", "geo", "id", "title", "version"))},
    }
    return info


def choose_window(data, center, side):
    lat, lon = geo(data)
    base_x, dx, x_shear, base_y, y_shear, dy = data.attrs["geotransform"]
    assert x_shear == y_shear == 0
    ortho_y, ortho_x = int((center[1]-base_y)/dy), int((center[0]-base_x)/dx)
    table = data["location"]
    sy, sx = (slice(index-4, index+5) for index in (ortho_y, ortho_x))
    rows, cols = table["glt_y"][sy, sx], table["glt_x"][sy, sx]
    ranks = [(float((j-4)**2+(i-4)**2), int(y)-1, int(x)-1)
             for (j, i), y in np.ndenumerate(rows) if y > 0 and (x := cols[j, i]) > 0]
    if not ranks:
        raise ValueError("The requested point has no valid original GLT pixels")
    _, row, col = min(ranks)
    if abs(lat[row, col]-center[1]) > .01 or abs(lon[row, col]-center[0]) > .01:
        raise ValueError("EMIT native and projected geolocation disagree")
    if not (side <= row <= lat.shape[0]-side and side <= col <= lat.shape[1]-side):
        raise ValueError("The requested cut point intersects the EMIT native boundary")
    return row-side//2, col-side//2


def exact_row(url, etag, total, start, length):
    stop = start + length - 1
    flags = {"Range": f"bytes={start}-{stop}", "If-Match": etag, "Accept-Encoding": "identity"}
    with requests.get(url, headers=flags, stream=True, timeout=(10, 22)) as reply:
        if reply.status_code != 206 or reply.headers.get("Content-Range") != f"bytes {start}-{stop}/{total}":
            raise IOError(f"Unexpected source range for EMIT byte {start}, HTTP {reply.status_code}")
        data = reply.raw.read(length+1)
    if len(data) != length:
        raise IOError("The EMIT original row was not fully retrieved")
    return data, {"start": start, "bytes": length, "sha256": sha256(data).hexdigest()}


def exact_cube(reflectance, stream, row, col, side, begin, stop):
    assert reflectance.chunks is None and reflectance.compression is None
    start = reflectance.id.get_offset()
    _, width, depth = reflectance.shape
    dtype = reflectance.dtype
    if not start:
        raise ValueError("No exact contiguous storage offset for the EMIT cube")
    row_size = side * depth * dtype.itemsize
    offsets = [start+((row+i)*width+col)*depth*dtype.itemsize for i in range(side)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(exact_row, stream.url, stream.etag, stream.size, p, row_size) for p in offsets]
        rows, receipts = zip(*(job.result() for job in jobs), strict=True)
    spectra = np.stack([np.frombuffer(raw, dtype=dtype).reshape(side, depth) for raw in rows])
    np.testing.assert_array_equal(spectra[0, 0], reflectance[row, col])
    return spectra[:, :, begin:stop], list(receipts)


def extract(data, stream, region, side):
    center = PATCHES[region]
    lat, lon = geo(data)
    row, col = choose_window(data, center, side)
    section = np.s_[row:row+side, col:col+side]
    band = data["sensor_band_parameters"]
    wavelengths = band["wavelengths"][:]
    reflectance = data["reflectance"]
    wanted = np.flatnonzero((wavelengths >= 410) & (wavelengths <= 940))
    begin, stop = int(wanted[0]), int(wanted[-1])+1
    cube, original_ranges = exact_cube(reflectance, stream, row, col, side, begin, stop)
    quality = band["good_wavelengths"][begin:stop] if "good_wavelengths" in band else np.ones(len(wanted))
    path = R6 / f"emit_{region}_native_patch.npz"
    np.savez_compressed(path, reflectance=cube, wavelength=wavelengths[begin:stop], good_wavelength=quality,
                        native_lat=lat[section], native_lon=lon[section])
    return {"center_requested_lon_lat": list(center), "native_start_row_column": [int(row), int(col)], "side": side,
            "wavelength_indices": [begin, stop], "dtype": str(cube.dtype), "local_path": path.name,
            "local_bytes": path.stat().st_size, "local_sha256": sha256(path.read_bytes()).hexdigest(),
            "exact_spectral_source_ranges": original_ranges}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", action="store_true")
    parser.add_argument("--region", choices=PATCHES, default="gulf_coast")
    args = parser.parse_args()
    R6.mkdir(parents=True, exist_ok=True)
    with remote(ORIGIN) as stream:
        with h5py.File(stream, "r") as data:
            report = inventory(data)
            if args.subset:
                report["patch"] = extract(data, stream, args.region, 32)
        report.update({"source_size": stream.size, "source_etag": stream.etag, "remote_transfer_bytes": stream.transfer_bytes,
                       "range_block_bytes": stream.block_size, "publisher_byte_range_sha256": stream.receipts})
    suffix = "receipt" if args.subset else "inventory"
    write_json(R6 / f"emit_{args.region}_{suffix}.json", report)
    visible = {k: v for k, v in report.items() if k not in ("publisher_byte_range_sha256", "patch")}
    if args.subset:
        visible["patch"] = {k: v for k, v in report["patch"].items() if k != "exact_spectral_source_ranges"}
    print(json.dumps(visible, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
