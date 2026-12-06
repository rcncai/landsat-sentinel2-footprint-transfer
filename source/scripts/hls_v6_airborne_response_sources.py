"""Read version-pinned windows from open NEON and NASA airborne reflectance files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import re

import h5py
import numpy as np
import requests

from acquire_goes_albedo import SceneRanges
from hls_v6_emit_inputs import scalar
from hls_v6_inputs import R6, RESULTS, write_json


DATA = R6 / "airborne_response_witness"
OUT = RESULTS / "airborne_response_witness"
INVENTORY = OUT / "AIRBORNE_HEADER_INVENTORY.json"
NEON_DOCUMENT = "https://www.neonscience.org/resources/learning-hub/tutorials/introduction-hierarchical-data-format-hdf5-using-hdfview-and-r"
NASA_DOCUMENT = "https://doi.org/10.3334/ORNLDAAC/2419"
NASA_ROOT = "https://popo.jpl.nasa.gov/pub/bioscape_netCDF/rfl/"
SOURCES = {
    "sjer_2019": {"kind": "neon", "url": "https://ndownloader.figshare.com/files/21788199", "documentation": NEON_DOCUMENT},
    "sjer_2024": {"kind": "neon", "url": "https://storage.googleapis.com/neon-aop-provisional-products/2024/FullSite/D17/2024_SJER_7/L3/Spectrometer/Reflectance/NEON_D17_SJER_DP3_254000_4108000_bidirectional_reflectance.h5", "documentation": NEON_DOCUMENT},
    "bioscape_oct22": {"kind": "aviris", "url": NASA_ROOT + "ang20231022t092801_000_L2A_OE_0b4f48b4_RFL_ORT.nc", "documentation": NASA_DOCUMENT},
    "bioscape_nov09": {"kind": "aviris", "url": NASA_ROOT + "ang20231109t133124_005_L2A_OE_0b4f48b4_RFL_ORT.nc", "documentation": NASA_DOCUMENT},
}


class AirborneRanges(SceneRanges):
    """Count and checksum small byte ranges without keeping the complete source image."""

    block_size = 1 << 20

    def __init__(self, url, etag, size, budget):
        super().__init__(url, etag, size)
        self.budget = budget
        self.transfer_bytes = 0

    def block(self, index):
        if index not in self.blocks:
            self.transfer_bytes += min(self.block_size, self.size-index*self.block_size)
            if self.transfer_bytes > self.budget:
                raise OSError("The airborne window exceeds the remote byte budget")
        return super().block(index)

    def evidence(self):
        return {"source_bytes": self.size, "source_etag": self.etag, "actual_range_bytes_requested": self.transfer_bytes,
                "range_block_bytes": self.block_size, "source_range_sha256_by_block": self.receipts}


def remote(url, budget):
    with requests.get(url, headers={"Range": "bytes=0-127", "Accept-Encoding": "identity"}, stream=True, timeout=(8, 20)) as reply:
        size = re.fullmatch(r"bytes 0-127/(\d+)", reply.headers.get("Content-Range", ""))
        etag = reply.headers.get("ETag")
        if reply.status_code != 206 or not size or not etag or reply.raw.read(8) != b"\x89HDF\r\n\x1a\n":
            raise OSError(f"The opened public resource is not a versioned HDF5 range, HTTP {reply.status_code}")
        return AirborneRanges(reply.url, etag, int(size[1]), budget)


def attrs(item):
    return {k: scalar(v) for k, v in item.attrs.items() if not k.startswith(("DIMENSION", "REFERENCE_LIST"))
            and any(f in k.lower() for f in ("date", "time", "start", "scale", "fill", "ignore", "spectral", "geospatial", "mission", "sensor", "bounds", "map", "units", "spatial", "epsg"))}


def describe(ds):
    return {"shape": list(ds.shape), "dtype": str(ds.dtype), "chunks": ds.chunks, "compression": ds.compression, "attributes": attrs(ds)}


def neon_inventory(h5):
    code = next(iter(h5))
    reflectance = h5[f"{code}/Reflectance"]
    metadata = reflectance["Metadata"]
    coords = metadata["Coordinate_System"]
    bands = metadata["Spectral_Data"]
    return {"site": code, "file_attributes": attrs(h5), "reflectance_attributes": attrs(reflectance),
            "reflectance": describe(reflectance["Reflectance_Data"]), "map_info": scalar(coords["Map_Info"][()]),
            "epsg": scalar(coords["EPSG Code"][()]), "wavelengths": bands["Wavelength"][:].reshape(-1).tolist(),
            "metadata_groups": list(metadata), "original_log_keys": list(metadata.get("Logs", {})),
            "quality_groups": {g: list(metadata[g]) for g in ("Ancillary_Imagery", "Ancillary_Rasters", "Logs") if g in metadata}}


def aviris_inventory(h5):
    top, small = {}, {}
    for name, value in h5.items():
        if isinstance(value, h5py.Dataset):
            top[name] = describe(value)
            if value.ndim <= 1 and value.size <= 10000 and value.dtype.kind in "ifubS":
                array = np.asarray(value[()])
                if array.ndim and name in ("x", "y", "easting", "northing", "latitude", "longitude"):
                    small[name] = [array[0].item(), array[-1].item(), len(array)]
                else:
                    small[name] = scalar(array) if array.ndim else scalar(array[()])
        elif isinstance(value, h5py.Group):
            top[name] = {"contents": list(value)}
    return {"variables": top, "coordinate_and_band_metadata": small, "file_attributes": attrs(h5)}


def inventory_source(key):
    item = SOURCES[key]
    with remote(item["url"], 22_000_000) as stream:
        with h5py.File(stream, "r") as data:
            profile = neon_inventory(data) if item["kind"] == "neon" else aviris_inventory(data)
        report = {"identifier": key, **item, "metadata": profile, **stream.evidence()}
    return report


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {k: pool.submit(inventory_source, k) for k in SOURCES}
        found = []
        for key, action in pending.items():
            try:
                record = action.result()
                record["status"] = "actual_airborne_hdf5_metadata_read"
            except (OSError, ValueError, KeyError, requests.RequestException) as failure:
                record = {"identifier": key, **SOURCES[key], "status": type(failure).__name__, "reason": str(failure).split("?")[0][:160]}
            found.append(record)
            print(key, record["status"], record.get("source_bytes"), record.get("actual_range_bytes_requested"), flush=True)
    write_json(INVENTORY, {"scope": "scientific source header observations; spectral windows read separately", "sources": found})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()
