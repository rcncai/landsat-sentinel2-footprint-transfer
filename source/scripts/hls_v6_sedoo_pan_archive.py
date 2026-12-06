"""Read documented public LS2S2WWMY indexes and selected PAN windows by byte range."""

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BufferedReader
import json
import re
from zipfile import ZipFile

import numpy as np
from rasterio.io import MemoryFile
import requests

from acquire_goes_albedo import SceneRanges
from hls_v5_products import checksum
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from hls_v6_pan_registration_probe import index_rows
from hls_v6_pareto_sources import index_window


SOURCE = "https://api.sedoo.fr/theia-catalogue-prod/data/wget/be11b4de-3e57-4701-b39c-4d06576dbcd1"
META = R6 / "sedoo_ls2s2wwmy_metadata"
OUT = RESULTS / "PAN_AREA_SEDOO_ARCHIVE_ELIGIBILITY.json"
INVENTORY = RESULTS / "PAN_AREA_SEDOO_CENTRAL_DIRECTORY_INVENTORY.json"
PAN_PROOF = RESULTS / "PAN_AREA_SEDOO_REAL_BAND8_RECEIPT.json"
EXAMPLES = (
    "train_16TEM_44.zip", "test_13UGT_68.zip", "test_14SPG_19.zip",
    "train_20HNG_38.zip", "train_55HDT_26.zip", "train_55HGB_28.zip",
    "test_55JCF_59.zip", "test_44QLG_19.zip", "test_50RNU_84.zip",
    "train_50RLN_69.zip", "train_31UES_18.zip", "test_43SBV_59.zip",
)


def public_index():
    listing = (META / "wget.metadata").read_text("utf-8")
    pattern = f"<a href='({re.escape(SOURCE)}/((?:train|test)_[0-9]{{2}}[A-Z]{{3}}_[0-9]+[.]zip))'"
    paths = {name: url for url, name in re.findall(pattern, listing)}
    if len(paths) != 207:
        raise ValueError("The official unmodified archive list differs from the DataCite inventory")
    return paths


class ArchiveRanges(SceneRanges):
    """Read a bounded prefix of each open-ended range response."""

    block_size = 131_072

    def __init__(self, url, size, etag):
        super().__init__(url + "?subfolder=", etag, size)
        self.blocks = OrderedDict()
        self.bytes_read = 0

    def block(self, index):
        if index not in self.blocks:
            start = index*self.block_size
            length = min(self.size-start, self.block_size)
            headers = {"Range": f"bytes={start}-", "Accept-Encoding": "identity"}
            if self.etag is not None:
                headers["If-Match"] = self.etag
            for attempt in range(3):
                try:
                    with self.http.get(self.url, headers=headers, timeout=(7, 25), stream=True) as response:
                        response.raise_for_status()
                        if start == 0 and response.status_code == 200:
                            aligned = response.headers.get("Content-Length") == str(self.size)
                        else:
                            aligned = (response.status_code == 206 and response.headers.get("Content-Range")
                                       == f"bytes {start}-{self.size-1}/{self.size}")
                        if not aligned:
                            raise OSError(f"The server returned a different byte offset ({response.status_code})")
                        response_tag = response.headers.get("ETag")
                        if self.etag and response_tag and response_tag != self.etag:
                            raise OSError("The archive revision changed during the reads")
                        data = response.raw.read(length)
                    if len(data) != length:
                        raise OSError("The server did not deliver a complete byte range")
                except (requests.RequestException, OSError):
                    if attempt == 2:
                        raise
                    continue
                break
            digest = sha256(data).hexdigest()
            if index in self.receipts and self.receipts[index] != digest:
                raise OSError("The same byte range changed with a repeat request")
            self.receipts[index] = digest
            self.blocks[index] = data
            self.bytes_read += len(data)
            if len(self.blocks) > 16:
                self.blocks.popitem(last=False)
        self.blocks.move_to_end(index)
        return self.blocks[index]


def open_archive(url):
    with requests.head(url, timeout=(7, 18), allow_redirects=True) as response:
        response.raise_for_status()
        amount = int(response.headers["Content-Length"])
        tag = response.headers.get("ETag")
    if amount <= 131_072:
        raise ValueError("The published scene archive has an invalid size")
    return ArchiveRanges(url, amount, tag)


def screen_one(key, url):
    area = key.split("_", 1)[1].removesuffix(".zip")
    with open_archive(url) as remote, ZipFile(BufferedReader(remote)) as source:
        metadata, missing = index_window(source, area)
        names = source.namelist()
        count = sum(bool(re.search(r"/landsat_pan_[0-9]{8}[.]tif$", s)) for s in names)
        if metadata:
            for label, name in metadata["source_indices"].items():
                if name is not None:
                    path = META / (area + "_" + label + "_" + name.rsplit("/", 1)[-1])
                    path.write_bytes(source.read(name))
    return {"archive": key, "url": url, "total_archive_bytes": remote.size, "read_bytes": remote.bytes_read,
            "path_names": len(names), "physical_pan_band_members": count, "metadata": metadata,
            "exception": missing, "block_bytes": remote.block_size, "source_byte_ranges_sha256": remote.receipts}


def calendar_from_directory(key, url):
    patterns = {
        "visible": r"/sentinel2_bands_([0-9]{8})[.]tif$",
        "landsat": r"/landsat_bands_([0-9]{8})[.]tif$",
        "panchromatic": r"/landsat_pan_([0-9]{8})[.]tif$",
        "pan_mask": r"/landsat_pan_mask_([0-9]{8})[.]tif$",
    }
    with open_archive(url) as remote, ZipFile(BufferedReader(remote)) as source:
        names = "\n".join(source.namelist())
        dates = {label: set(re.findall(regex, names, re.M)) for label, regex in patterns.items()}
    return {"archive": key, "url": url, "total_archive_bytes": remote.size, "read_bytes": remote.bytes_read,
            "named_acquisitions": {label: len(values) for label, values in dates.items()},
            "days_with_all_four_named_members": sorted(set.intersection(*dates.values())),
            "block_bytes": remote.block_size, "source_byte_ranges_sha256": remote.receipts}


def sample_pan():
    report = json.loads(OUT.read_bytes())
    source = max((row for row in report["source_archives"] if row.get("metadata")),
                 key=lambda row: len(row["metadata"]["dates"]))
    site = source["metadata"]
    date = next(row["day"] for row in site["dates"] if row["source_area_min_clear"] >= .5)
    stamp = date.replace("-", "")
    expected = {"band": f"/landsat_pan_{stamp}.tif", "mask": f"/landsat_pan_mask_{stamp}.tif"}
    folder = R6 / "sedoo_pan_sample"
    folder.mkdir(exist_ok=True)
    with open_archive(source["url"]) as remote, ZipFile(BufferedReader(remote)) as original:
        receipts, values, grids, nodata = {}, {}, {}, {}
        for key, ending in expected.items():
            name = next(file for file in original.namelist() if file.endswith(ending))
            member = original.getinfo(name)
            payload = original.read(member)
            output = folder / f"{site['area']}_{stamp}_{key}.tif"
            output.write_bytes(payload)
            with MemoryFile(payload) as raw, raw.open() as image:
                if (image.res != (15., 15.) or image.count != 1 or image.shape != (660, 660)
                        or image.crs is None or not image.crs.is_projected):
                    raise ValueError("The published panchromatic band must use a real 15 m projected grid")
                values[key] = image.read(1, masked=True)
                grids[key] = (image.crs.to_wkt(), list(image.transform)[:6], tuple(image.bounds))
                nodata[key] = image.nodata
            receipts[key] = {"archive_member": name, "crc32": f"{member.CRC:08x}", "sha256": checksum(output),
                             "uncompressed_member_bytes": len(payload), "path": output.relative_to(ROOT).as_posix()}
    if grids["mask"] != grids["band"]:
        raise ValueError("The original PAN pixels and quality mask use different geographic support")
    # The publisher specifies zero as valid even when GDAL assigns zero to the mask's nodata tag.
    published_index = META / f"{site['area']}_p_index_pan.csv"
    observed_clear = index_rows(published_index.read_bytes())[date]
    mask_clear = values["mask"].data == 0
    if abs(mask_clear.mean() - float(observed_clear["clear_pixel_rate"])) > 1e-5:
        raise ValueError("Raw zero-mask coverage contradicts the independent archive date index")
    valid = ~np.ma.getmaskarray(values["band"]) & mask_clear & (values["band"].data >= 0)
    if not valid.any():
        raise ValueError("The archived Band 8 window has no supported apparent-reflectance values")
    band = values["band"].data[valid].astype(float)*.0001
    summary = {"role": "readability, spatial support and provenance of actual published Band 8",
               "archive": source["archive"], "archive_url": source["url"], "area": site["area"], "day": date,
               "centre_lon_lat": site["center"], "spatial_resolution_metres": 15., "shape": [660, 660],
               "crs_wkt_affine_and_bounds": grids["band"], "n_actual_clear_pan_pixels": int(valid.sum()),
               "toa_scale": .0001, "toa_reflectance_percentiles_05_50_95": np.quantile(band, [.05, .5, .95]).tolist(),
               "header_nodata": nodata, "pan_index_clear_fraction": float(observed_clear["clear_pixel_rate"]),
               "raw_zero_mask_fraction": float(mask_clear.mean()), "pan_index_sha256": checksum(published_index),
               "downloaded_source_bytes": remote.bytes_read, "total_archive_bytes": remote.size,
               "source_byte_ranges_sha256": remote.receipts, "members": receipts, "reference_label_pixels_read": 0,
               "qualification_manifest_sha256": checksum(OUT)}
    write_json(PAN_PROOF, summary)
    print(site["area"], date, int(valid.sum()), remote.bytes_read, flush=True)


def screen(names, destination, central_only=False):
    files = public_index()
    inspect_archive = calendar_from_directory if central_only else screen_one

    def inspect(key):
        try:
            result = inspect_archive(key, files[key])
            if central_only:
                count = len(result["days_with_all_four_named_members"])
                if count >= 8:
                    print(key, count, result["read_bytes"], flush=True)
            else:
                m = result["metadata"]
                print(key, result["physical_pan_band_members"], len(m["dates"]) if m else None,
                      result["read_bytes"], flush=True)
            return result
        except (requests.RequestException, OSError, ValueError, StopIteration, KeyError) as error:
            print(key, str(error), flush=True)
            return {"archive": key, "url": files.get(key), "error_type": type(error).__name__, "error": str(error)}

    with ThreadPoolExecutor(max_workers=8 if central_only else 4) as pool:
        rows = list(pool.map(inspect, names))
    result = {"scope": "only archive indexes, file names, locations and qualification; no spectral scores or pixels",
              "time_utc": datetime.now(timezone.utc).isoformat(), "doi": "10.6096/1029",
              "catalogue_listing_sha256": checksum(META / "wget.metadata"), "source_archives": rows}
    if destination:
        write_json(destination, result)
    else:
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archives", nargs="*", help="Inspect particular files instead of the default global selection")
    cli.add_argument("--inventory", action="store_true", help="Read only the central directory of the 207 archives")
    cli.add_argument("--sample-pan", action="store_true", help="Read one selected actual PAN and quality pair")
    cli.add_argument("--output", help="Save an explicit archive shortlist result under the HLS results directory")
    args = cli.parse_args()
    if args.sample_pan:
        sample_pan()
    elif args.inventory:
        screen(sorted(public_index()), INVENTORY, central_only=True)
    else:
        destination = RESULTS / args.output if args.output else OUT if not args.archives else None
        screen(tuple(args.archives) if args.archives else EXAMPLES, destination)
