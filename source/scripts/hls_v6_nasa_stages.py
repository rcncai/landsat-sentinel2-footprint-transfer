"""Extract aligned samples from the official HLS V2 evaluation by exact byte range."""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO
import json
import re
import time

import numpy as np
import requests

from hls_v6_inputs import R6, write_json


BASE = "https://hls.gsfc.nasa.gov/data/RSE2.0.data.code/sample_data/"
SELECTION_SIZE = 4096
BLOCK_COUNT = 12
RESERVED = {"60HUD", "37MCT"}
SENSORS = ("L30", "S30")
COMMON = {"blue": ("B02", "B02"), "green": ("B03", "B03"),
          "red": ("B04", "B04"), "nir": ("B05", "B8A")}
STAGES = {"toa": ("", ""), "surface": ("_sr", "_sr"), "nbar": ("_sr_nbar", "_sr_nbar"),
          "bandpass": ("_sr_nbar", "_sr_nbar_bp")}
STAGE_DIR = {"toa": "TOA", "surface": "Intermediate", "nbar": "Intermediate", "bandpass": "Intermediate"}


def request_bytes(session, url, start, length, *, total=None, etag=None):
    bound = start + length - 1
    headers = {"Range": f"bytes={start}-{bound}", "Accept-Encoding": "identity", "Connection": "close"}
    if etag is not None:
        headers["If-Match"] = etag
    with session.get(url, headers=headers, timeout=(10, 24), stream=True) as reply:
        if reply.status_code == 206:
            pattern = rf"bytes {start}-{bound}/(\d+)"
            content_range = re.fullmatch(pattern, reply.headers.get("Content-Range", ""))
        else:
            content_range = None
        checksum = reply.headers.get("ETag")
        if content_range is None or not checksum or (etag is not None and checksum != etag):
            raise IOError(f"Unexpected source byte range HTTP {reply.status_code} at {url}")
        size = int(content_range[1])
        if total is not None and total != size:
            raise IOError("Source size changed during NASA range acquisition")
        raw = reply.raw.read(length + 1)
    if len(raw) != length:
        raise IOError("Truncated NASA source range")
    return raw, size, checksum


def remote_bytes(session, url, start, length, *, total=None, etag=None):
    for attempt in range(3):
        try:
            return request_bytes(session, url, start, length, total=total, etag=etag)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise
            time.sleep(.5*(attempt+1))
    raise RuntimeError("NASA source read did not complete")


def source(url):
    cache = R6 / "nasa_stage_headers"
    cache.mkdir(exist_ok=True)
    receipt_path = cache / (sha256(url.encode()).hexdigest()+".json")
    if receipt_path.is_file():
        data = json.loads(receipt_path.read_bytes())
        if data["url"] != url:
            raise ValueError("The cached NASA source identity changed")
        return data
    with requests.Session() as session:
        header, total, etag = remote_bytes(session, url, 0, 384)
    f = BytesIO(header)
    version = np.lib.format.read_magic(f)
    reader = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}[version]
    shape, fortran, dtype = reader(f)
    offset = f.tell()
    if len(shape) != 1 or fortran or dtype.kind not in "iub" or offset+shape[0]*dtype.itemsize != total:
        raise ValueError(f"Unexpected NASA source array descriptor {shape, dtype}")
    data = {"url": url, "source_size": total, "etag": etag, "entries": shape[0], "data_offset": offset,
            "dtype": dtype.str, "sampled_header_sha256": sha256(header).hexdigest()}
    write_json(receipt_path, data)
    return data


def read_blocks(name, config, windows):
    url = config["url"]
    dtype = np.dtype(config["dtype"])
    receipts, chunks = [], []
    cache = R6 / "nasa_stage_ranges"
    cache.mkdir(exist_ok=True)
    with requests.Session() as session:
        for window in windows:
            length = window["count"]*dtype.itemsize
            start = config["data_offset"]+window["begin"]*dtype.itemsize
            address = sha256(f"{url} {config['etag']} {start} {length}".encode()).hexdigest()
            cached = cache / (address+".bin")
            validator = cache / (address+".sha256")
            if cached.is_file() and validator.is_file():
                raw = cached.read_bytes()
                if len(raw) != length or sha256(raw).hexdigest() != validator.read_text(encoding="ascii").strip():
                    raise ValueError(f"Cached NASA input range mismatch at {cached.name}")
            else:
                raw, *_ = remote_bytes(session, url, start, length, total=config["source_size"], etag=config["etag"])
                cached.write_bytes(raw)
                validator.write_text(sha256(raw).hexdigest()+"\n", encoding="ascii", newline="\n")
            chunks.append(np.frombuffer(raw, dtype))
            receipts.append({"byte_start": start, "bytes": length, "sha256": sha256(raw).hexdigest(), "local_cache_name": cached.name})
    return name, np.concatenate(chunks), config | {"ranges": receipts}


def remote_name(folder, key):
    return BASE+folder+"/All_samples/"+key+".npy"


def lookup_tiles():
    notebook = json.loads((R6 / "nasa_hls_author_analysis.ipynb").read_bytes())
    for cell in notebook["cells"]:
        for statement in ast.parse("".join(cell["source"])).body if cell["cell_type"]=="code" else ():
            if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ID2TILE" for t in statement.targets):
                return ast.literal_eval(statement.value)
    raise ValueError("The published HLS notebook contains no index crosswalk")


def source_table():
    urls = {f"{folder}_{key}": remote_name(folder, f"Merged_filtered_samp_{field}")
            for folder in ("TOA", "Intermediate") for key, field in (("date", "Date"), ("tile", "Tile"))}
    urls["mask_L30"] = remote_name("TOA", "Merged_filtered_samp_L30_Fmask")
    urls["intersect_snow"] = remote_name("TOA", "intersect_snow_mask")
    urls["intersect_water"] = remote_name("TOA", "intersect_water_mask")
    for stage, codes in STAGES.items():
        for term, bands in COMMON.items():
            for sensor, suffix, band in zip(SENSORS, codes, bands, strict=True):
                urls[f"{stage}_{sensor}_{term}"] = remote_name(STAGE_DIR[stage], f"Merged_filtered_samp_{sensor}{suffix}_{band}")
    return urls


def fixed_windows(tile, date, lookup):
    rows = tile["entries"]
    if date["entries"] != rows:
        raise ValueError("Metadata arrays have different row counts")
    positions = np.linspace(.023, .977, BLOCK_COUNT, endpoint=True)
    proposed = [{"begin": int(pos*rows), "count": SELECTION_SIZE} for pos in positions]
    with ThreadPoolExecutor(max_workers=2) as pool:
        tiles = pool.submit(read_blocks, "tile", tile, proposed)
        dates = pool.submit(read_blocks, "date", date, proposed)
        _, t, _ = tiles.result()
        _, d, _ = dates.result()
    candidates = []
    for block, window in enumerate(proposed):
        take = np.s_[block*SELECTION_SIZE:(block+1)*SELECTION_SIZE]
        labels = {str(lookup[int(code)]) for code in np.unique(t[take])}
        if labels & RESERVED:
            continue
        candidates.append(window | {"tiles": sorted(labels), "dates": np.unique(d[take]).tolist()})
    if not candidates:
        raise ValueError("All fixed NASA positions overlap reserved geography")
    return candidates


def acquire():
    urls = source_table()
    unique = sorted(set(urls.values()))
    inventory, errors = {}, {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(source, url): url for url in unique}
        for work in as_completed(jobs):
            url = jobs[work]
            try:
                inventory[url] = work.result()
            except (requests.RequestException, OSError) as error:
                errors[url] = type(error).__name__
    print(f"NASA headers {len(inventory)}/{len(unique)}", flush=True)
    master = R6 / "nasa_stage_fixed_offsets.json"
    if master.is_file():
        selected = json.loads(master.read_bytes())["windows"]
    else:
        lookup = lookup_tiles()
        selected = fixed_windows(inventory[urls["TOA_tile"]], inventory[urls["TOA_date"]], lookup)
        write_json(master, {"policy": "evenly spaced serialized positions before any reflectance was read",
                           "tile_crosswalk_source": "NASA hls_analysis.ipynb",
                           "reserved_tiles": sorted(RESERVED), "windows": selected})
    lookup = lookup_tiles()
    assert len({v["entries"] for v in inventory.values()}) == 1
    jobs, field_keys = {}, {}
    arrays, receipts = {}, {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for field, url in urls.items():
            field_keys.setdefault(url, []).append(field)
            if url in inventory and url not in jobs:
                future = pool.submit(read_blocks, field, inventory[url], selected)
                jobs[url] = future
        by_future = {future: url for url, future in jobs.items()}
        for work in as_completed(by_future):
            url = by_future[work]
            try:
                _, data, receipt = work.result()
            except (requests.RequestException, OSError) as error:
                errors[url] = type(error).__name__
                continue
            for field in field_keys[url]:
                arrays[field], receipts[field] = data, receipt
            print(", ".join(field_keys[url]), len(data), flush=True)
    write_json(R6 / "nasa_stage_acquisition_status.json",
               {"target_sources":len(unique), "complete_sources": len({item["url"] for item in receipts.values()}),
                "missing_sources":errors})
    if errors:
        raise IOError(f"NASA acquisition could not retrieve {len(errors)} exact sources. Verified ranges were retained.")
    for key in ("date", "tile"):
        np.testing.assert_array_equal(arrays[f"TOA_{key}"], arrays[f"Intermediate_{key}"])
    arrays["sample_index"] = np.concatenate([np.arange(v["begin"], v["begin"]+v["count"]) for v in selected])
    arrays["tile_code"] = np.array([lookup[int(t)] for t in arrays["TOA_tile"]])
    assert not (set(arrays["tile_code"]) & RESERVED)
    path = R6 / "nasa_processing_stage_sample.npz"
    np.savez_compressed(path, **arrays)
    write_json(R6 / "nasa_processing_stage_receipt.json",
               {"DOI": "10.1016/j.rse.2025.114723", "sampler": "four percent sampled by the NASA authors, subsampled by V6",
                "raw_publisher_rows": next(iter(inventory.values()))["entries"], "local_rows": len(arrays["sample_index"]),
                "path": path.name, "sha256": sha256(path.read_bytes()).hexdigest(), "sources": receipts})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    acquire()
