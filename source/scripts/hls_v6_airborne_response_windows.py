"""Extract small reflectance cubes and convolve their measured spectra to MSI and OLI bands."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from affine import Affine
import h5py
import numpy as np
from openpyxl import load_workbook
from pyproj import CRS, Transformer
import requests

import hls_v6_airborne_response_sources as source
from hls_v5_bandpass import RAW, RESPONSE_FILES, convolution
from hls_v5_products import checksum
from hls_v6_emit_inputs import scalar
from hls_v6_inputs import ROOT, write_json


WINDOWS = source.OUT / "AIRBORNE_ORIGINAL_SPECTRAL_WINDOWS.json"
SIDE_METRES = 480.
BYTE_CAP = 176_000_000
CHANNELS = {"Landsat-8": ("B4", "B5", "B8"),
            "Sentinel-2A": ("B03", "B04", "B08", "B8A"),
            "Sentinel-2B": ("B03", "B04", "B08", "B8A")}
OLI2 = source.DATA / "L9_OLI2_RSR.xlsx"
OLI2_TABS = {"B4": "Red", "B5": "NIR", "B8": "Pan"}


def oli2_responses():
    receipt = json.loads(OLI2.with_suffix(".receipt.json").read_bytes())
    if checksum(OLI2) != receipt["sha256"]:
        raise ValueError("USGS OLI-2 measured response differs from the registered workbook")
    workbook = load_workbook(OLI2, read_only=True, data_only=True)
    try:
        pairs = {}
        for name, sheet in OLI2_TABS.items():
            rows = workbook[sheet].iter_rows(max_col=2, values_only=True)
            if next(rows) != ("Wavelength", "BA RSR [watts]"):
                raise ValueError(f"Unexpected original USGS worksheet for {sheet}")
            wavelength, response = np.asarray([r for r in rows if isinstance(r[0], (int, float))]).T
            if np.any(np.diff(wavelength) <= 0.):
                raise ValueError(f"Unordered USGS wavelength in {sheet}")
            pairs[name] = wavelength, np.maximum(response, 0.)
        return pairs
    finally:
        workbook.close()


def instrument_weights(wavelength):
    band_map, digests = {}, {}
    identity = np.eye(len(wavelength))
    for platform, names in CHANNELS.items():
        path = RAW / RESPONSE_FILES[platform][0]
        digests[path.relative_to(ROOT).as_posix()] = checksum(path)
        with h5py.File(path, "r") as calibration:
            for name in names:
                rsr = calibration[name]
                unit = rsr["wavelength"].attrs["scale"]
                profile = rsr["wavelength"][:] * unit * 1e9, np.maximum(rsr["response"][:], 0.)
                weights = convolution(wavelength, identity, profile)
                np.testing.assert_allclose(weights.sum(), 1., atol=1e-12, rtol=0.)
                band_map[f"{platform}:{name}"] = weights
    digests[OLI2.relative_to(ROOT).as_posix()] = checksum(OLI2)
    for name, profile in oli2_responses().items():
        weights = convolution(wavelength, identity, profile)
        np.testing.assert_allclose(weights.sum(), 1., atol=1e-12, rtol=0.)
        band_map[f"Landsat-9:{name}"] = weights
    return band_map, digests


def describe_native(data, kind):
    if kind == "neon":
        site = next(iter(data))
        reflectance = data[site]["Reflectance"]
        meta = reflectance["Metadata"]
        w = meta["Spectral_Data"]["Wavelength"][:].reshape(-1)
        f0 = meta["Coordinate_System"]
        layout = scalar(f0["Map_Info"][()]).split(",")
        x0, y0, dx, dy = map(float, layout[3:7])
        crs = CRS.from_epsg(int(scalar(f0["EPSG Code"][()])))
        transform = Affine(dx, 0., x0, 0., -dy, y0)
        r = reflectance["Reflectance_Data"]
        if r.shape[-1] != len(w):
            raise ValueError("Unexpected NEON spectral axis")
        log = list(meta.get("Logs", {}))
        clock = {"flightline_ids": log,
                 "native_observation_dates": sorted({f.rsplit("_", 1)[-1] for f in log if f.rsplit("_", 1)[-1].isdigit()})}
        return r, (0, 1, 2), w, transform, crs, clock, float(r.attrs["Data_Ignore_Value"]), 1. / float(r.attrs["Scale_Factor"]), 0.
    r = data["reflectance"]["reflectance"]
    w = data["reflectance"]["wavelength"][:].reshape(-1)
    w = w * (1000. if w.max() < 5. else 1.)
    x, y = data["easting"][:], data["northing"][:]
    dx, dy = float(np.median(np.diff(x))), float(np.median(np.diff(y)))
    np.testing.assert_allclose(np.diff(x), dx, atol=1e-6, rtol=0.)
    np.testing.assert_allclose(np.diff(y), dy, atol=1e-6, rtol=0.)
    if dx <= 0. or dy >= 0.:
        raise ValueError("Expected west-to-east and north-to-south AVIRIS coordinate centres")
    frame = Affine(dx, 0., x[0]-.5*dx, 0., dy, y[0]-.5*dy)
    projection = {key: scalar(value) for key, value in data["transverse_mercator"].attrs.items()
                  if key not in ("DIMENSION_LIST", "REFERENCE_LIST")}
    crs = CRS.from_cf(projection)
    axis = tuple(r.shape.index(n) for n in (len(y), len(x), len(w)))
    if sorted(axis) != [0, 1, 2]:
        raise ValueError("Unexpected JPL projection or spectral axis")
    clock = {k: scalar(data.attrs.get(k)) for k in ("time_coverage_start", "time_coverage_end")}
    ignore, scale, offset = (np.asarray(r.attrs.get(key, default)).item() for key, default in
                             (("_FillValue", -9999.), ("scale_factor", 1.), ("add_offset", 0.)))
    return r, axis, w, frame, crs, clock, ignore, scale, offset


def read_slices(data, axes, y, x, bands):
    selection = [slice(None)] * data.ndim
    for axis, value in zip(axes, (y, x, bands), strict=True):
        selection[axis] = value
    return np.asarray(data[tuple(selection)]).transpose(axes)


def choose_spatial_section(ds, axes, wave, transform, ignore, scale, bias):
    height, width = [ds.shape[a] for a in axes[:2]]
    side_y, side_x = [int(np.ceil(SIDE_METRES / abs(v))) for v in (transform.e, transform.a)]
    if side_x + 4 > width or side_y + 4 > height:
        raise ValueError("The public airborne scene is too narrow for the native support diagnostic")
    band = int(np.argmin(abs(wave - 865.)))
    candidates = ((.5, .5), (.35, .5), (.65, .5), (.5, .35), (.5, .65))
    slices = []
    for y, x in candidates:
        row, col = int(height*y)-side_y//2, int(width*x)-side_x//2
        region = (slice(row, row+side_y), slice(col, col+side_x))
        test = read_slices(ds, axes, *region, slice(band, band+1))[..., 0]
        value = scale * test + bias
        covered = np.isfinite(value) & (test != ignore) & (value > .015) & (value <= 1.)
        fraction = float(covered.mean())
        slices.append((fraction, region))
        if fraction >= .95 and (y, x) == candidates[0]:
            break
    return max(slices, key=lambda row: row[0])


def sample(book):
    output = source.DATA / f"{book['identifier']}_original_wavelength_window.npz"
    with source.remote(book["url"], BYTE_CAP) as stream:
        if stream.etag != book["source_etag"] or stream.size != book["source_bytes"]:
            raise ValueError("The opened airborne archive revision changed after source registration")
        with h5py.File(stream, "r") as data:
            ds, axes, wave, transform, crs, clock, ignore, scale, bias = describe_native(data, book["kind"])
            band_map, checksums = instrument_weights(wave)
            wanted = np.flatnonzero(np.any(np.stack(list(band_map.values())) > 0., axis=0))
            quality, section = choose_spatial_section(ds, axes, wave, transform, ignore, scale, bias)
            if quality < .65:
                raise ValueError("Native spectral ranges have less than 65% usable spatial coverage")
            cube = read_slices(ds, axes, *section, wanted)
            spectrum = np.asarray(cube, dtype=np.float32) * scale + bias
            names = list(band_map)
            raw_weights = np.stack(list(band_map.values()))[:, wanted]
            valid = np.isfinite(spectrum) & (cube != ignore) & (spectrum >= 0.) & (spectrum <= 1.2)
            integrated = np.tensordot(np.where(valid, spectrum, 0.), raw_weights.T, axes=1)
            lost = np.tensordot(~valid, raw_weights.T, axes=1)
            native_bands = np.divide(integrated, 1.-lost, out=np.full_like(integrated, np.nan), where=lost <= .001).astype(np.float32)
            y, x = section
            window = transform * Affine.translation(x.start, y.start)
            crs_wkt = crs.to_wkt()
            xx, yy = window * ((x.stop-x.start)/2., (y.stop-y.start)/2.)
            midpoint = Transformer.from_crs(crs, 4326, always_xy=True).transform(xx, yy)
            evidence = {"identifier": book["identifier"], "url": book["url"], "kind": book["kind"], "document": book["documentation"],
                        "native_window_row_column": [y.start, x.start, y.stop, x.stop], "original_clock": clock, "centre_longitude_latitude": midpoint,
                        "epsg": crs.to_epsg(), "transform": list(window), "cube_shape": list(cube.shape), "original_quality_fraction": quality,
                        "native_band_finite_counts": {n: int(np.isfinite(native_bands[..., i]).sum()) for i, n in enumerate(names)},
                        "source_laboratory_response_sha256": checksums, "publisher_wavelength_indices": wanted.tolist(), "spectral_units": "nm"}
        evidence |= stream.evidence()
    np.savez_compressed(output, raw=cube, wavelengths=wave[wanted], band_names=np.asarray(names), bands=native_bands,
                        transform=np.asarray(window)[:6], crs_wkt=crs_wkt, scale=scale, offset=bias, ignore_value=ignore, integration_weights=raw_weights)
    receipt = evidence | {"status": "actual_airborne_reflectance_window_read", "path": output.relative_to(ROOT).as_posix(),
                          "bytes": output.stat().st_size, "sha256": sha256(output.read_bytes()).hexdigest()}
    write_json(source.OUT / f"{book['identifier']}_spectral_window_receipt.json", receipt)
    return receipt


def main(keys):
    inv = json.loads(source.INVENTORY.read_bytes())
    todo = [b for b in inv["sources"] if b["status"] == "actual_airborne_hdf5_metadata_read" and b["identifier"] in keys]
    with ThreadPoolExecutor(max_workers=min(len(todo), 3)) as pool:
        jobs = [(row, pool.submit(sample, row)) for row in todo]
        products = []
        for row, pending in jobs:
            try:
                result = pending.result()
            except (OSError, KeyError, ValueError, requests.RequestException) as failure:
                result = {"identifier": row["identifier"], "status": type(failure).__name__, "detail": str(failure).split("?")[0][:160]}
            products.append(result)
            print(row["identifier"], result["status"], result.get("actual_range_bytes_requested"), result.get("detail", ""), flush=True)
    write_json(WINDOWS, {"scope": "airborne source-only observational windows, zero HLS response used for window selection",
                         "inventory_sha256": checksum(source.INVENTORY), "code_sha256": checksum(Path(__file__)), "sources": products})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ids", nargs="*", default=["sjer_2024", "bioscape_oct22", "bioscape_nov09"])
    main(cli.parse_args().ids)
