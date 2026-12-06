"""Compute the headroom of HLS's published red and NIR bandpass transform."""

import hashlib
import json
from pathlib import Path
import re

import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/hls_bandpass_v5"
RESULT = ROOT / "results/hls_bandpass_v5"
SOURCE_HASH = "b6ec72d0002959d6bb5406eb0575f420b76e12ea7d6411f28046c1a28b06cfeb"
REGIONS = {"Semi-arid": 174, "Temperate": 177, "Tropical": 105}
SHIFTS = {
    "Sentinel-2A": ((0.9765, 0.0009), (0.9983, -0.0001)),
    "Sentinel-2B": ((0.9761, 0.0010), (0.9966, 0.0)),
}
RESPONSE_FILES = {
    "Landsat-8": ("rsr_oli_Landsat-8.h5", ("B4", "B5")),
    "Sentinel-2A": ("rsr_msi_Sentinel-2A.h5", ("B04", "B8A")),
    "Sentinel-2B": ("rsr_msi_Sentinel-2B.h5", ("B04", "B8A")),
}
NDVI_THRESHOLD = 0.01


def responses():
    out = {}
    for sensor, (name, bands) in RESPONSE_FILES.items():
        with h5py.File(RAW / name) as handle:
            out[sensor] = []
            for key in bands:
                w, r = handle[key]["wavelength"], handle[key]["response"]
                assert w.attrs["unit"] == "m"
                wave = w[:] * w.attrs["scale"] * 1e9
                response = r[:].astype(float)
                assert np.all(np.diff(wave) > 0) and response.min() >= -0.0005
                # The OLI archive retains tiny negative laboratory measurements at the band tails.
                out[sensor].append((wave, np.maximum(response, 0)))
    return out


def convolution(wave, spectra, band_response):
    band_wave, response = band_response
    if wave[0] > band_wave[0] or wave[-1] < band_wave[-1]:
        raise ValueError("Measured wavelengths do not cover the instrument response")
    inside = wave[(wave > band_wave[0]) & (wave < band_wave[-1])]
    grid = np.union1d(band_wave, inside)
    weights = np.interp(grid, band_wave, response)
    interpolated = np.asarray([np.interp(grid, wave, row) for row in spectra])
    return np.trapezoid(interpolated * weights, grid, axis=1) / np.trapezoid(weights, grid)


def ndvi(red, nir):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (nir - red) / (nir + red)


def comparisons(sample, region, wave, spectra, instrument_response):
    red_ref, nir_ref = [convolution(wave, spectra, b) for b in instrument_response["Landsat-8"]]
    truth = ndvi(red_ref, nir_ref)
    frames = []
    for sensor, ((red_a, red_b), (nir_a, nir_b)) in SHIFTS.items():
        red, nir = [convolution(wave, spectra, b) for b in instrument_response[sensor]]
        red_hls = red_a * red + red_b
        nir_hls = nir_a * nir + nir_b
        frames.append(pd.DataFrame({
            "sample": sample, "region": region, "sensor": sensor,
            "oli_red": red_ref, "oli_nir": nir_ref, "msi_red": red, "msi_nir": nir,
            "hls_red": red_hls, "hls_nir": nir_hls,
            "oli_ndvi": truth, "msi_ndvi": ndvi(red, nir), "hls_ndvi": ndvi(red_hls, nir_hls),
        }))
    scores = pd.concat(frames, ignore_index=True)
    for name in ("msi", "hls"):
        for band in ("ndvi", "red", "nir"):
            scores[f"{name}_{band}_residual"] = scores[f"{name}_{band}"] - scores[f"oli_{band}"]
    return scores


def grassland(instrument_response):
    path = RAW / "Pred_BM.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_HASH:
        raise ValueError("Publisher checksum mismatch for the grassland measurements")
    data = pd.read_csv(path, dtype={"QuadID": str})
    assert data.Clim.value_counts().to_dict() == REGIONS
    assert not data.duplicated(["Clim", "QuadID"]).any()
    cols = [key for key in data if re.fullmatch(r"X\d+nm", key) and 620 <= int(key[1:-2]) <= 900]
    wave = np.asarray([float(key[1:-2]) for key in cols])
    assert np.all(np.diff(wave) == 10)
    reflectance = data[cols].to_numpy()
    valid = np.isfinite(reflectance).all(axis=1) & ((reflectance >= 0) & (reflectance <= 1)).all(axis=1)
    scores = comparisons(data.QuadID[valid], data.Clim[valid], wave, reflectance[valid], instrument_response)
    return scores, data.Clim[~valid].value_counts().to_dict()


def describe(values):
    values = values.to_numpy()
    absolute = np.abs(values)
    return {
        "bias": float(values.mean()), "mae": float(absolute.mean()),
        "p90_abs": float(np.quantile(absolute, 0.9)), "max_abs": float(absolute.max()),
    }


def summary(scores):
    return [
        {"region": region, "sensor": sensor, "spectra": len(group),
         "raw_ndvi": describe(group.msi_ndvi_residual), "hls_ndvi": describe(group.hls_ndvi_residual),
         "hls_red": describe(group.hls_red_residual), "hls_nir": describe(group.hls_nir_residual),
         "hls_ndvi_abs_ge_0_01": int((group.hls_ndvi_residual.abs() >= NDVI_THRESHOLD).sum())}
        for (region, sensor), group in scores.groupby(["region", "sensor"], sort=True)
    ]


def original_flox_midday(source):
    path = RAW / source["local_name"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != source["member_sha256"]:
        raise ValueError(f"FloX member checksum mismatch for {path.name}")
    data = pd.read_csv(path, sep=";")
    wave = data.pop("wl").to_numpy()
    assert np.all(np.diff(wave) > 0)
    recorded = pd.to_timedelta(data.columns.str.replace("_", ":")).total_seconds()
    window = (recorded >= 11 * 3600) & (recorded < 13 * 3600)
    return data.columns[window],wave,data.iloc[:,window].apply(pd.to_numeric,errors="coerce").to_numpy().T


def flox_measured(minimum=614, maximum=907):
    manifest = json.loads((RAW / "flox_source_receipts.json").read_bytes())
    for source in manifest:
        path = RAW / source["local_name"]
        if path.is_file():
            stations,wave,measured = original_flox_midday(source)
        else:
            compact = json.loads((RAW/"flox_midday_review_receipts.json").read_bytes())
            entry = compact[path.name]
            cached = RAW/entry["path"]
            if entry["original_sha256"]!=source["member_sha256"] or hashlib.sha256(
                    cached.read_bytes()).hexdigest()!=entry["sha256"]:
                raise ValueError(f"FloX compact source check failed for {cached.name}")
            with np.load(cached,allow_pickle=False) as data:
                stations,wave,measured = pd.Index(data["timestamps"]),data["wavelength"],data["reflectance"]
        native = (wave >= minimum) & (wave <= maximum)
        wave = wave[native]
        measured = measured[:,native]
        good = np.isfinite(measured).all(axis=1) & ((measured > 0) & (measured <= 1)).all(axis=1)
        measured, stations = measured[good], stations[good]
        assert len(stations) > 10
        region = source["member"].split("/")[0]
        yield stations, region, wave, measured


def flox_resolution(instrument_response):
    samples = []
    for stations, region, wave, measured in flox_measured():
        coarse_wave = np.arange(620, 901, 10)
        binned = np.column_stack([measured[:, np.abs(wave - center) < 5].mean(axis=1) for center in coarse_wave])
        native_scores = comparisons(stations, region, wave, measured, instrument_response)
        coarse_scores = comparisons(stations, region, coarse_wave, binned, instrument_response)
        samples.append(native_scores.merge(coarse_scores, on=["sample", "region", "sensor"], validate="one_to_one",
                                           suffixes=("_native", "_10nm")))
    return pd.concat(samples, ignore_index=True)


def main():
    instrument_response = responses()
    scores, rejected = grassland(instrument_response)
    RESULT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULT / "grassland_paired_spectra.csv", index=False, float_format="%.10f")
    record = {"publisher_spectra": REGIONS, "rejected": rejected, "threshold_ndvi": NDVI_THRESHOLD,
              "groups": summary(scores)}
    (RESULT / "bandpass_headroom.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    resolution = flox_resolution(instrument_response)
    resolution.to_csv(RESULT / "flox_native_and_10nm_pairs.csv", index=False, float_format="%.10f")
    bounds = []
    for (region, sensor), group in resolution.groupby(["region", "sensor"], sort=True):
        a, b = group.hls_ndvi_residual_native, group.hls_ndvi_residual_10nm
        bounds.append({"region": region, "sensor": sensor, "timestamps": len(a), "native": describe(a),
                       "ten_nm": describe(b), "ten_nm_minus_native": describe(b-a)})
    (RESULT / "flox_grid_sensitivity.json").write_text(json.dumps(bounds, indent=2) + "\n", encoding="utf-8")
    for row in record["groups"]:
        print(row["region"], row["sensor"], row["spectra"],
              f'raw MAE={row["raw_ndvi"]["mae"]:.6f}, HLS MAE={row["hls_ndvi"]["mae"]:.6f}',
              f'P90={row["hls_ndvi"]["p90_abs"]:.6f}, ≥0.01={row["hls_ndvi_abs_ge_0_01"]}')
    for row in bounds:
        print(row["region"], row["sensor"], row["timestamps"],
              f'native MAE={row["native"]["mae"]:.6f}, 10 nm MAE={row["ten_nm"]["mae"]:.6f}')


if __name__ == "__main__":
    main()
