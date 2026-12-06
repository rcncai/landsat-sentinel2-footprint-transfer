"""Score two sensor-moment controls and the closest published HLS method."""

import json

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from hls_v5_bandpass import RAW, RESULT, RESPONSE_FILES, comparisons, convolution, describe, flox_measured, ndvi, responses


def moment(band, degree):
    wavelength, response = band
    x = (wavelength - 650) / 100
    return [np.trapezoid(response * x**power, wavelength) / np.trapezoid(response, wavelength)
            for power in range(degree + 1)]


def extra_bands(sensor):
    with h5py.File(RAW / RESPONSE_FILES[sensor][0]) as handle:
        return [(handle[k]["wavelength"][:] * handle[k]["wavelength"].attrs["scale"] * 1e9,
                 handle[k]["response"][:].astype(float)) for k in ("B03", "B05")]


def observable(frame, wave, spectra, instrument):
    frame = frame.copy()
    for sensor, group in frame.groupby("sensor"):
        green, edge = extra_bands(sensor)
        red = instrument[sensor][0]
        target = instrument["Landsat-8"][0]
        green_band = convolution(wave, spectra, green)
        edge_band = convolution(wave, spectra, edge)
        red_band = group.msi_red.to_numpy()
        for name, bands, measured in (
                ("two_band", (green, red), (green_band, red_band)),
                ("three_band", (green, red, edge), (green_band, red_band, edge_band))):
            degree = len(bands) - 1
            weights = np.linalg.solve(np.asarray([moment(b, degree) for b in bands]).T, moment(target, degree))
            fitted = np.column_stack(measured) @ weights
            frame.loc[group.index, f"{name}_red"] = fitted
            frame.loc[group.index, f"{name}_ndvi"] = ndvi(fitted, group.hls_nir.to_numpy())
    return frame


def sbaf(adjustment, vi):
    a, b, c, d = adjustment
    return a * np.exp(b * vi) + c * np.exp(d * vi)


def nir_design(group):
    return np.column_stack([np.ones(len(group)), group.msi_red, group.msi_nir, group.msi_ndvi, group.msi_ndvi**2])


def closest_published(training, scored):
    vi = training.msi_ndvi.to_numpy()
    ratio = (training.oli_red / training.msi_red).to_numpy()
    fit = least_squares(lambda params: sbaf(params, vi) - ratio, [1.0, 0.0, 0.01, 2.0],
                        bounds=([-4, -12, -4, -12], [4, 12, 4, 12]), max_nfev=3500)
    if not fit.success:
        raise RuntimeError(f"Published-form baseline did not converge: {fit.message}")
    beta, *_ = np.linalg.lstsq(nir_design(training), training.oli_nir.to_numpy(), rcond=None)
    red = sbaf(fit.x, scored.msi_ndvi.to_numpy()) * scored.msi_red
    return ndvi(red, nir_design(scored) @ beta), ndvi(red, scored.hls_nir), fit.x, beta


def flox_audit(training, instrument):
    files, report = [], []
    for sample, region, wave, spectra in flox_measured(514):
        scores = observable(comparisons(sample, region, wave, spectra, instrument), wave, spectra, instrument)
        for sensor, group in scores.groupby("sensor", sort=True):
            pred, red_only, _, _ = closest_published(training[training.sensor.eq(sensor)], group)
            scores.loc[group.index, "published_form_ndvi"] = pred
            scores.loc[group.index, "published_form_hls_nir_ndvi"] = red_only
            errors = {name: describe(scores.loc[group.index, f"{name}_ndvi"] - group.oli_ndvi)
                      for name in ("hls", "two_band", "three_band", "published_form", "published_form_hls_nir")}
            report.append({"region": region, "sensor": sensor, "timestamps": len(group), "error": errors})
            print(region, sensor, {key: round(value["mae"], 6) for key, value in errors.items()})
        files.append(scores)
    pd.concat(files, ignore_index=True).to_csv(RESULT / "flox_observable_comparisons.csv", index=False,
                                              float_format="%.10f")
    (RESULT / "flox_observable_headroom.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    scores = pd.read_csv(RESULT / "grassland_paired_spectra.csv", dtype={"sample": str})
    src = pd.read_csv(RAW / "Pred_BM.csv", dtype={"QuadID": str})
    src = src.set_index(["Clim", "QuadID"])
    cols = [f"X{i}nm" for i in range(520, 901, 10)]
    wave = np.arange(520, 901, 10)
    instrument = responses()
    parts = []
    for region, group in scores.groupby("region", sort=True):
        lookup = src.loc[region, cols]
        first = group[group.sensor.eq("Sentinel-2A")]
        for sensor_block in group.groupby("sensor")["sample"]:
            assert sensor_block[1].tolist() == first["sample"].tolist()
        parts.append(observable(group, wave, lookup.loc[first["sample"]].to_numpy(), instrument))
    scores = pd.concat(parts, ignore_index=True)
    groups = []
    for (region, sensor), group in scores.groupby(["region", "sensor"], sort=True):
        training = scores[scores.sensor.eq(sensor) & scores.region.ne(region)]
        pred, red_only, adjustment, beta = closest_published(training, group)
        scores.loc[group.index, "published_form_ndvi"] = pred
        scores.loc[group.index, "published_form_hls_nir_ndvi"] = red_only
        groups.append({"region": region, "sensor": sensor, "training_spectra": len(training), "scored_spectra": len(group),
                       "red_double_exponential": adjustment.tolist(), "nir_mr1": beta.tolist()})
    for record in groups:
        group = scores[scores.region.eq(record["region"]) & scores.sensor.eq(record["sensor"])]
        record["error"] = {
            name: describe(group[f"{name}_ndvi"] - group.oli_ndvi)
            for name in ("hls", "two_band", "three_band", "published_form", "published_form_hls_nir")}
        print(record["region"], record["sensor"], {key: round(value["mae"], 6) for key, value in record["error"].items()})
    scores.to_csv(RESULT / "observable_comparisons.csv", index=False, float_format="%.10f")
    (RESULT / "observable_headroom.json").write_text(json.dumps(groups, indent=2) + "\n", encoding="utf-8")
    flox_audit(scores, instrument)


if __name__ == "__main__":
    main()
