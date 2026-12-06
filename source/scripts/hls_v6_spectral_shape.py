"""Test which MSI observations recover OLI red on actual measured spectra."""

from collections import Counter
import json

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from hls_v5_bandpass import RAW, RESPONSE_FILES, SHIFTS, convolution, flox_measured, ndvi, responses
from hls_v5_observable_test import closest_published
from hls_v5_products import red_projection
from hls_v6_inputs import R6, RESULTS, write_json
from scientific_replay import verify_source


MEASURED = ("B03", "B04", "B05", "B06", "B07", "B08", "B8A")
BASE = ("B03", "B04", "B8A")
FULL = MEASURED
ALPHAS = (1e-5, 1e-3, .03, .3)
SOURCE_SPECTRA_SHA256 = "b6ec72d0002959d6bb5406eb0575f420b76e12ea7d6411f28046c1a28b06cfeb"


def relative_curves():
    result = {}
    for family in SHIFTS:
        with h5py.File(RAW / RESPONSE_FILES[family][0]) as profile:
            result[family] = {
                name: (profile[name]["wavelength"][:].astype(float)*profile[name]["wavelength"].attrs["scale"]*1e9,
                       profile[name]["response"][:].astype(float))
                for name in MEASURED
            }
    return result


def band_table(samples, groups, wavelengths, spectra, curve, oli):
    ref_red, ref_nir = [convolution(wavelengths, spectra, b) for b in oli]
    profiles = []
    for family, bands in curve.items():
        values = {name: convolution(wavelengths, spectra, response) for name, response in bands.items()}
        raw_red, raw_nir = values["B04"], values["B8A"]
        (ar, br), (an, bn) = SHIFTS[family]
        profiles.append(pd.DataFrame({"sample": samples, "region": groups, "sensor": family,
                                      "oli_red": ref_red, "oli_nir": ref_nir, "oli_ndvi": ndvi(ref_red, ref_nir),
                                      "msi_red": raw_red, "msi_nir": raw_nir, "msi_ndvi": ndvi(raw_red, raw_nir),
                                      "hls_red": ar*raw_red+br, "hls_nir": an*raw_nir+bn, **values}))
    return pd.concat(profiles, ignore_index=True)


def ground(curve, oli):
    source = RAW / "Pred_BM.csv"
    verify_source(source, SOURCE_SPECTRA_SHA256)
    actual = pd.read_csv(source)
    wavelengths = np.arange(500, 951, 10, dtype=float)
    columns = [f"X{int(w)}nm" for w in wavelengths]
    x = actual[columns].to_numpy()
    good = np.isfinite(x).all(axis=1) & ((x >= 0) & (x <= 1)).all(axis=1)
    return band_table(actual.QuadID.to_numpy()[good], actual.Clim.to_numpy()[good], wavelengths, x[good], curve, oli)


def independent_imaging(curve, oli):
    for key in ("gulf_coast", "barataria"):
        manifest = R6 / f"emit_{key}_receipt.json"
        if not manifest.is_file():
            continue
        patch = json.loads(manifest.read_bytes())["patch"]
        file = R6 / patch["local_path"]
        verify_source(file, patch["local_sha256"])
        with np.load(file, allow_pickle=False) as data:
            good = data["good_wavelength"] > 0
            wavelength = data["wavelength"][good].astype(float)
            cube = data["reflectance"][:, :, good]
        x = cube.reshape(-1, cube.shape[-1])
        valid = np.isfinite(x).all(axis=1) & ((x > -0.03) & (x <= 1)).all(axis=1)
        if not valid.any():
            continue
        rec = band_table(np.flatnonzero(valid).astype(str), f"EMIT {key}", wavelength, x[valid], curve, oli)
        selected = rec[rec.oli_ndvi.between(.45, .90) & (rec.oli_red > 0) & (rec.oli_nir > 0)]
        if len(selected):
            yield selected


def independent_flox(curve, oli):
    for sample, region, wavelengths, spectra in flox_measured(500, 935):
        yield band_table(sample.to_numpy(), region, wavelengths, spectra, curve, oli)


def linear_fit(a, y, alpha):
    center = a.mean(axis=0)
    deviation = a.std(axis=0)
    scale = np.where(deviation > 1e-12, deviation, 1.)
    scaled = (a-center)/scale
    if alpha:
        beta = np.linalg.solve(scaled.T@scaled+len(a)*alpha*np.eye(a.shape[1]), scaled.T@(y-y.mean()))
    else:
        beta, *_ = np.linalg.lstsq(scaled, y-y.mean(), rcond=None)
    return lambda x: y.mean()+((x-center)/scale)@beta


def nested_alpha(train, keys):
    means = {}
    for alpha in ALPHAS:
        scores = []
        for name in train.region.unique():
            test = train.region.eq(name)
            u, v = train[~test], train[test]
            y = linear_fit(u[list(keys)].to_numpy(), u.oli_red.to_numpy(), alpha)(v[list(keys)].to_numpy())
            scores.append(float(np.mean(abs(y-v.oli_red))))
        means[alpha] = np.mean(scores)
    return min(means, key=means.get)


def simplex(values):
    """Project every row onto nonnegative weights of unit sum."""
    ordered = np.sort(values, axis=1)[:, ::-1]
    running = np.cumsum(ordered, axis=1)-1
    divisor = np.arange(1, values.shape[1]+1)
    legal = ordered > running/divisor
    pivot = legal.sum(axis=1)-1
    bound = running[np.arange(len(values)), pivot]/divisor[pivot]
    return np.maximum(values-bound[:, None], 0)


def constrained_shape(training, trial, keys):
    train_scale, trial_scale = training.B8A.to_numpy(), trial.B8A.to_numpy()
    keys = [key for key in keys if key != "B8A"]
    train_shape = training[keys].to_numpy()/train_scale[:, None]
    observed_shape = trial[keys].to_numpy()/trial_scale[:, None]
    scales = np.maximum(train_shape.std(axis=0), .025)
    a, b = train_shape/scales, observed_shape/scales
    neighbors = min(16, len(training))
    distance, positions = cKDTree(a).query(b, k=neighbors)
    local = a[positions]
    # Work relative to the observed shape so a common reflectance offset cancels on the simplex.
    delta = local-b[:, None, :]
    prior = 1/(distance**2+.05)
    prior /= prior.sum(axis=1, keepdims=True)
    weights = prior.copy()
    penalty = .025
    step = 1/(np.sum(delta**2, axis=(1, 2))+penalty)
    for _ in range(48):
        residual = np.einsum("nk,nkd->nd", weights, delta)
        gradient = np.einsum("nd,nkd->nk", residual, delta)+penalty*(weights-prior)
        weights = simplex(weights-step[:, None]*gradient)
    # Preserve the measured native red and predict only the spectral-response change.
    target = ((training.oli_red-training.B04)/train_scale).to_numpy()
    change = trial_scale*np.sum(weights*target[positions], axis=1)
    return trial.B04.to_numpy()+change


def evaluate(trial, training, sensor, spectral_response):
    trial = trial.copy()
    trial["official_red"] = trial.hls_red
    g, r = red_projection(sensor, spectral_response)
    trial["v5_green_red"] = g*trial.B03 + r*trial.B04
    near_vi, near_red, _, _ = closest_published(training, trial)
    trial["v5_published_ndvi"] = near_vi
    n = trial.hls_nir.to_numpy()
    trial["v5_published_red"] = n * (1-near_red)/(1+near_red)
    tuning = {}
    for suffix, keys in (("base", BASE), ("full", FULL)):
        x = training[list(keys)].to_numpy()
        target = training.oli_red.to_numpy()
        fitted = trial[list(keys)].to_numpy()
        alpha = nested_alpha(training, keys)
        tuning[suffix] = alpha
        trial[f"ordinary_ols_{suffix}"] = linear_fit(x, target, 0.0)(fitted)
        trial[f"ordinary_ridge_{suffix}"] = linear_fit(x, target, alpha)(fitted)
        trial[f"constrained_shape_{suffix}"] = constrained_shape(training, trial, keys)
    methods = ["official_red", "v5_green_red", "v5_published_red",
               *[f"{prefix}_{suffix}" for suffix in ("base", "full")
                 for prefix in ("ordinary_ols", "ordinary_ridge", "constrained_shape")]]
    outcomes = {}
    for key in methods:
        trial[f"{key}_ndvi"] = ndvi(trial[key], n)
        outcomes[key] = {"red_mae": float(np.mean(abs(trial[key]-trial.oli_red))),
                         "ndvi_mae_with_official_nir": float(np.mean(abs(trial[f"{key}_ndvi"]-trial.oli_ndvi)))}
    report = {"sensor": sensor, "region": str(trial.region.iloc[0]), "training_rows": len(training),
              "training_groups": dict(Counter(training.region)), "scored_rows": len(trial),
              "nested_ridge_alpha": tuning, "metrics": outcomes}
    return trial, report


def main():
    band = relative_curves()
    sensor_response = responses()
    oli = sensor_response["Landsat-8"]
    training = ground(band, oli)
    trials, reports = [], []
    all_spectra = list(training.groupby("region", sort=True)) + [
        (None, x) for x in (*independent_flox(band, oli), *independent_imaging(band, oli))
    ]
    for held_out, rows in all_spectra:
        for camera, trial in rows.groupby("sensor", sort=True):
            use = training[training.sensor.eq(camera) & training.region.ne(held_out)]
            compared, summary = evaluate(trial, use, camera, sensor_response)
            trials.append(compared)
            reports.append(summary)
            print(summary["region"], camera, summary["scored_rows"],
                  {key: round(val["ndvi_mae_with_official_nir"], 6) for key, val in summary["metrics"].items()}, flush=True)
    write_json(RESULTS / "spectral_shape_new_observations.json",
               {"roles": "held-out measured canopy region or independent FloX/EMIT observations, instrument convolution only",
                "fixed_s30_ndvi_nir": True, "scope": "spectral diagnostics; no measured HLS product score", "groups": reports})
    pd.concat(trials, ignore_index=True).to_csv(RESULTS / "spectral_shape_measured_pairs.csv", index=False,
                                               float_format="%.10g", lineterminator="\n")


if __name__ == "__main__":
    main()
