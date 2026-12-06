"""Compare native versus ordinary same-input PAN transfer with the same 32 Landsat ties."""

import argparse
import json
from statistics import fmean

from affine import Affine
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from scipy import ndimage

import hls_v6_joint_sampling as joint
from hls_v5_bandpass import SHIFTS, ndvi
from hls_v5_observable_test import closest_published
from hls_v6_atmosphere import normal_factor, prepared_alternative
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v6_overlap_transfer import thin
from hls_v6_pan_native_development import RECEIPT, RECEIPT_FULL
from hls_v6_pan_registration_probe import OUT as PAN
from hls_v6_radiometric_tie_diagnostic import pooled_mix
from hls_v6_sparse_support import area_stats, space_filling_indices
from hls_v6_spatial_response import matched_wrs, remap
from scientific_replay import verify_source


OUT = RESULTS / "PAN_NATIVE_SPARSE_TRANSFER_DEVELOPMENT.json"
DIRECT_OUT = RESULTS / "PAN_DIRECT_SPARSE_TRANSFER_DEVELOPMENT.json"
FULL_OUT = RESULTS / "PAN_DIRECT_FULL_SPARSE_TRANSFER_DEVELOPMENT.json"
CREATE_BASELINE = "ordinary_observed_warp_of_unshifted_native_with_pooled_ties"
PROPOSED = "measured_pan_shift_inside_conserved_native_transfer_then_pooled_ties"
GUARDED = "measured_pan_native_transfer_with_bandwise_validated_residual"


def conservative_radiometric_transfer(source, diff, target, target_diff, labels, weights):
    """Keep a residual only to the degree supported across independent calibration folds."""
    folds = np.arange(len(labels)) % 4
    trial = (.0, .5, 1.)
    losses = {p: [] for p in trial}
    for f in range(4):
        train = folds != f
        held = folds == f
        fitted = pooled_mix(source[train],diff[train],source[held],diff[held],labels[train],weights[train])
        change = fitted-source[held]
        for strength in trial:
            predictions = np.clip(source[held]+strength*change,.00005,1.)
            errors = np.mean(abs(predictions-labels[held]),axis=0)
            ndvi_mae = np.mean(abs(ndvi(*predictions.T)-ndvi(*labels[held].T)))
            losses[strength].append(float(errors[0]/.003+errors[1]/.01+ndvi_mae/.03))
    score = {a: fmean(v) for a, v in losses.items()}
    smallest = min(score,key=score.get)
    held_error = np.std(losses[smallest],ddof=1)/np.sqrt(4)
    strength = min(a for a, value in score.items() if value <= score[smallest]+held_error)
    if strength == 0:
        return target, strength
    pooled = pooled_mix(source,diff,target,target_diff,labels,weights)
    return target+strength*(pooled-target), strength


def displacement_prior(data, grid, optical, camera, item, bands, pair):
    out = []
    for (intensity, frame), (original, reference), band, mult in zip(
            bands, pair, joint.PRIMARY, SHIFTS[camera], strict=True):
        vertical, horizontal = data
        transform = frame[1]*Affine.translation(horizontal/frame[1].a, vertical/abs(frame[1].e))
        adjusted = matched_wrs(item, grid, (intensity, transform, frame[2]), intensity)
        baseline = remap(original, reference[1], reference[2], *grid, Resampling.average)
        out.append((adjusted-baseline)*mult[0]*normal_factor(optical, band))
    return np.stack(out, axis=-1)


def shifted(arr, displacement, scale):
    return np.stack([ndimage.shift(arr[:, :, k], np.asarray(displacement)/scale, order=1,
                                  prefilter=False, mode="constant", cval=np.nan) for k in (0,1)], axis=-1)


def assess(scene, measured_shifts, reference, guarded=False, *, product_dir=None, main_method=None):
    obs, raw_alt, alt, real, _, _, camera = prepared_alternative(scene["alternate"], scene)
    metadata = scene["alternate"]["metadata"]
    verify_source(ROOT/metadata, scene["alternate"]["xml_sha256"])
    sentinel = {b: info | {"radiometric_metadata": metadata} for b, info in scene["raw_native_assets"].items()}
    item = scene["wrs"]
    r, wide, narrow = [joint.read(sentinel, item["quantization"], key) for key in ("B04", "B08", "B8A")]
    fine, conservation = joint.conserved_sharpen(*wide, *narrow)
    shape_reference = next(row for row in scene["layers"] if row["side"] == "s" and row["band"] == "B04")
    with rasterio.open(ROOT/shape_reference["path"]) as native:
        grid = native.shape, native.transform, native.crs

    optical = np.stack([obs["s", band] for band in joint.PRIMARY], axis=-1)
    actual = np.stack((obs["l", "B04"], obs["l", "B05"]), axis=-1)
    alternative = np.stack([alt[b] for b in joint.PRIMARY], axis=-1)
    pair = r, narrow
    conserved = r, (fine, wide[1])
    unshifted = optical+displacement_prior((0,0), grid, obs, camera, item, conserved, pair)
    compare = optical+displacement_prior((0,0), grid, obs, camera, item, pair, pair)
    flags = obs["s", "Fmask"]
    source_vi = ndvi(optical[:,:,0],optical[:,:,1])
    available = ((flags & 63)==0) & ((flags >> 6)<=2) & (obs["s", "VZA"]<=12) & (source_vi>=.45) & (source_vi<=.90)
    available &= ((optical>0)&(optical<=1)).all(axis=-1)
    available &= np.isfinite(unshifted).all(axis=-1) & np.isfinite(compare).all(axis=-1)
    available &= (raw_alt["SCL"]>=.9999) & np.isfinite(alternative).all(axis=-1)
    for fixed in measured_shifts:
        d = np.array(fixed["measurement_shift_row_col_metres"])
        for movement in (d, -d):
            physical = displacement_prior(movement, grid, obs, camera, item, conserved, pair)
            available &= np.isfinite(physical).all(axis=-1)
            available &= np.isfinite(shifted(alternative, movement, grid[1].a)).all(axis=-1)
            available &= np.isfinite(shifted(unshifted, movement, grid[1].a)).all(axis=-1)
    real &= available

    rr, cc = np.indices(grid[0])
    mids = 2*(rr >= rr.shape[0]//2) + (cc >= cc.shape[1]//2)
    results = []
    layers = np.full((9,*grid[0]),-9999,np.float32) if product_dir is not None else None
    for block in range(4):
        quadrant = mids == block
        receiver = real & quadrant
        candidate = real & (ndimage.distance_transform_edt(~quadrant, sampling=30) >= 600)
        if receiver.sum() < 100 or not candidate.any():
            continue
        rc = thin(candidate, 8)
        if len(rc[0]) < 32:
            continue
        unique = space_filling_indices(rc, 32)
        ties = tuple(v[unique] for v in rc)
        label = actual[ties]
        d = np.array(measured_shifts[block//2]["measurement_shift_row_col_metres"])
        measured = optical+displacement_prior(d, grid, obs, camera, item, conserved, pair)
        other_direction = optical+displacement_prior(-d, grid, obs, camera, item, conserved, pair)
        native_not_conserved = optical+displacement_prior(d, grid, obs, camera, item, pair, pair)
        coarse = shifted(optical, d, grid[1].a)
        thick_base = shifted(unshifted, d, grid[1].a)
        unaligned_difference = alternative-optical
        aligned_difference = shifted(unaligned_difference, d, grid[1].a)
        control_difference = shifted(unaligned_difference, -d, grid[1].a)
        phase_weight = 1 / (1+(((unshifted[ties]-optical[ties])/[.003,.010])**2).mean(axis=1))

        def harmonize(product, difference):
            return pooled_mix(product[ties], difference[ties], product[receiver], difference[receiver], label, phase_weight)

        raw = optical[receiver]
        red_scale, nir_scale = SHIFTS[camera]
        msi_red = (raw[:, 0]-red_scale[1])/red_scale[0]
        msi_nir = (raw[:, 1]-nir_scale[1])/nir_scale[0]
        query = pd.DataFrame({"msi_red": msi_red, "msi_nir": msi_nir, "hls_nir": raw[:,1],
                              "msi_ndvi": ndvi(msi_red, msi_nir)})
        _, fitted, *_ = closest_published(reference[reference.sensor.eq(camera)], query)
        predictions = {"official": raw, "published_red": np.column_stack((raw[:,1]*(1-fitted)/(1+fitted),raw[:,1])),
                       "unshifted_native_pooled": harmonize(unshifted, unaligned_difference),
                       "ordinary_observed_warp_with_pooled_ties": harmonize(coarse, aligned_difference),
                       CREATE_BASELINE: harmonize(thick_base, aligned_difference),
                       "pan_without_original_B8A_conservation": harmonize(native_not_conserved, aligned_difference),
                       PROPOSED: harmonize(measured, aligned_difference),
                       "same_magnitude_opposite_direction": harmonize(other_direction, control_difference),
                       "observed_ordinary_warp_without_calibration":coarse[receiver]}
        relative_weight = {}
        if guarded:
            cases = ((GUARDED,measured,aligned_difference), ("ordinary_pan_warp_with_validated_residual",coarse,aligned_difference),
                     ("ordinary_pan_warp_native_with_validated_residual",thick_base,aligned_difference),
                     ("native_no_pan_with_validated_residual",unshifted,unaligned_difference))
            predictions["observed_native_transfer_without_calibration"] = measured[receiver]
            for name, support, difference in cases:
                raw_value, confidence = conservative_radiometric_transfer(support[ties],difference[ties],support[receiver],
                                                                          difference[receiver],label,phase_weight)
                predictions[name] = raw_value
                relative_weight[name] = confidence
        report = {k: area_stats(v, actual[receiver]) for k, v in predictions.items()}
        if layers is not None:
            issued = available & quadrant
            if main_method==GUARDED:
                values, _ = conservative_radiometric_transfer(measured[ties],aligned_difference[ties],
                                                                measured[issued],aligned_difference[issued],label,phase_weight)
            elif main_method==PROPOSED:
                values = pooled_mix(measured[ties],aligned_difference[ties],measured[issued],aligned_difference[issued],label,phase_weight)
            else:
                raise ValueError("Unrecognized prospective physical method")
            np.testing.assert_allclose(values[receiver[issued]],predictions[main_method],rtol=0,atol=1e-12)
            values = np.clip(values,.00005,1)
            original_values = optical[issued]
            layers[0,issued] = ndvi(*original_values.T)
            values_vi = ndvi(*values.T)
            layers[1,issued] = values_vi
            layers[2,receiver] = ndvi(*actual[receiver].T)
            layers[3,issued] = values_vi>=.6
            layers[4,issued] = 1
            layers[5:7,issued] = original_values.T
            layers[7:9,issued] = values.T
        results.append({"quadrant": block, "n": int(receiver.sum()), "donor_count": 32,
                        "measured_offset_metres_row_col":d.tolist(), "metrics": report, "calibration_strength":relative_weight})
    record = {"date": scene["day"], "folds": results, "physical_conservation": conservation}
    if layers is not None and results:
        from hls_v5_products import checksum
        product_dir.mkdir(exist_ok=True)
        target = product_dir/f"{scene['area']}_{scene['day']}_pan_red_nir.tif"
        with rasterio.open(target,"w",driver="GTiff",width=grid[0][1],height=grid[0][0],count=9,dtype="float32",
                           nodata=-9999,transform=grid[1],crs=grid[2],compress="deflate") as output:
            output.write(layers)
            output.descriptions = ("Official S30 NDVI","Corrected S30 NDVI","Held-out L30 NDVI",
                                   "Corrected NDVI at least 0.6","Issued NDVI","Official red","Official narrow NIR",
                                   "Corrected red","Corrected narrow NIR")
        record["application_product"] = {"path":target.relative_to(ROOT).as_posix(),"sha256":checksum(target),
                                         "n_corrected":int(np.count_nonzero(layers[4]==1)),
                                         "n_corrected_without_same_pixel_l30_control":int(np.count_nonzero((layers[4]==1)&(layers[2]==-9999)))}
    return record


def run(direct=False, full=False):
    priors = pd.read_csv(ROOT/"results/hls_bandpass_v5/grassland_paired_spectra.csv")
    from hls_v6_direct_pan_alignment import FULL_OUT as FULL_ALIGNMENT, OUT as DIRECT_ALIGNMENT
    pan = json.loads((FULL_ALIGNMENT if full else DIRECT_ALIGNMENT if direct else PAN).read_bytes())["folds"]
    access = json.loads((RECEIPT_FULL if full else RECEIPT).read_bytes())["dates"]
    rows = [assess(r, pan[r["day"]], priors, guarded=full) if r["status"] == "ok" and r["day"] in pan else
            {"date": r["day"], "acquisition": r["status"], "independent_pan_alignment":r["day"] in pan}
            for r in access]
    for r in rows:
        f = r.get("folds", [])
        print(r["date"], len(f), {k: round(fmean(z["metrics"][k]["ndvi_mae"] for z in f), 6)
                                  for k in f[0]["metrics"]} if f else r, flush=True)
    write_json(FULL_OUT if full else DIRECT_OUT if direct else OUT,
               {"scope": "exposed development dates; all methods have the same measured PAN shifts and donor budget",
                     "source_geographic_role": "development only", "rows": rows})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native-geometry", action="store_true")
    cli.add_argument("--all-dates", action="store_true")
    args = cli.parse_args()
    run(args.native_geometry,args.all_dates)
