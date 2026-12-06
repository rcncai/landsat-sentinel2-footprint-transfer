"""Issue the prespecified area-integrated HLS product on Sentinel-only pixels."""

import json

import numpy as np
from scipy import ndimage

import hls_v6_blend_area_footprint as area
import hls_v6_blend_product as legacy
from hls_v5_bandpass import ndvi
from hls_v6_joint_band_diagnostic import estimate_ratio
from hls_v6_pareto_case import footprint_audit, metrics, write_raster
from scientific_replay import compare_scientific_result


def issue(scene, directions, expected, directory):
    fields = area.prepare_transfer(scene, directions)
    raw, target, grid, former, eligible, real, frames, atmosphere, native, _, _ = fields
    rr, cc = np.indices(grid[0])
    division = 2*(rr >= grid[0][0]//2) + (cc >= grid[0][1]//2)
    layers = np.full((len(legacy.SPECS), *grid[0]), legacy.NODATA, np.float64)
    locked = {r["quadrant"]: r for r in expected["overlap_folds"]}
    folds = []
    for index, archived in locked.items():
        zone = division == index
        receiver = real & zone
        available = real & (ndimage.distance_transform_edt(~zone, sampling=30) >= 600)
        alternatives = legacy.thin(available, 8)
        selected = legacy.space_filling_indices(alternatives, 32)
        ties = tuple(x[selected] for x in alternatives)
        labels = target[ties]
        weights = 1/(1+(((former[ties]-raw[ties])/[.003,.010])**2).mean(axis=1))
        _, _, aligned, different = frames[index//2]
        valid = (eligible & zone & np.isfinite(native).all(axis=-1) & np.isfinite(atmosphere).all(axis=-1)
                 & np.isfinite(aligned).all(axis=-1) & np.isfinite(different).all(axis=-1))
        if not np.all(valid[receiver]):
            raise ValueError("All scored pixels must be represented in the emitted product")
        coarse = legacy.fit(aligned, different, ties, valid, labels, weights).prediction.clip(.00005, 1.)
        spatial = legacy.fit(native, atmosphere, ties, valid, labels, weights)
        corrected = .5*(estimate_ratio(spatial, spatial, False)[0].clip(.00005, 1.)+coarse)
        if archived["n"] != int(receiver.sum()):
            raise ValueError("The receiver support differed between issuance and evaluation")
        score = metrics(corrected[receiver[valid]], target[receiver])
        reference = archived["limited_donor_scores"]["32"][area.AREA_NO_WARP]
        compare_scientific_result(".json", json.dumps(reference).encode(), json.dumps(score).encode())
        layers[0:2, valid], layers[2:4, valid], layers[4:6, receiver] = raw[valid].T, corrected.T, target[receiver].T
        layers[6, valid] = ndvi(*raw[valid].T)
        layers[7, valid] = ndvi(*corrected.T)
        layers[8, receiver] = ndvi(*target[receiver].T)
        layers[9, valid] = layers[6, valid]*layers[1, valid]
        layers[10, valid] = layers[7, valid]*layers[3, valid]
        layers[11, receiver] = layers[8, receiver]*layers[5, receiver]
        folds.append({"quadrant": index, "n": int(receiver.sum()), "n_issued": int(valid.sum()), "score": score})
    identifier = f"{scene['area']}_{scene['day']}"
    return {"geotiff": write_raster(directory/f"{identifier}_corrected_30m.tif", grid, layers, legacy.SPECS),
            "native_support": footprint_audit(scene, directory/f"{identifier}_original_b8a_support.tif"),
            "n_issued_without_l30_reference": int(((layers[7]!=legacy.NODATA)&(layers[8]==legacy.NODATA)).sum()),
            "folds": folds}
