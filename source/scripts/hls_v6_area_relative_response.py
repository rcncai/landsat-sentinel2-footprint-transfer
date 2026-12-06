"""Test the additional spatial kernel implied by published OLI and MSI response."""

from itertools import product
import json
from unittest.mock import patch

import numpy as np
from scipy import ndimage

import hls_v6_area_detector_footprint as detector
import hls_v6_area_external as study
import hls_v6_area_temporal_headroom as evidence
import hls_v6_blend_area_footprint as area
import hls_v6_blend_product as fit
import hls_v6_joint_sampling as native
import hls_v6_paired_native_statistics as stats
from hls_v5_products import checksum
from hls_v6_atmosphere import normal_factor, prepared_alternative
from hls_v6_inputs import RESULTS, write_json
from hls_v6_joint_band_diagnostic import estimate_ratio
from hls_v6_pan_sparse_transfer import SHIFTS
from hls_v6_pareto_case import NIRV_STATISTIC, metrics
from hls_v6_pareto_statistics import table
from hls_v6_spatial_response import remap
from rasterio.warp import Resampling


OUT = RESULTS / "PAN_AREA_RELATIVE_RESPONSE_DIAGNOSTIC.json"
MEASURED = "wrs_area_plus_relative_oli_msi_response"
ISOTROPIC = "wrs_area_plus_equal_variance_isotropic_response"
MSI_MTF = {"sentinel-2a": {"across": .35, "along": .29},
           "sentinel-2b": {"across": .37, "along": .29}}
MSI_URL = ("https://sentiwiki.copernicus.eu/__attachments/a_9e6ae473aec42af8522ab39a8cefb6c932b875ae49c4e7638546c6cc0fbe506f/"
           "OMPC.CS.APR.005%20-%20S2%20MSI%20Annual%20Performance%20Report%202024%20-%201.1.pdf")
SIGMA_BOX2 = 30.**2 / 12.
COORDS = (-np.sqrt(3.), 0., np.sqrt(3.))
WEIGHTS = (1./6, 2./3, 1./6)


def oriented_covariance(bearing, covariances):
    s, c = np.sin(bearing), np.cos(bearing)
    basis = np.array([[s, -c], [c, s]])
    return (basis * covariances) @ basis.T


def transfer_covariance(optical, grid, case, laboratory):
    l_axis = detector.observation_axis(optical, grid)
    s_axis = detector.observation_axis({("l", band):optical["s", band] for band in ("VZA","VAA")}, grid)
    if l_axis is None or s_axis is None:
        return None, {"has_both_measured_view_axes":False}
    target = detector.sensor_shape(laboratory, case["landsat_platform"])
    l_variance = np.array([np.trapezoid((x-np.trapezoid(x*y,x))**2*y,x) for x,y in target])
    one = MSI_MTF[case["sentinel_platform"]]
    s_variance = -2.*np.log([one["across"],one["along"]]) * (20./np.pi)**2
    relative = oriented_covariance(l_axis,l_variance)-oriented_covariance(s_axis,s_variance)
    candidate, directions = np.linalg.eigh(relative-SIGMA_BOX2*np.eye(2))
    covariance = (directions * np.maximum(candidate,0)) @ directions.T
    return covariance, {"has_both_measured_view_axes":True, "landsat_oli_effective_variance_m2":l_variance.tolist(),
                        "sentinel_msi_inferred_variance_m2":s_variance.tolist(),
                        "untruncated_relative_after_area_variance_m2":candidate.tolist(),
                        "additional_kernel_covariance_m2":covariance.tolist()}


def transfer(image, metadata, grid, covariance, reference):
    if covariance is None or np.trace(covariance) <= 1e-8:
        return reference, 0.
    eigen, vectors = np.linalg.eigh(covariance)
    nodes = [tuple(zip(np.sqrt(x)*np.array(COORDS),WEIGHTS)) if x>1e-8 else ((0.,1.),) for x in eigen]
    answer = np.zeros(reference.shape)
    supported = np.ones(reference.shape,dtype=bool)
    for (a,wa),(b,wb) in product(*nodes):
        x,y = vectors @ [a,b]
        value = reference if a==b==0 else area.area_footprint(metadata,grid,image,(-y,x))
        valid = np.isfinite(value)
        supported &= valid
        answer += np.where(valid, value, 0.) * (wa*wb)
    return np.where(supported,answer,reference),float(supported.mean())


def evaluate(case, archived, geometry, laboratory):
    raw, actual, grid, base, _, real, frames, atmospheric, native_0, *_ = area.prepare_transfer(case,geometry)
    optical, _, _, _, _, _, camera = prepared_alternative(case["alternate"],case)
    metadata = case["wrs"]
    mu = {key:row|{"radiometric_metadata":case["alternate"]["metadata"]} for key,row in case["raw_native_assets"].items()}
    (low, low_grid), (high, high_grid) = (native.read(mu,metadata["quantization"],band) for band in ("B8A","B08"))
    conserved, _ = native.conserved_sharpen(high,high_grid,low,low_grid)
    source = conserved,*high_grid[1:]
    reference = area.area_footprint(metadata,grid,source,(0.,0.))
    nominal = remap(low,low_grid[1],low_grid[2],*grid,Resampling.average)
    factor = SHIFTS[camera][1][0]*normal_factor(optical,"B8A")
    covariance, record = transfer_covariance(optical,grid,case,laboratory)
    isotropic = np.eye(2)*np.trace(covariance)/2. if covariance is not None else None
    candidates = {area.AREA_NO_WARP:native_0}
    for name, value in ((MEASURED,covariance),(ISOTROPIC,isotropic)):
        moved, support = transfer(source,metadata,grid,value,reference)
        record[name+"_grid_support_fraction"] = support
        bands = raw[...,1]+factor*(moved-nominal)
        candidates[name] = area.replace_nir(native_0,bands)
    y,x=np.indices(grid[0])
    q=2*(y>=grid[0][0]//2)+(x>=grid[0][1]//2)
    rows=[]
    for old in archived["overlap_folds"]:
        sector=old["quadrant"]
        here=q==sector
        local=real&here
        remote=real&(ndimage.distance_transform_edt(~here,sampling=30.)>=600.)
        possible=fit.thin(remote,8)
        idx=fit.space_filling_indices(possible,32)
        ties=tuple(v[idx] for v in possible)
        label=actual[ties]
        w=1./(1.+(((base[ties]-raw[ties])/[.003,.010])**2).mean(axis=1))
        _, _, coarse, alt = frames[sector//2]
        regular=fit.fit(coarse,alt,ties,local,label,w).prediction.clip(.00005,1.)
        found={}
        for name, data in candidates.items():
            fitted=fit.fit(data,atmospheric,ties,local,label,w)
            fine=estimate_ratio(fitted,fitted,False)[0].clip(.00005,1.)
            found[name]=metrics(.5*(regular+fine),actual[local])
        expected=old["limited_donor_scores"]["32"]
        study.recompare(found[area.AREA_NO_WARP],expected[area.AREA_NO_WARP])
        found[area.AREA_MEASURED] = expected[area.AREA_MEASURED]
        rows.append({"quadrant":sector,"n":old["n"],"limited_donor_scores":{"32":found}})
    return {k:archived[k] for k in ("area","site","day")} | {"operator":record,"overlap_folds":rows}


def run():
    data=detector.laboratory_shapes()
    rows, parents=[],{}
    for panel, digest, cases, geom, archived in evidence.panels():
        parents[panel]=digest
        for row in archived:
            if not row["overlap_folds"]:
                continue
            key=row["site"],row["day"]
            rows.append(evaluate(cases[key],row,geom["measured"][":".join(key)],data))
        print(panel,len(rows),flush=True)
    with patch.multiple(stats,CANDIDATE=MEASURED,METRICS=stats.METRICS+(NIRV_STATISTIC,)):
        scores=stats.robust_summary(table(rows))
    result={"scope":"relative response development; actual 20 m source field unchanged, target response is integrated",
            "prior_frozen_panels":parents,"msi_measurements_2024_table15":MSI_URL,
            "msi_nyquist_b8a":MSI_MTF,"msi_scope":"Gaussian moments approximate the instrument; unknown effective L2A kernel",
            "landsat_laboratory_reference":detector.USGS_L8, "landsat_laboratory_data_sha256":checksum(detector.XLSX),
            "landsat9_template_constraint":detector.USGS_L9,"scores":scores,"result_rows":rows}
    write_json(OUT,result)
    for name, result in scores["contrasts_to_primary_method"].items():
        for m in ("nir_mae","ndvi_mae","nirv_mae"):
            v=result[m]
            print(name,m,round(v["gain_over_control"],8),v["n_dates_won"],flush=True)


if __name__=="__main__":
    run()
