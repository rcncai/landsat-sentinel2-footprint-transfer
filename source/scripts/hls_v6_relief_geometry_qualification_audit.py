"""Explain the strict 15 m geometry attrition without using L30 target reflectance."""

from itertools import product
from pathlib import Path

import numpy as np
from rasterio.enums import Resampling
from scipy import ndimage

from hls_v5_products import checksum
from hls_v6_bioscape_hls_witness import read, receipt
from hls_v6_inputs import ROOT,write_json
from hls_v6_pareto_case import asset
from hls_v6_pan_registration_probe import fit_shift,hp,open_raster
import hls_v6_relief_blind_inputs as data
from hls_v6_relief_product_model import geometry
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


LOCK = data.BASE/"POST_SOURCE_GEOMETRY_DIAGNOSTIC_RULES.json"
OUT = data.BASE/"NATIVE_PAN_QUALITY_FAILURE_ANALYSIS.json"
TESTS = tuple(product((15,30),(False,True)))


def declare():
    record = {"scope":"Non-target geometry diagnosis; retain the first original frozen trial without changing it. Read only input visible geometry, masks and DEM.",
              "expected_half_min_pixels":4000,"zero_offset_training_correlation_min":.60,"bands_used":["PAN","native C2 green and red for exact WRS grid","S2 B03/B04", "Fmask","SZA/SAA"],
              "fixed_comparisons":[[m,x] for m,x in TESTS],"radiometric_control":"Use the existing frozen q_L/q_S at receiver and no optical outcome fit",
              "input_map_sha256":checksum(data.OPTICAL),"observables_sha256":checksum(data.TERRAIN),"script_sha256":checksum(Path(__file__)),
              "historical_geometry_sha256":checksum(data.GEOMETRY)}
    if LOCK.exists() and read(LOCK)!=record:
        raise ValueError("The source-only geometry diagnostic changed")
    elif not LOCK.exists():
        write_json(LOCK,record)


def examine(case, surface, pan, raw_green, raw_red):
    from hls_v6_joint_sampling import read as native_read

    frame = asset(case["layers"],"s","Fmask")[1]
    ras,pg = open_raster(pan,"p_bands",1)
    flags,pg_mask = open_raster(pan,"p_mask",1)
    if pg!=pg_mask or pg[1].a!=15.:
        raise ValueError("The fixed source pan and quality grid differ")
    wide = np.where((flags==0)&(ras>0.),ras*.0001,np.nan)
    spectral = {"B03":raw_green,"B04":raw_red}
    green,red = [native_read(spectral,case["wrs"]["quantization"],k) for k in ("B03","B04")]
    if green[1]!=red[1]:
        raise ValueError("The independently measured native MSI support differs for red and green")
    v = .48*green[0]+.52*red[0]
    mult = geometry(case,surface,frame)["ratio"]
    calibration = asset(case["native_oli"]["layers"],"l","green")[1]
    fine = remap(v,*green[1][1:],*pg,Resampling.average)
    averaged = lambda a,b:remap(a,*b[1:],*calibration,Resampling.average)
    view = lambda a:remap(a,*calibration[1:],*pg,Resampling.bilinear)
    associated = {15:(wide,fine),30:(view(averaged(wide,pg)),view(averaged(v,green[1])))}
    scale = remap(mult,*frame[1:],*pg,Resampling.bilinear)
    y = np.indices(pg[0])[0]
    north = pg[1].f+pg[1].e*(y+.5)>frame[1].f+frame[1].e*frame[0][0]*.5
    assessed = []
    for spacing,transport in TESTS:
        target,source = associated[spacing]
        if transport:
            source = source*scale
        t,s = hp(target),hp(source)
        selected = np.isfinite(t+s)
        values = []
        for trained in (True,False):
            fit = selected & (north==trained)
            held = selected & (north!=trained)
            if fit.sum()<4000:
                values.append({"n_in_fit_half":int(fit.sum()),"n_in_other_half":int(held.sum()),"passed":False,"reason":"calibration_samples"})
                continue
            offset,zero,fitted = fit_shift(t,s,fit)
            other = ndimage.shift(s,offset,order=1,mode="constant",cval=np.nan,prefilter=False)
            okay = held & np.isfinite(other)
            val = [float(np.corrcoef(t[okay],q[okay])[0,1]) for q in (s,other)] if okay.sum()>=2 else None
            values.append({"n_in_fit_half":int(fit.sum()),"n_in_other_half":int(okay.sum()),"geometry_shift_row_col_m":(offset*15).tolist(),
                           "fit_zero_and_fitted_correlations":[zero,fitted],"independent_zero_and_fitted_correlations":val,
                           "passed":bool(okay.sum()>=4000 and zero>=.60),"reason":"valid" if okay.sum()>=4000 and zero>=.60 else
                           "holdout_samples" if okay.sum()<4000 else "low_zero_offset_correlation"})
        assessed.append({"pixel_support_m":spacing,"q_transport_of_native_sentinel":transport,"passes_unchanged_quality":all(z["passed"] for z in values),"halves":values})
    return assessed


def run():
    declare()
    source = read(data.OPTICAL)
    verify_source(data.PLAN,source["freeze_sha256"])
    terrain = {r["area"]:r for r in read(data.TERRAIN)["sources"]}
    results = []
    for case in source["dates"]:
        key = case["area"],case["day"]
        if case["status"]!="ok":
            continue
        stem = f"{key[0]}_{key[1]}"
        path = data.DATA/"evaluation_grid_pan"
        pan = {"p_bands":receipt(path/f"{stem}_observed_pan_hls15.tif"),"p_mask":receipt(path/f"{stem}_quality_mask.tif")}
        native = []
        for k in ("B03","B04"):
            normalized = path/f"{stem}_{k}_verified_native_coordinates.tif"
            native.append(receipt(normalized) if normalized.is_file() else case["raw_native_assets"][k])
        values = examine(case,terrain[key[0]],pan,*native)
        print(*key,[(r["pixel_support_m"],r["q_transport_of_native_sentinel"],r["passes_unchanged_quality"],
                      [round(z.get("fit_zero_and_fitted_correlations",[0])[0],3) for z in r["halves"]]) for r in values],flush=True)
        results.append({"area":key[0],"day":key[1],"methods":values,"source_pan":pan})
    write_json(OUT,{"geometry_diagnostic_lock_sha256":checksum(LOCK),"cases":results})


if __name__=="__main__":
    run()
