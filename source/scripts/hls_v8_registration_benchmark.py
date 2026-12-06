"""Test physical 30 m observation footprints against ordinary common-grid registration."""

from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import numpy as np
from rasterio.enums import Resampling
from scipy.ndimage import distance_transform_edt
from skimage.registration import phase_cross_correlation

from hls_v5_products import checksum
from hls_v6_inputs import ROOT, write_json
import hls_v6_landsat8_c1_prospective_trial as trial
import hls_v6_landsat_pan_footprint_phase as existing
from hls_v6_pareto_case import asset
from scientific_replay import verify_source


BASE = ROOT / "deliverables" / "hls_v8_final"
LOCK = BASE / "data" / "V8_COMPARATOR_PROTOCOL.json"
OUT = BASE / "data" / "V8_COMPARATOR_RESULTS.json"
G, F = existing.geometry, existing.PHYSICAL
SHIFT = G.SHIFT
MATCHED = "registered_matched_30m_pan"
CUBIC = "common_30m_cubic_same_subpixel_estimator"
PHASE = "common_30m_averaged_subpixel_phase_correlation"
CUBIC_PHASE = "common_30m_cubic_subpixel_phase_correlation"
REPEAT = "refit_matched_30m_same_common_training_mask"
METHODS = (MATCHED, REPEAT, CUBIC, PHASE, CUBIC_PHASE, "native_30m_visible", "same_day_swir1", "mean_swir1_visible")


def phase(target, source, train):
    iy, ix = np.where(train)
    subset = np.s_[iy.min():iy.max()+1, ix.min():ix.max()+1]
    valid = train[subset]
    edge = distance_transform_edt(np.pad(valid,1))[1:-1,1:-1]
    taper = np.square(np.sin(.5*np.pi*np.minimum(edge/5.,1.)))
    left, right = [np.where(valid,taper*(z[subset]-np.mean(z[train])),0.) for z in (target,source)]
    move, _, _ = phase_cross_correlation(left,right,upsample_factor=40,normalization="phase")
    return np.clip(move,-1.3,1.3)


def representations(case, saved, native, green):
    visible, coarse, msi, msi_grid = F.native_visible(case,green,native)
    image, pg = F.open_raster(saved["panchromatic"],"p_bands",1)
    qa, qg = F.open_raster(saved["panchromatic"],"p_mask",1)
    if pg!=qg or coarse[1].a!=30. or pg[1].a!=15.:
        raise ValueError("Expected the true registered 15 m PAN and 30 m grid")
    pan = np.where((qa==0)&(image>0),image*.0001,np.nan)
    fields = ((pan,pg),(msi,msi_grid))
    samples = [tuple(F.hp(F.on_grid(F.on_grid(a,src,coarse,kernel),coarse,pg,Resampling.bilinear)) for a,src in fields)
               for kernel in (Resampling.average,Resampling.cubic)]
    return samples, F.hp(F.on_grid(visible,coarse,pg,Resampling.bilinear)), pg


def compare(case, saved, native, qa, green):
    for receipt in (*native["layers"], *saved["panchromatic"].values(), green):
        verify_source(ROOT/receipt["path"],receipt["sha256"])
    arrays, visible, pg = representations(case,saved,native,green)
    common = np.logical_and.reduce([np.isfinite(a) for a in (visible,*(x for pair in arrays for x in pair))])
    kernel_difference = [float(np.sqrt(np.mean((a[common]-b[common])**2))) for a,b in zip(*arrays,strict=True)]
    if np.min(kernel_difference)<=1e-8:
        raise ValueError("Physical average and common-grid cubic must be distinct inputs on both platforms")
    frame = asset(case["layers"],"s","Fmask")[1]
    cut = frame[1].f+frame[1].e*frame[0][0]*.5
    north = pg[1].f+pg[1].e*(np.indices(common.shape)[0]+.5)>cut
    original = saved["offsets"]
    fixed = dict(zip((MATCHED,"native_30m_visible","same_day_swir1","mean_swir1_visible"),
                     (original[x] for x in (F.DEGRADED,G.VISIBLE,G.SWIR,G.MEAN)),strict=True))
    trained = {m:[] for m in (REPEAT,CUBIC,PHASE,CUBIC_PHASE)}
    for held_north in (True,False):
        train = common & (north!=held_north)
        for (a,b), correlation, fourier in zip(arrays,(REPEAT,CUBIC),(PHASE,CUBIC_PHASE),strict=True):
            move,start,end = F.fit_shift(a,b,train)
            trained[correlation].append({SHIFT:(15.*move).tolist(),"training_before_after":[start,end],"training_n":int(train.sum())})
            trained[fourier].append({SHIFT:(15.*phase(a,b,train)).tolist(),"training_n":int(train.sum())})
    methods = fixed | trained
    independent = G.independent.independent_swir2(G.swir.raster_inputs(case)[G.swir.SWIR2],methods,G.anchors.anchor_support(qa),frame)
    if len(independent)!=2:
        raise ValueError("A method affects the two independent held SWIR2 panels")
    return {"offsets":methods,"independent_swir2":independent,"rms_input_difference_between_kernels":kernel_difference,
            "scores":{k:{"mae":fmean(h["loss"][k] for h in independent)} for k in METHODS}}


def run():
    old = trial.PRIOR
    earlier = ((old.data.INPUTS,"dates"),(old.geometry.OUT,"dates"),(old.geometry.LANDSAT,"records"),(old.cohort.QUALITY,"records"))
    prospective = ((trial.inputs.INPUTS,"dates"),(trial.measured.OUT,"dates"),(trial.inputs.INPUTS,"dates"),(trial.inputs.quality.OUT,"records"))
    pinned = {p.relative_to(ROOT).as_posix():checksum(p) for p,_ in (*earlier,*prospective)}
    pinned[Path(__file__).relative_to(ROOT).as_posix()] = checksum(Path(__file__))
    declaration = {"scope":"V8 post-disclosure literature-control benchmark on the complete two panels. No new regions and no condition selected using held outcomes.",
                   "primary_locked_v7_branch":"whole_area_identical_estimator_pan_on_30m_footprints",
                   "single_factor":"Common 30 m grid using cubic resampling versus physically averaged support. A second contrast holds support fixed and uses Guizar-Sicairos subpixel phase correlation.",
                   "phase_implementation":"scikit-image phase normalization; 40x Fourier refinement; fixed mask taper; same 19.5 m displacement bound",
                   "methods":list(METHODS),"evaluation":"Same opposite-half training and held SWIR2. Report original Landsat 8 prospective regions separately.",
                   "success":"Positive date and region paired 95% interval and positive means in both regions for the asserted strong comparator. Preserve 0.004 benefit to official and 0.002 NDVI margin in original 32-donor use case.",
                   "files_sha256":pinned}
    LOCK.parent.mkdir(parents=True,exist_ok=True)
    if LOCK.exists():
        if trial.inputs.read(LOCK)!=declaration:
            raise ValueError("The locked conventional-comparator experiment changed")
    else:
        write_json(LOCK,declaration)
    observations = []
    for label,group in (("Landsat 9 retrospective",earlier),("Landsat 8 prospective cohort",prospective)):
        cases, shifts, native, quality = [trial.inputs.by_date(trial.inputs.read(p)[field]) for p,field in group]
        for key,geometry in shifts.items():
            if geometry["status"]!="scored_geometry":
                continue
            case, l30, green = cases[key],native[key],geometry["sentinel_visible"]
            if group is prospective:
                visible = geometry["native_visible_geometry_receipts"]
                case = case | {"raw_native_assets":case["raw_native_assets"]|{"B04":visible["B04"]}}
                l30, green = case["native_oli"],visible["B03"]
            outcome = compare(case,geometry,l30,quality[key],green)
            observations.append({"area":key[0],"day":key[1],"panel":label}|outcome)
            print(*key,*(round(outcome["scores"][m]["mae"],5) for m in (MATCHED,CUBIC,PHASE,CUBIC_PHASE)),flush=True)
    with patch.multiple(G.paired,CANDIDATE=MATCHED,METRICS=("mae",)):
        result = {label:G.paired.robust_summary([r for r in observations if label=="all" or r["panel"]==label])
                  for label in ("all","Landsat 8 prospective cohort","Landsat 9 retrospective")}
    write_json(OUT,{"lock_sha256":checksum(LOCK),"paired":result,"dates":observations})


if __name__ == "__main__":
    run()
