"""Separate observable registration from relative illumination on the fixed mountain dates."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage

from hls_v5_products import checksum
from hls_v6_bioscape_hls_witness import read
from hls_v6_inputs import ROOT, write_json
from hls_v6_pareto_case import footprint_audit, write_raster
import hls_v6_relief_blind_inputs as source
import hls_v6_relief_product_model as model
import hls_v6_relief_shortwave_geometry as shortwave
from scientific_replay import verify_source


P, R = model.P, model.R
LOCK = source.BASE / "RELIEF_GEOMETRY_FALLBACK_PROTOCOL.json"
OUT = source.BASE / "RELIEF_GEOMETRY_FALLBACK_OUTCOME.json"
PRIMARY = "qualified_pan_or_swir1_area_with_rebased_illumination"
AUTO = "qualified_pan_or_swir1_area_without_terrain"
AFTER = "qualified_geometry_area_with_postfit_illumination"
OFFICIAL = "official"
RAW = "official_with_direct_illumination"
GEOMETRIES = ("zero_area", "qualified_15m_pan_area", "qualified_30m_pan_area", "swir1_area", "reverse_swir1_area", AUTO)
REBASINGS = ("zero_area", "swir1_area")
SWIR_RIDGE = "area_with_swir_terrain_bandwise_ridge"
ALL_RIDGE = "area_with_pan_swir_terrain_bandwise_ridge"
ALL_NO_TERRAIN = "area_with_pan_swir_bandwise_ridge"
CLASSICAL = (model.C_CORRECTION, model.SCS_C, model.ER)
CONTROLS = (RAW, *GEOMETRIES, AFTER, *(k+"_rebased_illumination" for k in REBASINGS), SWIR_RIDGE, ALL_RIDGE,
            ALL_NO_TERRAIN, *(k+"_after_area" for k in CLASSICAL), *CLASSICAL)
TEMPORAL = P.temporal
SHIFT = shortwave.SHIFT


def declare():
    dependencies = (source.PLAN, source.NUMERICAL, source.OPTICAL, source.GEOMETRY,
                    source.TERRAIN, source.ENDPOINTS, source.SWITCH, source.PRE_SUN, shortwave.OUT, shortwave.LOCK, shortwave.visible.OUT,
                    Path(__file__), Path(model.__file__), Path(R.__file__))
    declaration = {"scope":"Secondary experiment after two of twelve dates had original frozen target scores. The other ten had no target scores. Registration requalification was based only on source geometry.",
                   "geometry_choice":"Use actual 30 m matched PAN if original PAN quality passed, else existing opposite-half SWIR1 shifts. Unavailable SWIR1 half uses zero. Held SWIR2 does not select the product route.",
                   "candidate":PRIMARY,"controls":CONTROLS,"donors":32,"holdout_buffer_m":600,
                   "steep_degrees":model.STEEP_DEG,"map_date_selection":"First eligible calendar date per area",
                   "files_sha256":{p.relative_to(ROOT).as_posix():checksum(p) for p in dependencies}}
    declaration["controls"] = list(declaration["controls"])
    source.store_once(LOCK, declaration)


def displacement(original, swir):
    usable_pan = original["status"] == "scored_geometry"
    original15 = original["offsets"][P.geometry.PAN] if usable_pan else shortwave.ZERO
    matched30 = original["offsets"][P.geometry.physical.DEGRADED] if usable_pan else shortwave.ZERO
    swir1 = swir["swir1_estimates"]
    reverse = [{SHIFT:[-x for x in half[SHIFT]]} for half in swir1]
    return dict(zip(GEOMETRIES, (shortwave.ZERO, original15, matched30, swir1, reverse, matched30 if usable_pan else swir1), strict=True))


def area_sources(case, directions):
    cache = {}
    result = {}
    for method, d in directions.items():
        shifts = tuple(tuple(half[SHIFT]) for half in d)
        if shifts not in cache:
            cache[shifts] = P.area.prepare_transfer(case,d)
        result[method] = cache[shifts]
    return result


def predictions(prepared, quadrant, ties, weights, target, out, outside, d, waves, pan, directions):
    arrays = {}
    fit = {}
    ratio = d["ratio"]
    raw = prepared[AUTO][0]
    labels = target[ties]
    shared = {}
    for key in GEOMETRIES:
        part = prepared[key]
        if id(part) not in shared:
            shared[id(part)] = R.donor_predictions(part,quadrant,ties,weights,labels,out)
        fit[key] = shared[id(part)]
        arrays[key] = fit[key][0]
    normalized = labels/ratio[ties][:,None]
    for dst, src in ((PRIMARY,AUTO),*((k+"_rebased_illumination",k) for k in REBASINGS)):
        arrays[dst] = R.donor_predictions(prepared[src],quadrant,ties,weights,normalized,out)[0]*ratio[out,None]
    arrays[OFFICIAL] = raw[out]
    arrays[RAW] = raw[out]*ratio[out,None]
    arrays[AFTER] = arrays[AUTO]*ratio[out,None]
    established = model.established_terrain(raw,target,d,ties,weights,out)
    arrays.update(established)
    for name in CLASSICAL:
        v,r,b = established[name],raw[out],arrays[AUTO]
        arrays[name+"_after_area"] = b+(v-r) if name==model.ER else b*v/r
    _, residual, groups = fit[AUTO]
    measured, visible = pan
    frame = prepared[AUTO][2]
    shift = directions[AUTO][quadrant//2][SHIFT]
    observed, _, swir2 = R.observations(measured,visible[quadrant//2],waves,shift,frame,outside,out)
    swir1 = R.log_ratio(waves["l","B06"],R.swir.moved(waves["s","B11"],shift,frame))
    swir1 = R.recenter(swir1,outside)
    spectral = (raw[...,0],raw[...,1],swir1,swir2)
    terrain = (np.log(ratio),d["s"][0],d["l"][0],np.deg2rad(d["slope"]))
    all_bands = (*spectral,observed[R.PAN_ONLY])
    for name, features in ((SWIR_RIDGE,(*spectral,*terrain)), (ALL_RIDGE,(*all_bands,*terrain)), (ALL_NO_TERRAIN,all_bands)):
        x = np.stack(features,axis=-1)
        arrays[name] = arrays[AUTO]*np.exp(model.donor_ridge(x[ties],residual,weights,groups,x[out]))
    return {name:np.clip(arrays[name],.00005,1.) for name in (OFFICIAL,PRIMARY,*CONTROLS)}


def score_case(case, qualification, original, shift, terrain, pan, emit):
    directions = displacement(original,shift)
    estimates = area_sources(case,directions)
    raw, target, frame, refzero = estimates[AUTO][:4]
    receivers = np.logical_and.reduce([v[5] for v in estimates.values()])
    receivers &= np.logical_and.reduce([np.isfinite(z).all(axis=-1) for v in estimates.values() for f in (*v[6],*v[10]) for z in f])
    d = model.geometry(case,terrain,frame)
    yy, xx = np.indices(frame[0])
    partitions = 2*(yy>=frame[0][0]//2)+(xx>=frame[0][1]//2)
    validity, _ = source.interval.anchor_support(qualification)
    waves = R.shortwave(case,frame)
    pans = R.pan.synchronized_pan(case,frame,pan,case["raw_native_assets"]["B03"],directions[AUTO])
    series, steep_series, folds = [], [], []
    keep = d["valid"] & (d["slope"]>=model.STEEP_DEG)
    names = (OFFICIAL,PRIMARY,AUTO,"swir1_area",ALL_RIDGE)
    layers = np.full((len(names)+4,*frame[0]),-9999.,dtype=float)
    for q in range(4):
        part = partitions==q
        out = receivers & part
        outside = receivers & (ndimage.distance_transform_edt(~part,sampling=30.)>=600.)
        candidates = R.transfer.thin(outside,8)
        if out.sum()<100 or len(candidates[0])<32:
            continue
        selection = R.transfer.space_filling_indices(candidates,32)
        ties = tuple(a[selection] for a in candidates)
        weights = 1./(1.+(((refzero[ties]-raw[ties])/[.003,.010])**2).mean(axis=1))
        array = predictions(estimates,q,ties,weights,target,out,outside,d,waves,pans,directions)
        steep = keep[out]
        folds.append({"quadrant":q,"n":int(out.sum()),"steep_eligible_pixels":int(steep.sum()),
                      "limited_donor_scores":{"32":{k:P.scorer.swir.metrics(v,target[out]) for k,v in array.items()}},
                      "steep_scores":{k:P.scorer.swir.metrics(v[steep],target[out][steep]) for k,v in array.items()} if steep.any() else {}})
        yi,xi = np.where(out)
        e,n = frame[1]*(xi+.5,yi+.5)
        coords = np.floor(np.column_stack((e,n))/30).astype(np.int64)
        values = np.column_stack((TEMPORAL.nirv(target[out]),*(TEMPORAL.nirv(v) for v in array.values())))
        met = validity[out]
        series.append((coords[met], values[met])); steep_series.append((coords[met&steep],values[met&steep]))
        if emit:
            layers[:,out] = np.stack((*(array[k][:,1] for k in names),target[out][:,1],d["slope"][out],d["ratio"][out],np.full(out.sum(),float(q))))

    def time(rows):
        if not rows:
            return None
        xy,v = (np.concatenate(a) for a in zip(*rows,strict=True))
        if not len(xy):
            return None
        return {"coordinates":xy,"keys":xy[:,0]*1_000_000+xy[:,1],"values":v,"crs":frame[2].to_wkt()}

    key = case["area"],case["day"]
    product = None
    if folds and emit:
        output = source.BASE/f"{key[0]}_{key[1]}_secondary_geometry_nir.tif"
        product = write_raster(output,frame,layers,(*[f"{name} narrow NIR" for name in names], "L30 narrow NIR", "GLO-30 slope degrees",
                                                       "Relative illumination ratio", "Held quadrant"),dtype="float64")
    record = {"area":key[0],"day":key[1],"overlap_folds":folds,"geometry_route":"matched_pan30" if original["status"]=="scored_geometry" else "swir1_with_unavailable_half_zero",
              "conserved_support":footprint_audit(case,None) if folds else {},"product":product}
    return record, time(series),time(steep_series)


def run(write=True):
    if write and OUT.exists():
        raise FileExistsError("The first secondary geometry/terrain result must be retained")
    declare()
    frozen = read(source.PLAN)
    inputs = read(source.NUMERICAL)
    for path,digest in inputs["files_sha256"].items():
        verify_source(ROOT/path,digest)
    plan = frozen | {"candidate":PRIMARY,"strongest_same_information_controls":CONTROLS}
    assets = {(r["area"],r["day"]):r for r in read(source.OPTICAL)["dates"]}
    endpoints = source.optical.by_date(read(source.ENDPOINTS)["dates"])
    original = source.optical.by_date(read(source.GEOMETRY)["dates"])
    independent = source.optical.by_date(read(shortwave.OUT)["dates"])
    pan = source.optical.by_date(read(shortwave.visible.OUT)["cases"])
    qa = source.optical.by_date(read(source.PRE_SUN)["records"])
    surfaces = {r["area"]:r for r in read(source.TERRAIN)["sources"]}
    earned,cover,days,schedules = set(),[],[],({}, {})
    for key,case in sorted(assets.items()):
        if case["status"]!="ok":
            continue
        record,a,b = score_case(case,qa[key],original[key],independent[key],surfaces[key[0]],pan[key]["source_pan"],write and key[0] not in earned)
        days.append(record)
        if record["overlap_folds"]:
            earned.add(key[0])
        if selected := [f | {"n":f["steep_eligible_pixels"],"limited_donor_scores":{"32":f["steep_scores"]}}
                        for f in record["overlap_folds"] if f["steep_eligible_pixels"]]:
            cover.append(record | {"overlap_folds":selected})
        for curves,payload in zip(schedules,(a,b),strict=True):
            if payload is not None:
                curves[key] = payload
        print(*key,record["geometry_route"],len(record["overlap_folds"]),sum(f["n"] for f in record["overlap_folds"]),flush=True)
    time = []
    for schedule in schedules:
        results = []
        for area,book in read(source.SWITCH)["site_summary"].items():
            for row in book["selected_nonoverlapping_intervals"]:
                anchor,other = row["switch_day"],row["l30_only_day"]
                if (area,anchor) not in schedule:
                    continue
                with patch.object(TEMPORAL,"PRIOR_GATED",{}):
                    _,_,estimate = model.legacy.change(schedule[area,anchor],endpoints[area,other],anchor,other,plan)
                if estimate is not None:
                    results.append({"area":area,"dates":sorted((anchor,other)),"sentinel_day":anchor}|estimate)
        with patch.object(TEMPORAL,"PRIOR_GATED",{}):
            time.append({"intervals":results,"summary":TEMPORAL.summary(results,plan)})
    output = {"lock_sha256":checksum(LOCK),"all_pixels":P.scorer.summarize(days,plan),"steep_pixels":P.scorer.summarize(cover,plan),
              "actual_90m_switch_all":time[0],"actual_90m_switch_steep":time[1],"dates":days}
    if write:
        write_json(OUT,output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay",action="store_true")
    run(write=not parser.parse_args().replay)
