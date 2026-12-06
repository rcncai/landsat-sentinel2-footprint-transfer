"""Measure the influence of independent AOD on real HLS development scenes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
import json
import sys

import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio

from hls_v5_bandpass import SHIFTS, ndvi
from hls_v5_observable_test import closest_published
from hls_v6_atmosphere import normal_factor, prepared_alternative, scene_inputs
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from scientific_replay import verify_source


SIXS_HOME = ROOT / ".research-deps/hls_v6_rt"
BANDS = ("B04", "B8A")
TAUS = (0, .02, .04, .06, .08, .10, .12, .16, .20, .25, .35, .50, .70)
ANCHORS = (0, .22, .68, .095)
ATM_ROOT = R6 / "aod_radiative"


def independent_dates():
    inputs = json.loads((RESULTS/"independent_near_overpass_aeronet.json").read_bytes())["data"]
    station_info = {}
    for line in (R6/"aeronet_sites_v3_master.txt").read_text(encoding="utf8").splitlines():
        fields = line.split(",")
        if fields[0] in {p["station"] for p in inputs}:
            station_info[fields[0]] = [float(v) for v in fields[1:4]]
    out = {}
    for row in inputs:
        key = row["area"], row["date"]
        matches = [a for a in row["observations"] if a["quality"] == "AOD20" and a.get("result")]
        if not matches:
            continue
        if key in out:
            raise ValueError(f"Multiple independent ground stations for {key}")
        source = matches[0]
        file = R6/"aeronet"/source["path"]
        verify_source(file,source["sha256"])
        out[key] = row | {"result": source["result"], "source_receipt":source,
                          "station_lon_lat_m":station_info[row["station"]]}
    return out


def sixs_case(context, band, tau):
    from Py6S import (AeroProfile, AtmosProfile, Geometry, GroundReflectance,
                      PredefinedWavelengths, Wavelength)
    import sixs_bin

    s = sixs_bin.make_wrapper()
    profile = AtmosProfile.MidlatitudeSummer if 4 <= context["month"] <= 9 else AtmosProfile.MidlatitudeWinter
    s.atmos_profile = AtmosProfile.PredefinedType(profile)
    s.aero_profile = AeroProfile.PredefinedType(AeroProfile.Continental)
    s.aot550 = max(tau, .0001)
    s.geometry = Geometry.User()
    s.geometry.solar_z, s.geometry.solar_a, s.geometry.view_z, s.geometry.view_a = context["geometry_deg"]
    s.geometry.month, s.geometry.day = context["month"], context["day"]
    s.altitudes.set_target_custom_altitude(context["height_km"])
    s.altitudes.set_sensor_satellite_level()
    band_id = band.removeprefix("B")
    sensor = "S2A" if context["camera"].endswith("2A") else "S2B"
    s.wavelength = Wavelength(getattr(PredefinedWavelengths, f"{sensor}_MSI_{band_id}"))
    sample = []
    for value in ANCHORS:
        s.ground_reflectance = GroundReflectance.HomogeneousLambertian(value)
        s.run()
        sample.append(float(s.outputs.apparent_reflectance))
    p, y1, y2, observed = sample
    x1, x2 = ANCHORS[1:3]
    e1, e2 = (y1-p)/x1, (y2-p)/x2
    c = (e2-e1)/(e2*x2-e1*x1)
    v = e1*(1-c*x1)
    found = p+v*ANCHORS[3]/(1-c*ANCHORS[3])
    if not 0 < v < 1.05 or not 0 <= c < .6 or abs(found-observed) > 1e-5:
        raise ValueError(f"6SV forward consistency failure {band}/{tau}: {sample}, {p,v,c}")
    return {"tau_550": tau, "p": p, "v": v, "c": c, "independent_forward_residual":found-observed,
            "sixs_version": s.outputs.version}


def radiative_table(key, context, tau, runtime):
    path = ATM_ROOT / f"{key[0]}_{key[1]}_sixs.json"
    desired = {"geometry": context, "tau_grid":sorted({*TAUS,tau}), "anchors":ANCHORS,
               "assumptions":"6SV1.1 continental, midlatitude seasonal, point height, Lambertian"}
    desired = json.loads(json.dumps(desired))
    product = json.loads(path.read_bytes()) if path.is_file() else None
    if product is not None and product["inputs"] == desired:
        return product["bands"]
    if not runtime:
        raise FileNotFoundError(f"Need generated physical coefficient table {path}")
    tasks = [(band,x) for band in BANDS for x in desired["tau_grid"]]
    with ThreadPoolExecutor(max_workers=6) as pool:
        values = list(pool.map(lambda task: sixs_case(context,*task), tasks))
    bands = {b:[v for (k,_),v in zip(tasks,values,strict=True) if k==b] for b in BANDS}
    write_json(path,{"inputs":desired,"bands":bands})
    return bands


def coefficients(table, tau):
    bins = [x["tau_550"] for x in table]
    if np.min(tau) < bins[0] or np.max(tau) > bins[-1]:
        raise ValueError("AOD outside physical LUT support")
    return [np.interp(tau,bins,[x[key] for x in table]) for key in ("p","v","c")]


def forward(reflectance, coefficients):
    p,v,c = coefficients
    return p+v*reflectance/(1-c*reflectance)


def inverse(toa, coefficients):
    p,v,c = coefficients
    return (toa-p)/(v+c*(toa-p))


def circular(values):
    values = np.deg2rad(values)
    return float(np.rad2deg(np.arctan2(np.mean(np.sin(values)),np.mean(np.cos(values))))%360)


def scene_geometry(source, keep, station, key, camera, grid):
    lon,lat,height = station
    _,transform,crs = grid
    x,y = Transformer.from_crs(4326,crs,always_xy=True).transform(lon,lat)
    cols = transform.c + transform.a * (np.arange(keep.shape[1])+.5)
    rows = transform.f + transform.e * (np.arange(keep.shape[0])+.5)
    near = np.hypot(cols[None,:]-x,rows[:,None]-y) <= 1_000
    angular = {b:source["s",b] for b in ("SZA","SAA","VZA","VAA")}
    geom_keep = near & np.logical_and.reduce([np.isfinite(x) for x in angular.values()])
    if not geom_keep.any():
        raise ValueError(f"No actual HLS geometry at station in {key}")
    geom = [(circular if b.endswith("AA") else lambda x:float(np.median(x)))(v[geom_keep])
            for b,v in angular.items()]
    d = date.fromisoformat(key[1])
    return near,{"geometry_deg":geom, "month":d.month, "day":d.day, "camera":camera,
                 "height_km":max(0,height/1000)}


def per_case(areas, match, scene, ground, prior, measured, runtime):
    key = match["area"], match["day"]
    a, raw, mapped, keep, _, _, camera = prepared_alternative(match,scene)
    raw_hls_red = next(x for x in scene["layers"] if x["side"]=="s" and x["band"]=="B04")
    with rasterio.open(ROOT/raw_hls_red["path"]) as raster:
        grid = raster.shape, raster.transform, raster.crs
    near, context = scene_geometry(a,keep,ground["station_lon_lat_m"],key,camera,grid)
    tau = ground["result"]["aod_550_median"]
    keep &= (raw["AOT"] >= 0) & (raw["AOT"] <= TAUS[-1])
    keep &= np.logical_and.reduce([(raw[b] > 0) & (raw[b] <= ANCHORS[2]) for b in BANDS])
    top = {}
    if measured:
        for layer in measured["layers"]:
            path = ROOT/layer["path"]
            verify_source(path,layer["sha256"])
            with rasterio.open(path) as raster:
                if (raster.shape,raster.transform,raster.crs) != grid:
                    raise ValueError(f"Actual TOA support differs on {key}")
                z = raster.read(1)
                top[layer["band"]] = np.where(z != raster.nodata,z,np.nan)
        keep &= np.logical_and.reduce([np.isfinite(top[b]) & (top[b] > 0) & (top[b] < 1) for b in BANDS])
    if keep.sum() < 50:
        return {"region":key[0], "date":key[1], "status":"insufficient_scene_support",
                "n":int(keep.sum()),"has_measured_toa":bool(top)}

    physical = radiative_table(key,context,tau,runtime)
    f_aot, g_aot, native_aot, constant_aot, raw_error = {}, {}, {}, {}, {}
    for b,(slope,intercept) in zip(BANDS,SHIFTS[camera],strict=True):
        simulated = forward(raw[b][keep],coefficients(physical[b],raw["AOT"][keep]))
        check = inverse(simulated,coefficients(physical[b],raw["AOT"][keep]))
        if not np.allclose(check,raw[b][keep],atol=1e-12,rtol=0):
            raise ValueError("Equal-AOD inversion did not recover the input")
        factor = normal_factor(a,b)[keep]*slope
        independent = coefficients(physical[b],tau)
        f_aot[b] = factor*inverse(simulated,independent)+intercept
        if top:
            observed = top[b][keep]
            g_aot[b] = factor*inverse(observed,independent)+intercept
            native_aot[b] = factor*inverse(observed,coefficients(physical[b],raw["AOT"][keep]))+intercept
            constant_aot[b] = factor*inverse(observed,coefficients(physical[b],.1))+intercept
            raw_error[b] = float(np.mean(abs(simulated-observed)))

    r0,n0 = (a["s",b][keep] for b in BANDS)
    r1,n1 = (mapped[b][keep] for b in BANDS)
    rt,nt = a["l","B04"][keep],a["l","B05"][keep]
    (ra,rb),(na,nb) = SHIFTS[camera]
    raw_red,raw_nir = (r0-rb)/ra,(n0-nb)/na
    pub_input = pd.DataFrame({"msi_red":raw_red,"msi_nir":raw_nir,"hls_nir":n0,"msi_ndvi":ndvi(raw_red,raw_nir)})
    _, pub_vi, *_ = closest_published(prior[prior.sensor.eq(camera)],pub_input)
    pub_red = n0*(1-pub_vi)/(1+pub_vi)
    alt_r = r1/n1*n0
    measures = {"hls_official":(r0,n0), "published_refitted_red":(pub_red,n0), "sen2cor":(r1,n1),
                "sen2cor_equal_brightness":(alt_r,n0), "equal_blend":(.5*(r0+alt_r),n0),
                "aeronet_perturb_red_only":(f_aot["B04"],n1),
                "aeronet_perturb_red_nir":(f_aot["B04"],f_aot["B8A"])}
    if top:
        measures |= {"aeronet_measured_toa_red_only":(g_aot["B04"],n1),
                     "aeronet_measured_toa_red_nir":(g_aot["B04"],g_aot["B8A"]),
                     "sen2cor_aod_same_measured_toa_red_nir":(native_aot["B04"],native_aot["B8A"]),
                     "fixed_aod_same_measured_toa_red_nir":(constant_aot["B04"],constant_aot["B8A"])}
    record = {"region":key[0], "date":key[1], "status":"scored","station":ground["station"],"sixs":context,
              "has_measured_toa":bool(top),"ground_aod_550":tau,"ground_n":ground["result"]["n"],
              "sen2cor_atm_approx_toa_vs_actual_mae":raw_error,
              "sixs_coefficients_sha256":sha256(
                  (ATM_ROOT/f"{key[0]}_{key[1]}_sixs.json").read_bytes()).hexdigest(), "strata":{}}
    for name, mask in areas.items():
        pixels = near[keep] if mask=="near" else np.ones(keep.sum(),dtype=bool)
        count = int(pixels.sum())
        row = {"n":count,"scores":{}}
        if count >= 50:
            vt = ndvi(rt[pixels],nt[pixels])
            row["median_scene_aod_550"] = float(np.median(raw["AOT"][keep][pixels]))
            row["signed_perturb_red_change"] = float(np.median(f_aot["B04"][pixels]-r1[pixels]))
            for method,(r,n) in measures.items():
                ro,no = r[pixels],n[pixels]
                v = ndvi(ro,no)
                if not np.isfinite(v).all():
                    raise ValueError(f"Inconsistent valid support {key} {method}")
                row["scores"][method] = {"ndvi_mae":float(np.mean(abs(v-vt))),
                                         "ndvi_bias":float(np.mean(v-vt)),
                                         "red_mae":float(np.mean(abs(ro-rt[pixels]))),
                                         "nir_mae":float(np.mean(abs(no-nt[pixels])))}
        record["strata"][name] = row
    return record


def average(rows):
    if not rows:
        return {}
    methods = set.intersection(*(set(x) for x in rows))
    return {method:{name:float(np.mean([row[method][name] for row in rows])) for name in rows[0][method]}
            for method in sorted(methods)}


def score(runtime, direct):
    ATM_ROOT.mkdir(exist_ok=True)
    if SIXS_HOME.is_dir():
        sys.path.insert(0,str(SIXS_HOME))
    native = {(p["area"],p["day"]):p for p in scene_inputs()}
    independent = independent_dates()
    matches = json.loads((RESULTS/"same_msi_alternate_atmosphere_receipts.json").read_bytes())["pairs"]
    prior = pd.read_csv(ROOT/"results/hls_bandpass_v5/grassland_paired_spectra.csv")
    direct_sources = {}
    if direct:
        real = json.loads((RESULTS/"native_msi_l1c_receipts.json").read_bytes())["pairs"]
        direct_sources = {(x["area"],x["day"]):x for x in real if x["status"]=="ok"}
        if not direct_sources:
            raise ValueError("No actual measured TOA receipts")
    records = []
    areas = {"within_1km":"near","full_crop":"full"}
    for m in matches:
        key = m["area"],m["day"]
        if key in independent and (not direct or key in direct_sources):
            record = per_case(areas,m,native[key],independent[key],prior,direct_sources.get(key),runtime)
            records.append(record)
            print(key,{k:v["n"] for k,v in record.get("strata",{}).items()},flush=True)
    combined = {k:average([r["strata"][k]["scores"] for r in records if r.get("strata",{}).get(k,{}).get("scores")])
                for k in areas}
    target = "aeronet_6sv_real_toa_development.json" if direct else "aeronet_6sv_aod_perturbation_development.json"
    write_json(RESULTS/target,{"protocol":"results/hls_v6/AOD_RADIATIVE_PROTOCOL.md",
                              "experimental_mode":"measured Sentinel L1C" if direct else "Sen2Cor reconstruction and controlled AOD perturbation",
                              "equal_date":combined, "dates":records})
    print(json.dumps(combined,indent=2))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("perturb","actual"))
    cli.add_argument("--cached-coefficients",action="store_true")
    options = cli.parse_args()
    score(not options.cached_coefficients,options.action=="actual")
