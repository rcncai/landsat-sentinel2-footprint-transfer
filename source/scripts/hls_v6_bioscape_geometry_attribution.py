"""Hold out near infrared while testing placement, view geometry and illumination."""

import argparse
import csv
from functools import lru_cache
from itertools import product
from pathlib import Path

from affine import Affine
import numpy as np
from openpyxl import load_workbook
from rasterio.enums import Resampling
from scipy.ndimage import gaussian_filter

from hls_v5_bandpass import convolution
from hls_v5_products import checksum
from hls_v6_airborne_response_score import hls_numbers, index_values, integrate, load_airborne, measure, overlap_matrix
from hls_v6_airborne_response_windows import OLI2
from hls_v6_atmosphere import BRDF, kernels
from hls_v6_bioscape_hls_witness import AIRBORNE, HLS, VEGETATION_FILES, read, receipt
from hls_v6_bioscape_native_transfer import SCORES as NATIVE_TRIAL
from hls_v6_bioscape_observables import FOLDER, OBS, OUT, VARIABLES, incidence
from hls_v6_inputs import ROOT, write_json
from hls_v6_pareto_case import asset
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


PROTOCOL = OUT/"BIOSCAPE_GEOMETRY_ATTRIBUTION_LOCK.json"
OUTPUT = OUT/"BIOSCAPE_GEOMETRY_ATTRIBUTION_RESULTS.json"
PIXELS = OUT/"BIOSCAPE_GEOMETRY_ATTRIBUTION_PIXELS.csv"
METHODS = ("nominal", "green_registration", "flat_c_factor", "direct_illumination",
           "green_registration_flat_c_factor", "green_registration_and_both_angular_terms")
SHIFTS = sorted(product(range(-16,17,4),repeat=2),key=lambda p:sum(x*x for x in p))


def lock():
    record = {"scope":"Attribution on the previously opened three Cape windows, with no fitted infrared, red, NDVI or NIRv parameters",
              "profiles":{p.relative_to(ROOT).as_posix():checksum(p) for p in (OBS,AIRBORNE,HLS,VEGETATION_FILES[1],VEGETATION_FILES[2],NATIVE_TRIAL,OLI2,Path(__file__))},
              "model_placement":{"shifts_xy_m":SHIFTS,"response":"opposite north/south half official green vs independent OLI-2 green-convolved AVIRIS",
                                 "fit_loss":"Pearson correlation of common-support green high-pass; withheld NIR and independent half green scored after the selection",
                                 "smoothing_sigma_pixels":1.2,"fixed_green_filter_min_fraction":.88},
              "model_angles":"Published HLS band coefficients, actual airborne OBS angles, approximate common solar target from observed L30/S30 SZA and circular SAA average; no re-fitting",
              "model_terrain":"Relative direct-beam incidence divided by horizontal incidence for source/target solar vectors. Direct-only limiting model, terrain geometry from the original OBS. No fitted diffuse share.",
              "grouping":"Same support across shifts and angular models. 0.45 to 0.90 nominal aircraft NDVI; terrain slope subset >=20 deg. Results only by case, no pseudo-replicated interval.",
              "quality":"Aircraft and target incidence ratios above 0.35 with airborne slope up to 50 deg; Fmask as original; all 81 shifted references finite on common support"}
    if PROTOCOL.exists():
        if not isinstance(read(PROTOCOL)["model_placement"]["shifts_xy_m"][0],list):
            raise ValueError("Unexpected locked candidate encoding")
        record["model_placement"]["shifts_xy_m"] = [list(p) for p in SHIFTS]
        if record != read(PROTOCOL):
            raise ValueError("The locked attribution code or parent evidence changed")
    else:
        write_json(PROTOCOL,record)


@lru_cache(maxsize=1)
def green_profile():
    workbook = load_workbook(OLI2,read_only=True,data_only=True)
    try:
        rows = workbook["Green"].iter_rows(max_col=2,values_only=True)
        if next(rows) != ("Wavelength","BA RSR [watts]"):
            raise ValueError("Unexpected official OLI-2 green response worksheet")
        wavelengths, response = np.asarray([p for p in rows if isinstance(p[0],(int,float))]).T
        return wavelengths,np.maximum(response,0.)
    finally:
        workbook.close()


def green_oli2(original):
    with np.load(ROOT/original["path"],allow_pickle=False) as spectra:
        native = spectra["raw"]
        measured = native.astype(np.float32)*spectra["scale"].item()+spectra["offset"].item()
        wave = spectra["wavelengths"]
        w = convolution(wave,np.eye(len(wave)),green_profile())
        if w.size == 0 or abs(w.sum()-1.) > 1e-12 or np.max(np.diff(wave[w>0.])) > 8.:
            raise ValueError("The retained native spectra do not continuously cover OLI-2 green")
        good = (native != spectra["ignore_value"].item()) & (measured >= 0.) & (measured <= 1.2)
        power = good @ w
        return np.divide(np.where(good,measured,0.) @ w,power,out=np.full(good.shape[:2],np.nan),where=power >= .999)


def original_angles(loaded, grid):
    path = ROOT/loaded["path"]
    verify_source(path,loaded["sha256"])
    with np.load(path,allow_pickle=False) as a:
        if Affine(*a["transform"]) != grid[1]:
            raise ValueError("Original reflectance and observation fields no longer share exact support")
        return {k:a[k] for k in VARIABLES}


def shared_solar(record, grid, raw):
    fields = {}
    for k in ("SAA","SZA"):
        same = [asset(record["layers"],side,k)[0]*.01 for side in ("l","s")]
        if k == "SAA":
            x,y = [(fn(np.deg2rad(same[0]))+fn(np.deg2rad(same[1])))*.5 for fn in (np.cos,np.sin)]
            fields[k] = np.rad2deg(np.arctan2(remap(y,*grid[1:],*raw,Resampling.bilinear),
                                              remap(x,*grid[1:],*raw,Resampling.bilinear)))%360.
        else:
            fields[k] = remap(.5*(same[0]+same[1]),*grid[1:],*raw,Resampling.bilinear)
    return fields["SZA"], fields["SAA"]


def angular_models(a, solar_zenith, solar_azimuth):
    sun, view = a["to_sun_zenith"],a["to_sensor_zenith"]
    original = kernels(sun,view,a["to_sun_azimuth"]-a["to_sensor_azimuth"])
    target = kernels(solar_zenith,0.,0.)
    directional = []
    for band in ("B04","B8A"):
        base,g,v = BRDF[band]
        directional.append((base+g*target[0]+v*target[1])/(base+g*original[0]+v*original[1]))
    old = a["cosine_i"]/np.cos(np.deg2rad(sun))
    new = incidence(solar_zenith,solar_azimuth,a["slope"],a["aspect"])/np.cos(np.deg2rad(solar_zenith))
    ok = np.isfinite(old+new) & (old>.35) & (new>.35) & (a["slope"]<=50.) & (view>=0.) & (view<=35.)
    light = np.divide(new,old,out=np.full_like(old,np.nan),where=ok)
    return tuple(directional), light, ok


def highpass(x, usable):
    q = np.isfinite(x) & usable
    filtered = gaussian_filter(np.where(q,x,0.),1.2)
    norm = gaussian_filter(q.astype(float),1.2)
    smooth = np.divide(filtered,norm,out=np.full_like(x,np.nan),where=norm>=.88)
    return np.where(q,x-smooth,np.nan)


def shift_choice(bank, valid, visible):
    hls = highpass(visible,valid)
    airborne = {key:highpass(g,valid) for key,g in bank.items()}
    common = valid & np.isfinite(hls) & np.logical_and.reduce([np.isfinite(g) for g in airborne.values()])
    r,c = np.where(valid)
    if not len(r):
        raise ValueError("No common support for the independent registration experiment")
    half = np.indices(valid.shape)[0] > (r.min()+r.max())/2.
    choices = []
    for side in (False,True):
        learning = common & (half!=side)
        held = common & (half==side)
        if min(learning.sum(),held.sum()) < 12:
            raise ValueError("Too few independently supported green pixels for the two-way placement check")
        correlations = {s:float(np.corrcoef(hls[learning],g[learning])[0,1]) for s,g in airborne.items()}
        if not np.isfinite(tuple(correlations.values())).all():
            raise ValueError("The registration band contains no high-pass variability")
        best = max(correlations,key=correlations.get)
        score = [float(np.corrcoef(hls[held],airborne[s][held])[0,1]) for s in ((0,0),best)]
        choices.append({"held_half":"south" if side else "north","selected_east_south_shift_m":best,
                        "independent_green_corr_before_after":score,"n_fit":int(learning.sum()),"n_green_held":int(held.sum()),
                        "boundary":max(abs(v) for v in best)==16})
    return choices,half


def trial_raster(candidate, observation, layout):
    import rasterio

    source = candidate["saved_nir_raster"]
    verify_source(ROOT/source["path"],source["sha256"])
    with rasterio.open(ROOT/source["path"]) as a:
        if (a.shape,a.transform,a.crs) != layout:
            raise ValueError("The old native-detail control changed support")
        at = a.descriptions.index("s30_add_only_observed_10m_detail")+1
        nir = a.read(at,masked=True).filled(np.nan)
    return index_values(observation[...,0],nir)


def attribution(scene, original, obs, prior):
    name = scene["identifier"]
    current, clear, destination, _ = hls_numbers(scene)
    alternate = trial_raster(prior,current["s"],destination)
    bands, native = load_airborne(original)
    parts = bands["Landsat-9:B4"],bands["Landsat-9:B5"]
    a = original_angles(obs,native)
    solarz,solara = shared_solar(scene,destination,native)
    brdf,light,eligible = angular_models(a,solarz,solara)
    green = np.where(eligible,green_oli2(original),np.nan)
    stages = {"nominal":parts,"flat_c_factor":tuple(v*p for v,p in zip(parts,brdf,strict=True)),
              "direct_illumination":tuple(v*light for v in parts),
              "both_angular_terms":tuple(v*p*light for v,p in zip(parts,brdf,strict=True))}
    matrices = {s:overlap_matrix(native,(destination[0],Affine.translation(s[0],-s[1])*destination[1],destination[2])) for s in SHIFTS}
    green_bank = {s:integrate(op,green,destination[0]) for s,op in matrices.items()}
    at = matrices[(0,0)]
    slope = integrate(at,np.where(eligible,a["slope"],np.nan),destination[0])
    reg = {}

    @lru_cache(maxsize=24)
    def field(k, s):
        op = matrices[s]
        return index_values(*(integrate(op,np.where(eligible,p,np.nan),destination[0]) for p in stages[k]))

    valid = clear & np.isfinite(alternate).all(axis=-1) & np.isfinite(slope)
    valid &= np.logical_and.reduce([np.isfinite(g) for g in green_bank.values()])
    valid &= np.isfinite(field("nominal",(0,0))).all(axis=-1)
    for side in ("l","s"):
        g, _ = asset(scene["layers"],side,"B03")
        shifts,half = shift_choice(green_bank,valid,g*.0001)
        reg[side] = shifts
        pick = [r["selected_east_south_shift_m"] for r in shifts]
        routes = {"nominal":field("nominal",(0,0)),"flat_c_factor":field("flat_c_factor",(0,0)),
                  "direct_illumination":field("direct_illumination",(0,0))}
        for goal,k in (("green_registration","nominal"),("green_registration_flat_c_factor","flat_c_factor"),
                       ("green_registration_and_both_angular_terms","both_angular_terms")):
            routes[goal] = np.where(half[...,None],field(k,pick[1]),field(k,pick[0]))
        current[side] = {"product":current[side],"comparators":routes,"shifts":shifts}
        valid &= np.logical_and.reduce([np.isfinite(v).all(axis=-1) for v in routes.values()])

    dv = field("nominal",(0,0))[...,2]
    veg = valid & (dv>=.45) & (dv<=.90)
    gradients = {"all":valid,"vegetation":veg,"slope20":valid & (slope>=20.)}
    products = {"l30":(current["l"]["product"],current["l"]["comparators"]),
                "s30":(current["s"]["product"],current["s"]["comparators"]),"s30_b08_detail":(alternate,current["s"]["comparators"])}
    scores = {k:{m:{z:measure(p,r[z],q) for z in METHODS} for m,q in gradients.items()} for k,(p,r) in products.items()}
    observations = []
    for r,c in zip(*np.where(valid),strict=True):
        row = {"case":name,"row":int(r),"column":int(c),"vegetation":int(veg[r,c]),"slope_deg":float(slope[r,c])}
        for k,(p,refs) in products.items():
            row |= {f"{k}_nir":float(p[r,c,1]),f"{k}_red":float(p[r,c,0])}
            for method in METHODS:
                row |= {f"{k}_{method}_{n}":float(refs[method][r,c,i]) for i,n in ((0,"red"),(1,"nir"))}
        observations.append(row)
    return {"identifier":name,"n_common":int(valid.sum()),"slope_quantiles_deg":np.nanpercentile(slope[valid],[10,50,90]).tolist(),
            "sun_zenith_approximate_common_target":float(np.nanmedian(solarz)),"green_registration":reg,"metrics":scores},observations


def run():
    lock()
    observed = {r["identifier"]:r for r in read(OBS)["records"]}
    original = {r["identifier"]:r for f in (AIRBORNE,VEGETATION_FILES[1]) for r in read(f)["records"]}
    prior = {r["identifier"]:r for r in read(NATIVE_TRIAL)["records"]}
    summary,pixels = [],[]
    for file in (HLS,VEGETATION_FILES[2]):
        for scene in read(file)["records"]:
            k = scene["identifier"]
            row, data = attribution(scene,original[k],observed[k],prior[k])
            summary.append(row)
            pixels.extend(data)
            print(k,row["n_common"],row["green_registration"],flush=True)
    with PIXELS.open("w",encoding="utf-8",newline="") as path:
        writer = csv.DictWriter(path,fieldnames=tuple(pixels[0]))
        writer.writeheader()
        writer.writerows(pixels)
    write_json(OUTPUT,{"protocol_sha256":checksum(PROTOCOL),"table":receipt(PIXELS),"cases":summary})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","run"))
    if p.parse_args().stage=="freeze":
        lock()
    else:
        run()
