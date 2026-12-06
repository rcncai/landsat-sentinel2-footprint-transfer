"""Separate shared optical path effects from canopy structure in real overlaps."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
import json
import sys

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import least_squares

from hls_v5_bandpass import SHIFTS,ndvi
from hls_v5_observable_test import closest_published
from hls_v5_products import GREEN_SHIFT
from hls_v6_aod_radiative import (SIXS_HOME, circular, coefficients, forward, inverse,
                                  sixs_case)
from hls_v6_atmosphere import BLUE_COEF,normal_factor,prepared_alternative,scene_inputs
from hls_v6_inputs import R6,RESULTS,ROOT,write_json
from hls_v6_overlap_transfer import FEATURES,average,metrics,regr,thin


PHYS = ("B02","B03","B04","B8A")
STRUCTURE = ("B05","B06","B07","B08","B8A","B11","B12")
HEIGHT_KM = {"julich":.111,"harv":.348,"konz":.415,"cper":1.600}
PHYSICAL_TAUS = (.001,.04,.08,.13,.21,.34,.55,.72)
NOISE = np.array([.008,.006,.006,.012])
LIBRARY = R6/"overlap_radiative"


def response_tables(key,camera,a,keep,runtime):
    day = date.fromisoformat(key[1])
    angles = [a["s",b][keep] for b in ("SZA","SAA","VZA","VAA")]
    geometry = [float(np.median(angles[0])),circular(angles[1]),float(np.median(angles[2])),circular(angles[3])]
    info = {"camera":camera,"geometry_deg":geometry,"day":day.day,"month":day.month,"height_km":HEIGHT_KM[key[0]]}
    path = LIBRARY/f"{key[0]}_{key[1]}_lut.json"
    if path.is_file():
        saved = json.loads(path.read_bytes())
        if saved["inputs"]==info and saved["tau"]==list(PHYSICAL_TAUS):
            return saved["values"],sha256(path.read_bytes()).hexdigest()
    if not runtime:
        raise FileNotFoundError(path)
    tasks = [(b,t) for b in PHYS for t in PHYSICAL_TAUS]
    with ThreadPoolExecutor(max_workers=7) as pool:
        response = list(pool.map(lambda task:sixs_case(info,*task),tasks))
    tables = {b:[values for (band,_),values in zip(tasks,response,strict=True) if band==b] for b in PHYS}
    write_json(path,{"inputs":info,"tau":PHYSICAL_TAUS,"values":tables})
    return tables,sha256(path.read_bytes()).hexdigest()


def slopes(phys,a,original,atmosphere,keep,camera):
    bandshift = [BLUE_COEF,GREEN_SHIFT[camera],*SHIFTS[camera]]
    official = a[keep]
    tau = np.clip(atmosphere[keep].astype(float),.008,.70)
    change = np.zeros_like(official)
    for col,(band,(gain,offset)) in enumerate(zip(PHYS,bandshift,strict=True)):
        geom = gain*normal_factor(original,band)[keep]
        raw = (official[:,col]-offset)/geom
        table = phys[band]
        hypothetical_measured = forward(raw,coefficients(table,tau))
        delta = (inverse(hypothetical_measured,coefficients(table,tau+.006))-
                 inverse(hypothetical_measured,coefficients(table,tau-.006)))/.012
        change[:,col] = delta*geom
    return tau,change


def drive(a,tau,derivatives,donor):
    centered = tau-np.median(tau[donor])
    return np.stack([derivatives,derivatives*centered[:,None],a],axis=-1)


def physical_estimate(design,b0,y,donor):
    def residual(z):
        correction = design[donor]@z
        return ((correction+b0[donor]-y[donor])/NOISE).reshape(-1)
    fitted = least_squares(residual,np.zeros(3),bounds=([-.15,-.8,-.07],[.15,.8,.07]),
                           loss="soft_l1",f_scale=.75)
    if not fitted.success:
        raise ValueError(fitted.message)
    return b0+design@fitted.x,fitted.x.tolist()


def area_difference(estimate,truth):
    a = ndvi(*estimate.T)>=.6
    b = ndvi(*truth.T)>=.6
    return {"area_percent_point_error":100*abs(float(np.mean(a))-float(np.mean(b))),
            "area_classification_percent_disagreement":100*float(np.mean(a!=b))}


def score_case(key,m,scene,prior,runtime):
    a,original_alt,alt,keep,_,_,camera = prepared_alternative(m,scene)
    current = np.stack([a["s",band] for band in PHYS],axis=-1)
    actual = np.stack([a["l",band] for band in ("B02","B03","B04","B05")],axis=-1)
    alternates = np.stack([alt[b] for b in PHYS],axis=-1)
    condition = np.stack([a["s",band] for band in FEATURES],axis=-1)
    keep &= np.isfinite(condition).all(axis=-1)&np.isfinite(actual).all(axis=-1)&np.isfinite(current).all(axis=-1)
    keep &= (actual[:,:,:2]>0).all(axis=-1) & (current[:,:,:2]>0).all(axis=-1)
    if keep.sum()<300:
        return {"region":key[0],"day":key[1],"folds":[]}
    table,digest = response_tables(key,camera,a,keep,runtime)
    availability,jac = slopes(table,current,a,original_alt["AOT"],keep,camera)
    x = np.column_stack((condition[keep],alternates[keep],availability,jac))
    structure = np.stack([a["s",band][keep] for band in STRUCTURE],axis=-1)
    r,n = current[keep][:,2:].T
    tr,tn = actual[keep][:,2:].T
    (ar,br),(an,bn) = SHIFTS[camera]
    raw_red,raw_nir = (r-br)/ar,(n-bn)/an
    inputs = pd.DataFrame({"msi_red":raw_red,"msi_nir":raw_nir,"hls_nir":n,"msi_ndvi":ndvi(raw_red,raw_nir)})
    _,rendered,*_ = closest_published(prior[prior.sensor.eq(camera)],inputs)
    base = current[keep].copy()
    base[:,2] = n*(1-rendered)/(1+rendered)
    y = actual[keep]
    pix = np.full(keep.shape,-1,dtype=int)
    pix[keep] = np.arange(keep.sum())
    yy,xx = np.mgrid[:keep.shape[0],:keep.shape[1]]
    quad = (yy >= keep.shape[0]//2).astype(int)*2+(xx >= keep.shape[1]//2).astype(int)
    rows = []
    for k in range(4):
        region = quad==k
        recipient = pix[keep & region]
        donor_mask = keep & (ndimage.distance_transform_edt(~region,sampling=30)>=600)
        if len(recipient)<100 or not donor_mask.any():
            continue
        rc = thin(donor_mask,8)
        donor = pix[rc]
        if len(donor)<30:
            continue
        truth = y[recipient,2:]
        native = current[keep][recipient,2:]
        predicted,phys_params = physical_estimate(drive(base,availability,jac,donor),base,y,donor)
        received = predicted[recipient,2:]
        ordinary = []
        physics_residual = []
        design = np.column_stack((x,base[:,2:]))
        for band in (2,3):
            simple = regr(design[donor],y[donor,band]-base[donor,band],rc,design[recipient])[0]
            structural = regr(structure[donor],(y[donor,band]-predicted[donor,band]),rc,structure[recipient])[0]
            ordinary.append(simple)
            physics_residual.append(structural)
        ratio = np.log(tn/tr)-np.log(n/base[:,2])
        ratio_adjustment = regr(design[donor],ratio[donor],rc,design[recipient])[0]
        ratio_mapped = base[recipient,2:]*np.exp(np.column_stack((-ratio_adjustment,np.zeros(len(recipient)))))
        estimates = {
            "official":native,"published_red":base[recipient,2:],
            "donor_median":base[recipient,2:]+np.median(y[donor,2:]-base[donor,2:],axis=0),
            "same_inputs_spatial_ridge":base[recipient,2:]+np.column_stack(ordinary),
            "same_inputs_ratio_ridge":ratio_mapped,"joint_radiative":received,
            "joint_radiative_then_longwave_structure":received+np.column_stack(physics_residual),
        }
        metrics_all = {name:metrics(v,truth)|area_difference(np.clip(v,.00005,1),truth)
                       for name,v in estimates.items()}
        rows.append({"receiver":k,"n":len(recipient),"donor_n":len(donor),
                     "fitted_effective_aod_gain_triplet":phys_params,"scores":metrics_all})
    return {"region":key[0],"day":key[1],"sixs_lut_sha256":digest,"folds":rows,
            "median_red_response_per_unit_tau":float(np.median(jac[:,2]))}


def main(runtime):
    LIBRARY.mkdir(exist_ok=True)
    if SIXS_HOME.is_dir():
        sys.path.insert(0,str(SIXS_HOME))
    alt = json.loads((RESULTS/"same_msi_alternate_atmosphere_receipts.json").read_bytes())["pairs"]
    native = {(p["area"],p["day"]):p for p in scene_inputs()}
    prior = pd.read_csv(ROOT/"results/hls_bandpass_v5/grassland_paired_spectra.csv")
    output = []
    for p in alt:
        if p["status"]!="ok":
            continue
        k = p["area"],p["day"]
        row = score_case(k,p,native[k],prior,runtime)
        row["date_equal_folds"] = average([r["scores"] for r in row["folds"]])
        output.append(row)
        print(k,{m:round(v["ndvi_mae"],6) for m,v in row["date_equal_folds"].items()},flush=True)
    stats = average([r["date_equal_folds"] for r in output if r["folds"]])
    write_json(RESULTS/"same_overpass_physical_radiative_transfer.json",
               {"protocol":"OVERLAP_RADIATIVE_PROTOCOL.md","dates":output,"equal_date":stats})
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    main("--cached-coefficients" not in sys.argv)
