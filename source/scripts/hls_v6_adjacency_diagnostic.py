"""Measure differential neighborhood scattering on actual HLS paired scenes."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
import json
import sys

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

from hls_v5_bandpass import SHIFTS,ndvi
from hls_v5_observable_test import closest_published
from hls_v6_aod_radiative import SIXS_HOME,circular
from hls_v6_atmosphere import prepared_alternative,scene_inputs
from hls_v6_inputs import R6,RESULTS,ROOT,write_json
from hls_v6_overlap_radiative import HEIGHT_KM
from hls_v6_overlap_transfer import average,metrics


RADIUS = (.060,.180,.540,1.350)
STORE = R6/"adjacency_radiative"
AVAILABLE = ("B04","B8A")


def ring_values(data,valid):
    dim = round(RADIUS[-1]*1000/30)
    component = np.arange(-dim,dim+1)*.03
    distance = np.hypot(component[:,None],component[None,:])
    result,have = [],[]
    for inner,outer in zip(RADIUS[:-1],RADIUS[1:],strict=True):
        select = ((distance>inner)&(distance<=outer)).astype(float)
        n = fftconvolve(valid.astype(float),select,mode="same")
        z = fftconvolve(np.where(valid,data,0),select,mode="same")
        enough = n >= .8*select.sum()
        result.append(np.divide(z,n,out=np.zeros_like(z),where=enough)-data)
        have.append(enough)
    return np.stack(result,axis=-1),np.logical_and.reduce(have)


def path_response(settings):
    from Py6S import AeroProfile,AtmosProfile,Geometry,GroundReflectance,PredefinedWavelengths,Wavelength
    import sixs_bin

    s = sixs_bin.make_wrapper()
    s.geometry=Geometry.User()
    s.geometry.solar_z,s.geometry.solar_a,s.geometry.view_z,s.geometry.view_a = settings["angles"]
    s.geometry.month,s.geometry.day = settings["month_day"]
    profile = AtmosProfile.MidlatitudeSummer if 4<=s.geometry.month<=9 else AtmosProfile.MidlatitudeWinter
    s.atmos_profile = AtmosProfile.PredefinedType(profile)
    s.aero_profile = AeroProfile.PredefinedType(AeroProfile.Continental)
    s.aot550 = settings["aot550"]
    s.altitudes.set_target_custom_altitude(settings["height_km"])
    s.altitudes.set_sensor_satellite_level()
    s.wavelength = Wavelength(getattr(PredefinedWavelengths,settings["passband"]))
    ground = settings["typical_reflectance"]
    ref_deltas = []
    for value in (ground-.009,ground+.009):
        s.ground_reflectance = GroundReflectance.HomogeneousLambertian(value)
        s.run()
        ref_deltas.append(float(s.outputs.apparent_reflectance))
    sensitivity = (ref_deltas[1]-ref_deltas[0])/.018
    if not 0.2 < sensitivity <= 1.2:
        raise ValueError("Unphysical ground reflectance derivative")
    env_min,env_max = max(0,ground-.03),ground+.03
    cumulative = []
    for radius in RADIUS:
        readings = []
        for env in (env_min,env_max):
            s.ground_reflectance = GroundReflectance.HeterogeneousLambertian(radius,ground,env)
            s.run()
            readings.append(float(s.outputs.apparent_reflectance))
        cumulative.append((readings[1]-readings[0])/((env_max-env_min)*sensitivity))
    if min(cumulative)<0 or max(cumulative)>1 or np.max(np.diff(cumulative))>2e-4:
        raise ValueError(f"Unexpected cumulative environmental contribution {cumulative}")
    return settings | {"homogeneous_surface_gain":sensitivity,"outside_radius_gain":cumulative,
                       "ring_gain":(-np.diff(cumulative)).tolist(),"sixs_version":s.outputs.version}


def simulate_case(key,source,keep,alt,aot,camera,runtime):
    filename = STORE/f"{key[0]}_{key[1]}_6sv.json"
    d = date.fromisoformat(key[1])
    settings = []
    for s in ("l","s"):
        z,a,v,u = [source[s,b][keep] for b in ("SZA","SAA","VZA","VAA")]
        geometry = [float(np.median(z)),circular(a),float(np.median(v)),circular(u)]
        for b in AVAILABLE:
            spect = b.removeprefix("B")
            wave = f"S2{camera[-1]}_MSI_{spect}" if s=="s" else ("LANDSAT_OLI_B4" if b=="B04" else "LANDSAT_OLI_B5")
            settings.append({"side":s,"band":b,"angles":geometry,"month_day":[d.month,d.day],
                             "aot550":aot,"height_km":HEIGHT_KM[key[0]],"passband":wave,
                             "typical_reflectance":float(np.clip(np.median(alt[b][keep]),.018,.65))})
    if filename.is_file():
        data = json.loads(filename.read_bytes())
        if data["inputs"]==settings:
            return data["curves"],sha256(filename.read_bytes()).hexdigest()
    if not runtime:
        raise FileNotFoundError(filename)
    with ThreadPoolExecutor(max_workers=4) as pool:
        answer = list(pool.map(path_response,settings))
    write_json(filename,{"inputs":settings,"radii_km":RADIUS,"curves":answer})
    return answer,sha256(filename.read_bytes()).hexdigest()


def score_case(key,m,scene,priors,runtime):
    a,unmapped,alt,keep,_,_,camera = prepared_alternative(m,scene)
    usable = ((a["s","Fmask"] & 63)==0)&(unmapped["SCL"]>.999)
    neighbor = {}
    for b in AVAILABLE:
        v = alt[b]
        good = usable & np.isfinite(v)&(v>.001)&(v<1)
        neighbor[b],supported = ring_values(v,good)
        keep &= supported&good
    if keep.sum()<100:
        return {"area":key[0],"day":key[1],"status":"insufficient_spatial_ring","n":int(keep.sum())}
    ta = np.clip(np.median(unmapped["AOT"][keep]),.004,.7)
    physical,sha = simulate_case(key,a,keep,alt,float(ta),camera,runtime)
    look = {(r["side"],r["band"]):np.array(r["ring_gain"]) for r in physical}
    weight = {s:np.column_stack([neighbor[b][keep]@look[s,b] for b in AVAILABLE]) for s in ("s","l")}
    source = np.column_stack([a["s",b][keep] for b in AVAILABLE])
    truth = np.column_stack((a["l","B04"][keep],a["l","B05"][keep]))
    r,n = source.T
    (ar,br),(an,bn) = SHIFTS[camera]
    rr,nn = (r-br)/ar,(n-bn)/an
    query = pd.DataFrame({"msi_red":rr,"msi_nir":nn,"hls_nir":n,"msi_ndvi":ndvi(rr,nn)})
    _,old,*_ = closest_published(priors[priors.sensor.eq(camera)],query)
    pub_r = n*(1-old)/(1+old)
    differential = weight["s"]-weight["l"]
    options = {"official":source,"published_red_refit":np.column_stack((pub_r,n)),
               "subtract_only_s30_scatter":source-weight["s"],
               "differential_scatter_r_n":source-differential,
               "differential_scatter_red_only":source-differential*[1,0]}
    v0 = ndvi(*source.T)
    gains = abs(ndvi(*(source-differential).T)-v0)
    return {"area":key[0],"day":key[1],"status":"scored","n":int(keep.sum()),"input_aod":float(ta),
            "physics_inputs_sha256":sha,"median_abs_correction":[float(x) for x in np.median(abs(differential),axis=0)],
            "differential_ndvi_abs_quantiles":np.quantile(gains,[.50,.90,.99]).tolist(),
            "ndvi_effect_over_004":float(np.mean(gains>=.004)),
            "scores":{name:metrics(pred,truth) for name,pred in options.items()}}


def main(runtime):
    STORE.mkdir(exist_ok=True)
    if SIXS_HOME.is_dir():
        sys.path.insert(0,str(SIXS_HOME))
    m = json.loads((RESULTS/"same_msi_alternate_atmosphere_receipts.json").read_bytes())["pairs"]
    original = {(p["area"],p["day"]):p for p in scene_inputs()}
    priors = pd.read_csv(ROOT/"results/hls_bandpass_v5/grassland_paired_spectra.csv")
    records = []
    for p in m:
        if p["status"]!="ok":
            continue
        key = p["area"],p["day"]
        record = score_case(key,p,original[key],priors,runtime)
        records.append(record)
        print(key,record["n"],record.get("differential_ndvi_abs_quantiles"),
              {k:round(v["ndvi_mae"],6) for k,v in record.get("scores",{}).items()},flush=True)
    report = average([x["scores"] for x in records if x["status"]=="scored"])
    write_json(RESULTS/"differential_adjacency_observed_products.json",
               {"protocol":"ADJACENCY_DIAGNOSTIC_PROTOCOL.md","equal_dates":report,"dates":records})
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main("--cached-coefficients" not in sys.argv)
