"""Bound detector-scale response effects on observed vegetation spectra."""

from xml.etree.ElementTree import fromstring
from zipfile import ZipFile
import json

import numpy as np
import pandas as pd

from hls_v5_bandpass import RAW,SHIFTS,convolution,flox_measured,ndvi,responses
from hls_v6_inputs import R6,RESULTS,write_json
from hls_v6_spectral_shape import SOURCE_SPECTRA_SHA256
from scientific_replay import verify_source


XML_BANDS = ("B1","B2","B3","B4","B5","B6","B7","B8","B8A")
DET_ROOT = R6/"esa_per_detector_2026_v1.zip"


def sensor_curves():
    origin = json.loads((R6/"esa_per_detector_2026_receipt.json").read_bytes())
    verify_source(DET_ROOT,origin["archive_sha256"])
    data = {}
    with ZipFile(DET_ROOT) as archive:
        for member in archive.namelist():
            root = fromstring(archive.read(member))
            tag = root.find("header/Sensor").text
            p = root.find("Data")
            w = np.fromstring(p.find("SR_WL").text,dtype=float,sep=" ")
            if not np.all(np.diff(w)==1) or w[0] != 400:
                raise ValueError("Unexpected ESA wavelength calibration grid")
            data[tag] = {}
            for band in p.findall("Band"):
                b = band.attrib["name"]
                if b not in XML_BANDS:
                    continue
                tags = [f"SR_{b}_D{n:02d}" for n in range(1,13)]
                averages = [n for n in band if n.tag not in tags]
                if len(averages)!=1 or "AV" not in averages[0].tag:
                    raise ValueError(f"Missing official average response {tag}/{b}")
                curves = np.vstack([np.fromstring(x.text,dtype=float,sep=" ")
                                    for x in [*map(band.find,tags),averages[0]]])
                if curves.shape!=(13,len(w)) or not np.isfinite(curves).all() or np.min(curves)<0:
                    raise ValueError(f"Unexpected calibration values {tag}/{b}")
                data[tag][b]=(w,curves)
    if set(data)!={"S2A","S2B","S2C"}:
        raise ValueError("Incomplete instrument data")
    return data


def measurements():
    local = RAW/"Pred_BM.csv"
    verify_source(local,SOURCE_SPECTRA_SHA256)
    d = pd.read_csv(local)
    wavelengths = np.arange(500,951,10,dtype=float)
    source = d[[f"X{int(x)}nm" for x in wavelengths]].to_numpy()
    ok = np.isfinite(source).all(axis=1)&((source>=0)&(source<=1)).all(axis=1)
    for kind in sorted(d.Clim.unique()):
        take = ok & d.Clim.eq(kind).to_numpy()
        yield f"field {kind}",wavelengths,source[take]
    for _,label,w,x in flox_measured(430,950):
        yield label,w,x
    for place in ("barataria","gulf_coast"):
        entry = json.loads((R6/f"emit_{place}_receipt.json").read_bytes())["patch"]
        path = R6/entry["local_path"]
        verify_source(path,entry["local_sha256"])
        with np.load(path,allow_pickle=False) as observation:
            good_wave = observation["good_wavelength"]>0
            w = observation["wavelength"][good_wave]
            cube = observation["reflectance"][:,:,good_wave]
            x = cube.reshape(-1,cube.shape[-1])
        good = np.isfinite(x).all(axis=1)&((x>-.03)&(x<=1)).all(axis=1)
        yield f"EMIT {place}",w,x[good]


def summarize(data):
    return {"median":float(np.median(data)),"p95":float(np.quantile(data,.95)),
            "max":float(np.max(data))}


def integration(w,x,response):
    axis,curve = response
    supported = (w[0]<=axis)&(axis<=w[-1])
    if np.min(curve[:,supported].sum(axis=-1)/curve.sum(axis=-1))<.995:
        return None
    covered = axis[supported]
    samples = np.vstack([np.interp(covered,w,row) for row in x])
    kw = curve[:,supported].copy()
    kw[:,[0,-1]] *= .5
    return samples@(kw/kw.sum(axis=-1)[:,None]).T


def detector_bound(curves,oli):
    rows = []
    for name,wavelength,spectra in measurements():
        if len(spectra)==0:
            continue
        r,n = [convolution(wavelength,spectra,b) for b in oli]
        index = ndvi(r,n)
        keep = np.isfinite(index)&(index>=.45)&(index<=.90)&(r>0)&(n>0)
        if not keep.any():
            rows.append({"data":name,"available":len(spectra),"vegetation":0})
            continue
        spectra = spectra[keep]
        for family,sensor in SHIFTS.items():
            camera = "S2"+family[-1]
            integrate = {b:n for b,t in curves[camera].items()
                         if (n:=integration(wavelength,spectra,t)) is not None}
            r,n = [a*integrate[b]+c for (a,c),b in zip(sensor,("B4","B8A"),strict=True)]
            vintage = ndvi(r[:,-1],n[:,-1])
            regular = ndvi(r[:,:12],n[:,:12])
            upper = ndvi(r[:,:12].min(axis=1),n[:,:12].max(axis=1))
            lower = ndvi(r[:,:12].max(axis=1),n[:,:12].min(axis=1))
            potential = np.maximum(abs(upper-vintage),abs(lower-vintage))
            all_bands = {b:summarize(np.max(abs(v[:, :12]-v[:,[-1]]),axis=1)) for b,v in integrate.items()}
            results = {"data":name,"platform":family,"available":len(keep),"vegetation":int(keep.sum()),
                       "detector_pair_abs_ndvi_upper_envelope":summarize(potential),
                       "same_detector_abs_ndvi_envelope":summarize(np.max(abs(regular-vintage[:,None]),axis=1)),
                       "fraction_either_det_at_least_0_004":float(np.mean(potential>=.004)),
                       "max_detector_absolute_reflectance_departure_by_band":all_bands}
            rows.append(results)
            print(name,family,int(keep.sum()),results["detector_pair_abs_ndvi_upper_envelope"],flush=True)
    return rows


def main():
    instrument = sensor_curves()
    metadata = {}
    for name,items in instrument.items():
        metadata[name] = {}
        for band,(w,values) in items.items():
            centers = (values*w).sum(axis=1)/values.sum(axis=1)
            metadata[name][band] = {"min_center_nm":float(centers[:-1].min()),
                                    "max_center_nm":float(centers[:-1].max()),
                                    "avg_curve_center_nm":float(centers[-1])}
    outcomes = detector_bound(instrument,responses()["Landsat-8"])
    write_json(RESULTS/"esa_detector_spectral_headroom.json",
               {"protocol":"DETECTOR_RESPONSE_PROTOCOL.md","calibration_centers":metadata,
                "real_spectra_controlled_results":outcomes})


if __name__=="__main__":
    main()
