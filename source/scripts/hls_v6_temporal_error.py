"""Measure whether observed co-temporal cross-sensor discrepancies persist."""

from collections import defaultdict
from datetime import date

import numpy as np
import pandas as pd
from rasterio.warp import Resampling, reproject

from hls_v5_bandpass import SHIFTS, ndvi
from hls_v5_observable_test import closest_published
from hls_v6_atmosphere import scene_inputs
from hls_v6_inputs import RESULTS,ROOT,write_json
from hls_v6_multiband import core_support,correlation,read_native


def align(source, data, keep, destination):
    masked = np.full((len(data),*keep.shape),np.nan,dtype=float)
    masked[:,keep] = np.vstack(data)
    if source==destination:
        return masked
    target = np.full((len(data),*destination[0]),np.nan,dtype=float)
    reproject(masked,target,src_crs=source[2],src_transform=source[1],src_nodata=np.nan,
              dst_crs=destination[2],dst_transform=destination[1],dst_nodata=np.nan,
              resampling=Resampling.nearest)
    return target


def acquire():
    region_grids, series = {}, defaultdict(list)
    prior = pd.read_csv(ROOT/"results/hls_bandpass_v5/grassland_paired_spectra.csv")
    for p in sorted(scene_inputs(),key=lambda p:(p["area"],p["day"])):
        a,grid,missing = read_native(p)
        if missing:
            continue
        keep = core_support(a)[0]
        if keep.sum()<100:
            continue
        camera = "Sentinel-2A" if p["sentinel_platform"]=="sentinel-2a" else "Sentinel-2B"
        (r_s,r_b),(n_s,n_b) = SHIFTS[camera]
        official_red,official_nir = a["s","B04"][keep],a["s","B8A"][keep]
        sr,sn = (official_red-r_b)/r_s,(official_nir-n_b)/n_s
        published_inputs = pd.DataFrame({"msi_red":sr,"msi_nir":sn,"hls_nir":official_nir,"msi_ndvi":ndvi(sr,sn)})
        _, published_ndvi, *_ = closest_published(prior[prior.sensor.eq(camera)],published_inputs)
        published_ndvi = np.clip(published_ndvi,-.999999,.999999)
        truth_red,truth_nir = a["l","B04"][keep],a["l","B05"][keep]
        maps = [np.log(official_nir/official_red),np.log(truth_nir/truth_red),
                2*np.arctanh(published_ndvi),official_red,truth_red]
        target = region_grids.setdefault(p["area"],grid)
        result = align(grid,maps,keep,target)
        series[p["area"]].append({"day":p["day"],"platform":camera,"transformed_grid":grid!=target,
                                  "array":result,"tile":p["sentinel"].split(".")[2]})
    return series


def compare(region,chosen,previous):
    a = chosen["array"]
    s,t,p,r,tr = a
    need = t-s
    in_current = np.isfinite(need)
    hist,rows = [],[]
    for earlier in previous:
        old = earlier["array"][1]-earlier["array"][0]
        old_red = earlier["array"][4]-earlier["array"][3]
        paired = in_current & np.isfinite(old)
        if paired.sum()<100:
            continue
        delta = (date.fromisoformat(chosen["day"])-date.fromisoformat(earlier["day"])).days
        rows.append({"region":region, "earlier":earlier["day"],"later":chosen["day"],"days":delta,
                     "same_platform":earlier["platform"]==chosen["platform"],"n":int(paired.sum()),
                     "log_ratio_correlation":correlation(old[paired],need[paired]),
                     "red_residual_correlation":correlation(old_red[paired],(tr-r)[paired]),
                     "same_military_grid":earlier["tile"]==chosen["tile"]})
        if 0 < delta <= 240:
            hist.append(old)
    if not hist:
        return None,rows
    history = np.stack(hist)
    available = np.any(np.isfinite(history),axis=0) & in_current
    v = np.tanh(t[available]/2)
    h = history[:,available]
    day_shift = np.median([np.nanmedian(scene) for scene in history])
    pixel_shift = np.nanmedian(h,axis=0)
    anom = np.stack([row-np.nanmedian(row) for row in history])
    pixel_anomaly = np.nanmedian(anom[:,available],axis=0)
    fields = {"official":s[available],"published":p[available],"past_date_median":s[available]+day_shift,
              "past_pixel_median":s[available]+pixel_shift,
              "past_spatial_anomaly_without_scene_offset":s[available]+pixel_anomaly}
    result = {name:float(np.mean(abs(np.tanh(field/2)-v))) for name,field in fields.items()}
    return {"region":region,"day":chosen["day"],"n":len(v),"previous_dates":len(history),
            "platform":chosen["platform"],"scores_ndvi_mae":result},rows


def main():
    cases, comparisons = [],[]
    for region,series in acquire().items():
        for idx,record in enumerate(series):
            scored,pairs = compare(region,record,series[:idx])
            if scored:
                cases.append(scored)
            comparisons.extend(pairs)
    results = {k:float(np.mean([v["scores_ndvi_mae"][k] for v in cases]))
               for k in cases[0]["scores_ndvi_mae"]} if cases else {}
    write_json(RESULTS/"causal_temporal_residual_persistence.json",
               {"protocol":"TEMPORAL_DIAGNOSTIC_PROTOCOL.md","equal_date_ndvi_mae":results,
                "chronological_test_dates":cases,"all_paired_diagnostics":comparisons})
    print("Dates",len(cases),"Pairs",len(comparisons),results)


if __name__=="__main__":
    main()
