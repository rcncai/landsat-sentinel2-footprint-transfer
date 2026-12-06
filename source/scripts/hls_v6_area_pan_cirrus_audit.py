"""Test independently observed HLS cirrus channels for the high-PAN-response cases."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import rasterio
from rasterio.warp import Resampling
from scipy.stats import spearmanr

import hls_v6_area_external as area
import hls_v6_blend_external as blend
import hls_v6_blend_area_footprint as footprint
import hls_v6_area_pan_sparse as sparse
from hls_v6_area_pan_usgs_quality import NAMED
from hls_v5_products import credentials,crop
from hls_v6_inputs import R6,RESULTS,ROOT,write_json
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


DIR=R6/"pan_area_cirrus"
RECEIPTS=RESULTS/"PAN_AREA_PAN_CIRRUS_INPUTS.json"
OUT=RESULTS/"PAN_AREA_PAN_CIRRUS_DIAGNOSTIC.json"
BANDS=(("l","B09"),("s","B10"))
DOC="https://hls.gsfc.nasa.gov/spectral-bands/"


def collect():
    loads=[]
    for (root, freeze, manifest), keys in NAMED.items():
        scene=json.loads(freeze.read_bytes())
        inputs=json.loads(manifest.read_bytes())
        optical={(r["area"],r["day"]):r for r in inputs["dates"]}
        catalogue={row["id"]:row for p in scene["source_metadata_sha256"]
                   for row in json.loads((ROOT/p).read_bytes())["records"]}
        for key in keys:
            day=optical[key]
            loads.append((key,catalogue[day["landsat"]],catalogue[day["sentinel"]],scene["centers"][key[0]]))
    tokens=credentials([(k[1],0,l,s) for k,l,s,_ in loads])
    DIR.mkdir(exist_ok=True)

    def acquire(item):
        (a,d),l,s,center=item
        raw={"l":l,"s":s}
        assets=[crop(a,d,k,b,raw[k],tokens,destination=DIR,center=center,path_root=ROOT) for k,b in BANDS]
        return {"area":a,"day":d,"assets":assets}

    with ThreadPoolExecutor(max_workers=6) as pool:
        observed=list(pool.map(acquire,loads))
    write_json(RECEIPTS,{"scope":"only dates previously evaluated; actual two sensors' upper atmosphere bands",
                        "source_doc":DOC,"dates":observed})
    print(sum(v["status"]=="ok" for date in observed for v in date["assets"]),flush=True)


def actual(receipt,g):
    observations={}
    for item in receipt["assets"]:
        if item["status"]!="ok":
            continue
        path=ROOT/item["path"]
        verify_source(path,item["sha256"])
        with rasterio.open(path) as src:
            z=src.read(1).astype(float)
            if src.nodata is not None:
                z[z==src.nodata]=np.nan
            observations[item["side"]]=remap(z*.0001,src.transform,src.crs,*g,Resampling.average)
    return observations


def paired_features(receipt,case,archive,shifts):
    raw,truth,g,zero,valid,real,frames,delta,native,direct,computed=footprint.prepare_transfer(case,shifts)
    images=actual(receipt,g)
    if set(images)!={"l","s"}:
        return {"area":receipt["area"],"day":receipt["day"],"status":"cloud channels incomplete"}
    supported=real&np.isfinite(images["l"]+images["s"])
    x=images["s"][supported]
    y=images["l"][supported]
    delta=x-y
    error=(truth[...,1]-raw[...,1])[supported]
    return {"area":receipt["area"],"day":receipt["day"],"n":int(supported.sum()),
            "quantiles_p10_p50_p90_p99":{"s2_cirrus":np.quantile(x,[.1,.5,.9,.99]).tolist(),
                                         "l30_cirrus":np.quantile(y,[.1,.5,.9,.99]).tolist(),
                                         "s2_minus_l_cirrus":np.quantile(delta,[.1,.5,.9,.99]).tolist()},
            "spearman_of_cirrus_difference_to_original_nir_difference":float(spearmanr(delta,error).statistic)}


def score():
    cases={}
    for listing in (sparse.records_new(),sparse.records_older()):
        _,images,geometry,rows=listing
        for r in rows:
            if not r["overlap_folds"]:
                continue
            key=r["site"],r["day"]
            cases[key]=(images[key],r,geometry["measured"][":".join(key)])
    receipts=json.loads(RECEIPTS.read_bytes())
    evaluation=[paired_features(r,*cases[r["area"],r["day"]]) for r in receipts["dates"]]
    write_json(OUT,{"scope":"cirrus measurements from the same synchronized sensors, exploratory attribution",
                    "sources":RECEIPTS.name,"observations":evaluation})
    for e in evaluation:
        print(e,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("collect","score"))
    {"collect":collect,"score":score}[cli.parse_args().phase]()
