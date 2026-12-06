"""Check whether actual MSI cirrus-sensitive reflectance identifies HLS residuals."""

import json

import numpy as np
import rasterio

from hls_v5_bandpass import ndvi
from hls_v6_atmosphere import prepared_alternative,scene_inputs
from hls_v6_inputs import RESULTS,ROOT,write_json
from hls_v6_multiband import correlation
from scientific_replay import verify_source


def score_case(exact,match,scene):
    source,_,mapped,keep,_,_,camera = prepared_alternative(match,scene)
    l1 = {}
    for value in exact["layers"]:
        if value["band"] not in ("B09","B10","B8A"):
            continue
        path = ROOT/value["path"]
        verify_source(path,value["sha256"])
        with rasterio.open(path) as src:
            z = src.read(1)
            l1[value["band"]] = np.where(z==src.nodata,np.nan,z)
    keep &= np.logical_and.reduce([np.isfinite(v) for v in (*l1.values(),source["s","B07"])])
    keep &= (l1["B8A"]>.04) & (l1["B10"]>=0)
    if keep.sum()<100:
        return {"n":int(keep.sum()),"status":"insufficient_data"}
    ground_proxy = source["s","B8A"][keep]
    edge = source["s","B07"][keep]/ground_proxy
    ice = l1["B10"][keep]
    vapour = l1["B09"][keep]/l1["B8A"][keep]
    hls_r = source["s","B04"][keep]
    hls_n = source["s","B8A"][keep]
    r = source["l","B04"][keep]
    n = source["l","B05"][keep]
    hls_ndvi = ndvi(hls_r,hls_n)
    alternate = ndvi(mapped["B04"][keep],mapped["B8A"][keep])
    tests = {"hls_s_minus_l_red":hls_r-r,
             "hls_s_minus_l_ndvi":hls_ndvi-ndvi(r,n),
             "hls_s_minus_l_blue":source["s","B02"][keep]-source["l","B02"][keep],
             "hls_s_minus_sen2cor_red": hls_r-mapped["B04"][keep],
             "hls_s_minus_sen2cor_ndvi":hls_ndvi-alternate,
             "water_absorbing_ratio_B09_to_8A":vapour}
    blocks = np.argwhere(keep)//16
    definitions = np.column_stack((blocks,np.floor(ground_proxy/.025),np.floor(edge/.04))).astype(int)
    _,index = np.unique(definitions,axis=0,return_inverse=True)
    changes = []
    for b in np.unique(index):
        inside = index==b
        if inside.sum()<20:
            continue
        scoped = ice[inside]
        a,z = np.quantile(scoped,[.2,.8])
        low,high = scoped<=a,scoped>=z
        gap = float(np.median(scoped[high])-np.median(scoped[low]))
        if gap < .0005:
            continue
        changes.append({"block":definitions[inside][0,:2].tolist(),"n":int(low.sum()+high.sum()),
                        "b10_high_minus_low":gap,
                        **{k:float(np.median(v[inside][high])-np.median(v[inside][low])) for k,v in tests.items()}})
    spatial = {}
    for key in {tuple(r["block"]) for r in changes}:
        part = [r for r in changes if tuple(r["block"])==key]
        spatial[key] = {name:float(np.median([r[name] for r in part])) for name in tests}
    contrast = {k:float(np.median([r[k] for r in spatial.values()])) for k in tests} if spatial else {}
    return {"status":"scored","camera":camera,"n":int(keep.sum()),
            "actual_quantiles_b10":np.quantile(ice,[.01,.1,.5,.9,.99]).tolist(),
            "fraction_b10_above_esa_thin_threshold":float(np.mean(ice>.012)),
            "day_unstratified_correlation":{k:correlation(ice,v) for k,v in tests.items()},
            "matched_block_count":len(spatial),"median_block_contrast":contrast,"matched_strata":changes}


def main():
    exact = json.loads((RESULTS/"native_msi_l1c_receipts.json").read_bytes())["pairs"]
    alternate = json.loads((RESULTS/"same_msi_alternate_atmosphere_receipts.json").read_bytes())["pairs"]
    inputs = {(p["area"],p["day"]):p for p in scene_inputs()}
    matches = {(p["area"],p["day"]):p for p in alternate if p["status"]=="ok"}
    rows = []
    for receipt in exact:
        key = receipt["area"],receipt["day"]
        if receipt["status"]!="ok" or key not in matches:
            continue
        row = score_case(receipt,matches[key],inputs[key])
        rows.append({"area":key[0],"day":key[1],**row})
        print(key,row["status"],row.get("matched_block_count"),row.get("actual_quantiles_b10"),row.get("median_block_contrast"))
    write_json(RESULTS/"actual_l1c_cirrus_context.json",
               {"protocol":"THIN_CLOUD_DIAGNOSTIC_PROTOCOL.md","cases":rows})


if __name__=="__main__":
    main()
