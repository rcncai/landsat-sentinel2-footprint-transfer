"""Check native Landsat quality flags and independent same-sensor processing."""

import json
from statistics import fmean

import numpy as np
import rasterio
from rasterio.warp import Resampling

import hls_v6_blend_area_footprint as area
import hls_v6_area_pan_sparse as pan
import hls_v6_area_pan_common_gain as common
from hls_v6_area_pan_usgs_quality import OUT as RECEIPTS
from hls_v6_atmosphere import normal_factor, prepared_alternative
from hls_v6_inputs import RESULTS,ROOT,write_json
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


OUT=RESULTS/"PAN_AREA_PAN_QA_LEADING_EXAMPLES.json"


def asset(entry, field, grid, resampling):
    origin=next(r for r in entry["sources"] if r["band"]==field)
    if origin["status"]!="ok":
        raise ValueError("Native source acquisition is incomplete")
    source=ROOT/origin["path"]
    verify_source(source,origin["sha256"])
    with rasterio.open(source) as f:
        a=f.read(1).astype(float)
        if f.nodata is not None:
            a[a==f.nodata]=np.nan
        return remap(a,f.transform,f.crs,*grid,resampling)


def measure(entry,scene,old,geometry,photos,green):
    original,truth,g,previous,eligible,real,frames,atmos,_,_,_=area.prepare_transfer(scene,geometry)
    pixel=asset(entry,"qa_pixel",g,Resampling.nearest)
    aerosol=asset(entry,"qa_aerosol",g,Resampling.nearest)
    alternate=asset(entry,"nir08",g,Resampling.cubic)*.0000275-.2
    p=np.nan_to_num(pixel).astype("uint16")
    a=np.nan_to_num(aerosol).astype("uint16")
    optical,_,_,_,_,_,_=prepared_alternative(scene["alternate"],scene)
    reversed_angles={(side,b):optical["l" if side=="s" else "s",b]
                     for side in ("l","s") for b in ("SZA","VZA","SAA","VAA") if ("l" if side=="s" else "s",b) in optical}
    alternate=alternate*normal_factor(reversed_angles,"B8A")
    flags={"native_cloud_or_shadow":((p&62)!=0),
           "native_cloud_confidence_medium_or_high":((p>>8)&3)>=2,
           "native_aerosol_invalid_or_interpolated":((a&2)==0)|((a&32)!=0),
           "native_high_aerosol":((a>>6)&3)==3}
    yy,xx=np.indices(g[0])
    q=2*(yy>=g[0][0]//2)+(xx>=g[0][1]//2)
    scopes=iter(old["overlap_folds"])
    report=[]

    def account(outputs,rel,donors,error,budget,membership,shape):
        r=next(scopes)
        idx=r["quadrant"]
        receiver=real&(q==idx)
        values=common.extend(outputs,rel,donors,error,budget,membership,shape)
        frozen=outputs[area.AREA_NO_WARP][:,1]
        reestimated=values[common.RAW][:,1]
        l30=truth[receiver,1]
        local=alternate[receiver]
        filter_ok=np.isfinite(pixel[receiver]+aerosol[receiver]+local)
        data={"n":int(receiver.sum()),"n_original_l2":int(filter_ok.sum()),"quadrant":idx,
              "mean_abs_frozen_nir_error":float(abs(frozen-l30).mean()),
              "mean_abs_corrected_nir_error":float(abs(reestimated-l30).mean()),
              "abs_native_L2_minus_HLS_L30":float(abs(local[filter_ok]-l30[filter_ok]).mean()),
              "frozen_error_to_alternative_L2":float(abs(local[filter_ok]-frozen[filter_ok]).mean()),
              "pan_scaled_error_to_alternative_L2":float(abs(local[filter_ok]-reestimated[filter_ok]).mean()),
              "qa_hit_rate_on_original_receivers":{name:float(x[receiver][filter_ok].mean()) for name,x in flags.items()}}
        hits={}
        error_base=abs(frozen-l30)
        error_gain=error_base-abs(reestimated-l30)
        for name, flag in flags.items():
            flagged=flag[receiver]&filter_ok
            clear=(~flag[receiver])&filter_ok
            hits[name]={label:{"n":int(i.sum()),"nir_base_mae":float(error_base[i].mean()),
                               "nir_mae_gain":float(error_gain[i].mean())} if any(i) else None
                        for label,i in (("flagged",flagged),("unflagged",clear))}
        report.append(data|{"score_by_independent_processor_flag":hits})
        return {}

    pan.inspect(scene,old,geometry,photos,green,additional_predictions=account)
    summary={k:fmean(x[k] for x in report) for k in ("mean_abs_frozen_nir_error","mean_abs_corrected_nir_error",
                                                    "abs_native_L2_minus_HLS_L30","frozen_error_to_alternative_L2",
                                                    "pan_scaled_error_to_alternative_L2")}
    incidence={k:fmean(x["qa_hit_rate_on_original_receivers"][k] for x in report) for k in flags}
    return {"area":entry["area"],"day":entry["day"],"pan_sentinel_minutes":entry["minutes_from_sentinel"],
            "scores":summary,"mean_qa_hit_rate_in_same_receivers":incidence,"folds":report}


def run():
    candidate={}
    for source in (pan.records_new(),pan.records_older()):
        _,scenes,geometry,rows=source
        for r in rows:
            if r["overlap_folds"]:
                key=(r["site"],r["day"])
                candidate[key]=(scenes[key],r,geometry)
    evaluation=[]
    receipts=json.loads(RECEIPTS.read_bytes())
    for row in receipts["examples"]:
        key=row["area"],row["day"]
        scene,r,geometry=candidate[key]
        tag=":".join(key)
        result=measure(row,scene,r,geometry["measured"][tag],geometry["source_crops"][tag],geometry["green"][tag])
        evaluation.append(result)
        print(key,result["scores"],result["mean_qa_hit_rate_in_same_receivers"],flush=True)
    write_json(OUT,{"scope":"alternative native processing of the same Landsat instrument; no independent ground data",
                    "quality_definition":receipts["source_doc"], "qa_source_ledger":RECEIPTS.name,"rows":evaluation})


if __name__=="__main__":
    run()
