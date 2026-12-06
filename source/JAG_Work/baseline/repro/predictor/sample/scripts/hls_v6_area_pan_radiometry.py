"""Test whether real PAN brightness predicts cross-sensor narrow NIR residuals."""

import json
from statistics import fmean

from affine import Affine
import numpy as np
from rasterio.warp import Resampling
from scipy import ndimage

import hls_v6_area_external as study
import hls_v6_blend_area_footprint as area
import hls_v6_blend_external as route
import hls_v6_blend_product as method
import hls_v6_joint_sampling as native
from hls_v6_atmosphere import prepared_alternative
from hls_v6_area_radiometric_headroom import optical_fold
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pan_registration_probe import open_raster
from hls_v6_pareto_case import metrics
from hls_v6_spatial_response import remap


OUT = RESULTS / "PAN_AREA_PAN_RADIOMETRIC_HEADROOM.json"
LPAD = "https://doi.org/10.3390/rs9070755"
PORTABLE = "empirical_illumination_residual_inferred_from_actual_pan"


def estimate_offset_and_scale(base, observed):
    """Estimate provider units from matched visible values without red or NIR target labels."""
    split=np.isfinite(base+observed)
    x,y=base[split],observed[split]
    if len(x)<32 or np.ptp(x)<1e-5:
        return None
    data=np.column_stack((np.ones(len(x)),x))
    weight=np.ones(len(x))
    for _ in range(3):
        model = np.linalg.lstsq(data*weight[:,None],y*weight,rcond=None)[0]
        residue=y-data@model
        noise=max(.000001,np.median(abs(residue-np.median(residue))))
        weight=np.sqrt(np.minimum(1.,3*noise/np.maximum(abs(residue),1e-9)))
    if model[1]<=0:
        return None
    return model


def synchronized_pan(case, grid, pan_receipts, green_receipt, measurements):
    raw_pan,pgrid=open_raster(pan_receipts,"p_bands",1)
    qa,qual=open_raster(pan_receipts,"p_mask",1)
    if pgrid!=qual:
        raise ValueError("PAN channel and qa reside on different native grids")
    original=remap(np.where((qa==0)&(raw_pan>0),raw_pan.astype(float),np.nan), pgrid[1],pgrid[2],
                   *grid,Resampling.average)
    raw_red=case["raw_native_assets"]["B04"]
    inputs={"B04":raw_red,"B03":green_receipt}
    scale=case["wrs"]["quantization"]
    green,red=[native.read(inputs,scale,b) for b in ("B03","B04")]
    if green[1]!=red[1]:
        raise ValueError("Known optical source identity changed")
    optical,*_=prepared_alternative(case["alternate"],case)
    blue=optical["s","B02"]
    broad=.4030*red[0]+.5177*green[0]
    _,g,crs=red[1]
    composites=[]
    for vector in measurements:
        row,col=vector["measurement_shift_row_col_metres"]
        corrected=g*Affine.translation(col/g.a,row/abs(g.e))
        part=remap(broad,corrected,crs,*grid,Resampling.average)
        b=method.shifted(np.stack((blue,blue),axis=-1),(row,col),grid[1].a)[...,0]
        composites.append(part+.0802*b)
    return original,composites


def apply_radiometry(observed, synthesized, close, current):
    offset_scale=estimate_offset_and_scale(synthesized[close],observed[close])
    if offset_scale is None:
        return np.full(synthesized.shape,np.nan),np.full(synthesized.shape,np.nan)
    offset,slope=offset_scale
    converted=(observed-offset)/slope
    difference=converted-synthesized
    proportional=current*np.divide(difference,synthesized,out=np.full(difference.shape,np.nan),where=synthesized>.02)
    return difference,proportional


def spatial_teacher(remaining, evidence, receiver):
    rr,cc=np.where(receiver)
    status=(rr//5+cc//5)%2
    finite=np.isfinite(evidence)
    result=[]
    for q in (0,1):
        train=(status==q)&finite
        test=(status!=q)&finite
        if min(train.sum(),test.sum())<40 or np.std(evidence[train])<1e-7:
            continue
        x,y=evidence[train],remaining[train]
        center=np.median(x)
        a,b=np.linalg.lstsq(np.column_stack((np.ones(len(x)),x-center)),y,rcond=None)[0]
        target=remaining[test]
        design=np.clip(evidence[test],x.min(),x.max())-center
        constrained=a+b*design
        initial=np.mean(abs(target-np.median(y)))
        afterwards=np.mean(abs(target-constrained))
        result.append({"absolute_gain_after_reference_informed_offset":float(initial-afterwards),"slope":float(b),
                       "correlation":float(np.corrcoef(evidence[test],target)[0,1]),"n":int(test.sum())})
    return result


def inspect(case,row,geometry,pan,green):
    raw,reference,grid,former,_,real,frames,alt0,source,_,_=area.prepare_transfer(case,geometry)
    measured,compared=synchronized_pan(case,grid,pan,green,geometry)
    rr,cc=np.indices(grid[0])
    quadrant=2*(rr>=grid[0][0]//2)+(cc>=grid[0][1]//2)
    result=[]
    for old in row["overlap_folds"]:
        q=old["quadrant"]
        region=quadrant==q
        target=real&region
        donors=real&(ndimage.distance_transform_edt(~region,sampling=30)>=600.)
        positions=method.thin(donors,8)
        keep=method.space_filling_indices(positions,32)
        subset=tuple(x[keep] for x in positions)
        reliability=1./(1.+(((former[subset]-raw[subset])/[.003,.010])**2).mean(axis=1))
        _,_,coarse,atmos=frames[q//2]
        _,corrected=optical_fold((source,alt0),(coarse,atmos),reference,subset,target,reliability)
        science=metrics(corrected,reference[target])
        study.recompare(science,old["limited_donor_scores"]["32"][area.AREA_NO_WARP])
        difference,dilated=apply_radiometry(measured,compared[q//2],donors,source[...,1])
        y=reference[target,1]-corrected[:,1]
        additives={"pan_visible_residual":difference[target],"pan_relative_illumination":dilated[target]}
        scores={k:spatial_teacher(y,v,target) for k,v in additives.items()}
        result.append({"quadrant":q,"n_frozen_pixels":len(y),"checks":scores})
    return {"area":row["area"],"day":row["day"],"folds":result}


def summarize(rows,regions):
    outcomes={}
    for method in ("pan_visible_residual","pan_relative_illumination"):
        output={}
        for region in regions:
            values=[fmean(v["absolute_gain_after_reference_informed_offset"] for f in r["folds"] for v in f["checks"][method])
                    for r in rows if r["area"]==region and any(f["checks"][method] for f in r["folds"])]
            output[region]={"gain":fmean(values),"positive_dates":sum(x>0 for x in values),"eligible":len(values)}
        outcomes[method]=output
    return outcomes


def run():
    old=json.loads(study.OUT.read_bytes())
    with study.alternate_paths():
        _,images,geometry=route.cases()
    rows=[]
    for r in old["all_frozen_dates"]:
        if not r["overlap_folds"]:
            continue
        key=(r["site"],r["day"])
        ident=":".join(key)
        rows.append(inspect(images[key],r,geometry["measured"][ident],
                            geometry["source_crops"][ident],geometry["green"][ident]))
    summary=summarize(rows,old["regions"])
    write_json(OUT,{"scope":"receiver-informed cross-block prediction to screen new PAN radiometric information",
                    "source_freeze_sha256":old["freeze_sha256"],"spectral_coefficients_source":LPAD,
                    "summary":summary,"rows":rows})
    print(summary,flush=True)


if __name__=="__main__":
    run()
