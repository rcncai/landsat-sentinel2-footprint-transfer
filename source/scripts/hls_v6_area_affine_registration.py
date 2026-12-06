"""Test a bounded affine displacement against independently observed HLS SWIR edges."""

from statistics import fmean
from unittest.mock import patch

import numpy as np
import rasterio
from pyproj import Transformer
from scipy import ndimage, optimize
from rasterio.enums import Resampling

import hls_v6_area_temporal_headroom as portfolio
import hls_v6_joint_sampling as native
import hls_v6_paired_native_statistics as statistics
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v6_pan_registration_probe import hp, open_raster
from hls_v6_pareto_case import asset
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_AFFINE_GEOMETRY_DEVELOPMENT.json"
TRANSLATION = "translation_outside_receiver"
AFFINE = "affine_outside_same_receiver"
FORMER = "registered_other_half_translation"
NO_WARP = "without_displacement"
LABELS = (NO_WARP,FORMER,TRANSLATION,AFFINE)
SIGMA_CAP_PIXELS = 3./15
ANCHOR_CAP_PIXELS = 1.3


def positions(case, green, pan_record):
    metadata = case["alternate"]
    verify_source(ROOT/metadata["metadata"], metadata["xml_sha256"])
    bandmap = {"B03":green, "B04":case["raw_native_assets"]["B04"]}
    (g, shape), (r, second) = (native.read(bandmap,case["wrs"]["quantization"],b) for b in ("B03","B04"))
    p, grid = open_raster(pan_record,"p_bands",1)
    mask, mask_grid = open_raster(pan_record,"p_mask",1)
    if shape != second or grid != mask_grid or shape[2] != grid[2] or grid[1].a != 15.:
        raise ValueError("Relative displacement requires the same valid observed projected region")
    image = hp(np.where((mask == 0) & (p > -10000),p*.0001,np.nan))
    surrogate = hp(remap(.48*g+.52*r,shape[1],shape[2],*grid,Resampling.average))
    item = next(a for a in case["layers"] if a["side"] == "s" and a["band"] == "B04")
    verify_source(ROOT/item["path"],item["sha256"])
    with rasterio.open(ROOT/item["path"]) as source:
        frame = source.shape, source.transform, source.crs
    return image, surrogate, grid, frame


def design(row, col, shape):
    return np.column_stack((np.ones(len(row)), (row-(shape[0]-1)*.5)/(shape[0]*.5),
                            (col-(shape[1]-1)*.5)/(shape[1]*.5)))


def normalized(v):
    return (v-v.mean())/max(v.std(),1e-12)


def calibrate(p,q,rows,cols,initial):
    dest = normalized(p[rows,cols])
    x = design(rows,cols,p.shape)

    def errors(values):
        a = np.pad(values.reshape(2,-1),((0,0),(0,2 if len(values)==2 else 0)))
        motion = x@a.T
        new = ndimage.map_coordinates(q,np.array((rows,cols))-motion.T,order=1,mode="constant",cval=np.nan)
        if not np.isfinite(new).all():
            raise ValueError("The same geometry training support must survive each trial")
        return normalized(new)-dest

    cap = np.array([ANCHOR_CAP_PIXELS,SIGMA_CAP_PIXELS,SIGMA_CAP_PIXELS])
    start = np.clip(initial,-ANCHOR_CAP_PIXELS+.0001,ANCHOR_CAP_PIXELS-.0001)
    translation = optimize.least_squares(errors,start,bounds=(-ANCHOR_CAP_PIXELS,ANCHOR_CAP_PIXELS),
                                         loss="soft_l1",f_scale=.5,max_nfev=30).x
    guess = np.zeros((2,3))
    guess[:,0] = translation
    affine = optimize.least_squares(errors,guess.ravel(),bounds=(-np.tile(cap,2),np.tile(cap,2)),
                                    loss="soft_l1",f_scale=.5,max_nfev=45).x.reshape(2,3)
    return guess, affine


def map_xy(x,y,in_projection,out_projection):
    if in_projection == out_projection:
        return x,y
    return Transformer.from_crs(in_projection,out_projection,always_xy=True).transform(x,y)


def render(image, grid, reference_pan_grid, delta):
    r,c = np.indices(grid[0])
    e,n = grid[1]*(c+.5,r+.5)
    e,n = map_xy(e,n,grid[2],reference_pan_grid[2])
    px,py = ~reference_pan_grid[1]*(e,n)
    position = design(py.ravel()-.5,px.ravel()-.5,reference_pan_grid[0])
    dy,dx = (position@delta.T).T.reshape((2,*grid[0]))
    x,y = reference_pan_grid[1]*(px-dx,py-dy)
    x,y = map_xy(x,y,reference_pan_grid[2],grid[2])
    sx,sy = ~grid[1]*(x,y)
    return ndimage.map_coordinates(image,np.stack((sy-.5,sx-.5)),order=1,mode="constant",cval=np.nan)


def old_model(shift_metres):
    m=np.zeros((2,3))
    m[:,0]=np.asarray(shift_metres)/15.
    return m


def observation(case, old, setup):
    p,q,pan,fine = positions(case,setup["green"],setup["pan"])
    l, frame = asset(case["layers"],"l","B06")
    s, frame_s = asset(case["layers"],"s","B11")
    lf,_ = asset(case["layers"],"l","Fmask")
    sf,_ = asset(case["layers"],"s","Fmask")
    if frame != frame_s or frame != fine:
        raise ValueError("Geometry evaluation needs exactly matching SWIR frames")
    clear = np.isfinite(l+s+lf+sf)&(l>0)&(s>0)
    clear &= ((np.nan_to_num(lf,nan=255).astype(int)&63)==0)&((np.nan_to_num(sf,nan=255).astype(int)&63)==0)
    first,second = (hp(np.where(clear,a*.0001,np.nan)) for a in (l,s))
    refgrad=np.array(np.gradient(first))
    energy=np.linalg.norm(refgrad,axis=0)
    rr,cc=np.indices(frame[0])
    quarters=2*(rr>=frame[0][0]//2)+(cc>=frame[0][1]//2)
    ys,xs=np.indices(pan[0])
    east,north=pan[1]*(xs+.5,ys+.5)
    east,north=map_xy(east,north,pan[2],frame[2])
    splitx,splity=frame[1]*(frame[0][1]//2,frame[0][0]//2)
    spatial=2*(north<splity)+(east>=splitx)
    reliable=np.isfinite(p)&(ndimage.minimum_filter(np.isfinite(q).astype(np.uint8),size=5,mode="constant")>0)
    reduced=(ys%4==0)&(xs%4==0)
    rows=[]
    for i in (v["quadrant"] for v in old["overlap_folds"]):
        zone=spatial==i
        guard=ndimage.distance_transform_edt(~zone,sampling=15.)>=150.
        yy,xx=np.where(reliable&guard&reduced)
        if len(yy)<600:
            continue
        previous=old_model(setup["directions"][i//2]["measurement_shift_row_col_metres"])
        shift,affine=calibrate(p,q,yy,xx,previous[:,0])
        models={NO_WARP:np.zeros((2,3)),FORMER:previous,TRANSLATION:shift,AFFINE:affine}
        swir={k:np.array(np.gradient(render(second,frame,pan,m))) for k,m in models.items()}
        selected=(quarters==i)&np.isfinite(energy)&np.logical_and.reduce([np.isfinite(v).all(axis=0) for v in swir.values()])
        if selected.sum()<120:
            continue
        edge=selected&(energy>np.quantile(energy[selected],.75))&(energy>0)
        if edge.sum()<30:
            continue
        target=refgrad[:,edge].ravel()
        scores={k:float(np.corrcoef(v[:,edge].ravel(),target)[0,1]) for k,v in swir.items()}
        if not np.isfinite(list(scores.values())).all():
            continue
        shifted_pan={k:render(q,pan,pan,m) for k,m in models.items()}
        stored=zone&np.isfinite(p)&np.logical_and.reduce([np.isfinite(v) for v in shifted_pan.values()])
        pan_scores=None
        if stored.sum()>=120 and min(np.std(p[stored]),*(np.std(v[stored]) for v in shifted_pan.values()))>1e-12:
            pan_scores={k:float(np.corrcoef(v[stored],p[stored])[0,1]) for k,v in shifted_pan.items()}
        rows.append({"quadrant":i,"n_swir_edges":int(edge.sum()),"n_withheld_pan_pixels":int(stored.sum()),
                     "n_calibration_pan_samples":len(yy),"held_swir_gradient_r":scores,"held_pan_gradient_r":pan_scores,
                     "models_row_col_px":{k:m.tolist() for k,m in models.items()}})
    return {k:old[k] for k in ("area","site","day")} | {"folds":rows}


def aggregate(records,sensor):
    periods=[]
    for r in records:
        observed=[v[sensor] for v in r["folds"] if v[sensor] is not None]
        if observed:
            scores={k:{"loss":1-fmean(v[k] for v in observed)} for k in LABELS}
            periods.append({"area":r["area"],"scores":scores})
    with patch.multiple(statistics,CANDIDATE=AFFINE,METRICS=("loss",)):
        return statistics.robust_summary(periods)


def run():
    records,sources=[],{}
    for panel,sha,inputs,geometry,dates in portfolio.panels():
        sources[panel] = sha
        for row in dates:
            if not row["overlap_folds"]:
                continue
            key=row["site"],row["day"]
            tag=":".join(key)
            maps={"green":geometry["green"][tag],"pan":geometry["source_crops"][tag],"directions":geometry["measured"][tag]}
            observed=observation(inputs[key],row,maps)
            records.append(observed)
        print(panel,len(records),flush=True)
    total={k:aggregate(records,k) for k in ("held_swir_gradient_r","held_pan_gradient_r")}
    write_json(OUT,{"scope":"post-unblinding relative-geometry evidence; optical receiver reference B05 not used in any fit",
                    "original_panels":sources,"affine_drift_bound_metres_center_to_edge":3.,
                    "angle_support":"each quadrant held out completely; all controls scored on intersected independent SWIR edges",
                    "paired":total,"records":records})
    for name,table in total.items():
        print(name,table["n_dates"],table["contrasts_to_primary_method"][TRANSLATION],flush=True)


if __name__=="__main__":
    run()
