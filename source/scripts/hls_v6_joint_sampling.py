"""Use actual native Sentinel red and NIR to match the Landsat sample support."""

import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.parse import urlsplit
import json

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling
from scipy import ndimage

from hls_v5_bandpass import SHIFTS,ndvi
from hls_v5_observable_test import closest_published
from hls_v5_products import checksum,credentials
from hls_v6_atmosphere import normal_factor,path_for,prepared_alternative,scene_inputs,tokens
from hls_v6_inputs import R5,RESULTS,ROOT,get_catalogue,write_json
from hls_v6_overlap_transfer import FEATURES,average,metrics,regr,thin
from hls_v6_sparse_support import BUDGETS,area_stats,compare_supports,estimate_supports
from hls_v6_spatial_response import NATIVE,cut_sentinel,matched_wrs,original_landsat,remap,source_name
from scientific_replay import verify_source


PRIMARY = ("B04","B8A")
EXTRA = ("B08","B8A")
SIN = RESULTS/"physical_sampling_receipts.json"
OUT = RESULTS/"native_joint_sampling_receipts.json"
EXPANDED = RESULTS/"native_joint_sampling_expanded_receipts.json"


def original_grid(p,product,credential, *, center=None,directory=NATIVE):
    tags = directory/f"hls_tags_{source_name(p)}.json"
    if not tags.is_file():
        address = product["assets"]["B04"]["href"]
        u = urlsplit(address)
        tok = credential[u.netloc.split(".")[0],u.path.split("/")[1]]
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_TIMEOUT="20",
                          GDAL_HTTP_CONNECTTIMEOUT="8",CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
            with rasterio.open(f"{address}?{tok}") as provider:
                source_tags = {k:v for k,v in provider.tags().items() if k in ("LANDSAT_PRODUCT_ID","SENSING_TIME","NBAR_SOLAR_ZENITH")}
        if not {"LANDSAT_PRODUCT_ID","SENSING_TIME"} <= source_tags.keys():
            raise ValueError("Missing original tier product and sensing timestamps")
        write_json(tags,{"source":address,"tags":source_tags})
    record = original_landsat(p,center=center,directory=directory)
    return {"area":p["area"],"date":p["day"],"landsat_hls":p["landsat"],"landsat_c2":record["id"],
            "landsat_platform":p["landsat_platform"],"native_wrs_transform":record["properties"]["proj:transform"],
            "native_wrs_shape":record["properties"]["proj:shape"],"native_wrs_epsg":record["properties"]["proj:epsg"]}


def collect(expanded):
    inherited = {(r["area"],r["date"]):r for r in json.loads(SIN.read_bytes())["pairs"]}
    originals = {(r["area"],r["day"]):r for r in scene_inputs()}
    keys = list(originals if expanded else inherited)
    if expanded:
        lists = [get_catalogue(a)["records"] for a in sorted({r[0] for r in keys})]
        lists.append(json.loads((R5/"stac_catalog_julich.json").read_bytes())["records"])
        lookup = {x["id"]:x for source in lists for x in source}
        remote = [(k[1],0,lookup[originals[k]["landsat"]],lookup[originals[k]["sentinel"]])
                  for k in keys if k not in inherited]
        hls_credentials = credentials(remote)
        layers = {(row["area"],row["day"]):row for row in json.loads(
            (RESULTS/"same_msi_alternate_atmosphere_receipts.json").read_bytes())["pairs"]}
    catalogues = {k:json.loads(path_for(originals[k],"stac.json").read_bytes())
                  for k in keys}
    access = tokens(catalogues.values())

    def captured(k):
        original = originals[k]
        f = next(x["path"] for x in original["layers"] if x["side"]=="s" and x["band"]=="B04")
        with rasterio.open(ROOT/f) as ref:
            grid = ref.shape,ref.transform,ref.crs
        product = catalogues[k]
        if k in inherited:
            setting = inherited[k]
            red = setting["source_10m"]
        else:
            setting = original_grid(original,lookup[original["landsat"]],hls_credentials)
            setting["quantization"] = layers[k]["native_scale"]
            red = cut_sentinel(original,product,access,grid,"B04")
        observation = {b:cut_sentinel(original,product,access,grid,b) for b in EXTRA}
        return {"area":k[0],"day":k[1],"raw_native_assets":observation|{"B04":red},
                "original_wrs":setting}

    output = EXPANDED if expanded else OUT
    result = {}
    errors = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        todo={pool.submit(captured,k):k for k in keys}
        for pending in as_completed(todo):
            case=todo[pending]
            try:
                row=pending.result()
            except (OSError,ValueError,KeyError,rasterio.errors.RasterioError) as exc:
                errors[case]=type(exc).__name__
                print(case,"required native input could not be captured",errors[case],flush=True)
            else:
                result[case]=row
                print(row["area"],row["day"],{k:v["bytes"] for k,v in row["raw_native_assets"].items()},flush=True)
            written=[result[k] for k in keys if k in result]
            write_json(output,{"total_fixed_dates":len(keys),"dates":written,
                               "read_failures":[{"case":list(k),"type":v} for k,v in errors.items()]})
    if errors:
        raise IOError(f"Incomplete native asset capture for {sorted(errors)}")


def read(li,q,b):
    asset = li[b]
    p=ROOT/asset["path"]
    verify_source(p,asset["sha256"])
    with rasterio.open(p) as f:
        x = f.read(1).astype(float)
        grid = f.shape,f.transform,f.crs
    dq = q["offsets"].get(b,-1000)
    if b=="B08" and "B08" not in q["offsets"]:
        from xml.etree import ElementTree
        document=ElementTree.parse(ROOT/asset["radiometric_metadata"]).getroot()
        dq=float(next(t.text for t in document.iter()
                      if t.tag.rsplit("}",1)[-1]=="BOA_ADD_OFFSET" and t.attrib["band_id"]=="7"))
    return np.where(x>0,(x+dq)/q["reflectance"],np.nan),grid


def conserved_sharpen(wide,wide_grid,narrow,narrow_grid):
    if wide_grid[2]!=narrow_grid[2] or wide_grid[1].a!=10 or narrow_grid[1].a!=20:
        raise ValueError("Unexpected same-datatake multiresolution grid")
    if any(abs(x/10-round(x/10))>1e-9 for x in (wide_grid[1].c-narrow_grid[1].c,
                                                 wide_grid[1].f-narrow_grid[1].f)):
        raise ValueError("Unexpected native origin relationship")
    wide_mean = remap(wide,wide_grid[1],wide_grid[2],*narrow_grid,Resampling.average)
    suitable = np.isfinite(wide_mean)&np.isfinite(narrow)&(wide_mean>.03)&(narrow>.03)
    ratio = np.divide(narrow,wide_mean,out=np.full_like(narrow,np.nan),where=suitable)
    ratio_fine = remap(ratio,narrow_grid[1],narrow_grid[2],*wide_grid,Resampling.nearest)
    estimated = wide*ratio_fine
    recombined = remap(estimated,wide_grid[1],wide_grid[2],*narrow_grid,Resampling.average)
    common = suitable & np.isfinite(recombined)
    if not common.any() or np.max(abs(recombined[common]-narrow[common]))>1e-7:
        raise ValueError("Narrow-band conservation check failed")
    return estimated,{"actual_native_support_cells":int(common.sum()),
                      "max_20m_recombination_error":float(np.max(abs(recombined[common]-narrow[common])))}


def conventional_smooth(a):
    valid=np.isfinite(a)
    total = ndimage.gaussian_filter(np.where(valid,a,0),.5)
    fraction = ndimage.gaussian_filter(valid.astype(float),.5)
    return np.divide(total,fraction,out=np.full_like(total,np.nan),where=fraction>.995)


def score_case(entry,original,match,scene,priors,sparse,application_path=None):
    a,raw_alt,alt,keep_joint,_,_,camera=prepared_alternative(match,scene)
    verify_source(ROOT/match["metadata"],match["xml_sha256"])
    x=next(v["path"] for v in scene["layers"] if v["side"]=="s" and v["band"]=="B04")
    with rasterio.open(ROOT/x) as f:
        grid=f.shape,f.transform,f.crs
    measured = {b:v|{"radiometric_metadata":match["metadata"]} for b,v in entry["raw_native_assets"].items()}
    q = original["quantization"]
    r,w,n = [read(measured,q,b) for b in ("B04","B08","B8A")]
    fine,verification = conserved_sharpen(*w,*n)
    actual= np.stack((a["l","B04"],a["l","B05"]),axis=-1)
    current = np.stack([a["s",b] for b in PRIMARY],axis=-1)
    observation = np.stack([a["s",b] for b in FEATURES],axis=-1)
    other = np.stack([alt[b] for b in PRIMARY],axis=-1)
    deltas = {}
    for name, native, comparison, b, coeff in (("r",r,r,"B04",SHIFTS[camera][0]),
                                              ("n",n,n,"B8A",SHIFTS[camera][1]),
                                              ("n_sharp",(fine,w[1]),n,"B8A",SHIFTS[camera][1])):
        readback,source_grid = native
        remapped = matched_wrs(original,grid,(readback,source_grid[1],source_grid[2]),readback)
        expected = remap(comparison[0],comparison[1][1],comparison[1][2],*grid,Resampling.average)
        deltas[name]=(remapped-expected)*coeff[0]*normal_factor(a,b)
    simple_delta = np.stack((deltas["r"],deltas["n"]),axis=-1)
    coarsened_delta = np.stack((deltas["r"],deltas["n_sharp"]),axis=-1)
    smoothed = np.stack([conventional_smooth(current[:,:,i]) for i in range(2)],axis=-1)
    source_vi=ndvi(current[:,:,0],current[:,:,1])
    keep=((a["s","Fmask"]&63)==0)&((a["s","Fmask"]>>6)<=2)
    keep &= (a["s","VZA"]<=12)&(source_vi>=.45)&(source_vi<=.90)
    keep &= ((current>0)&(current<=1)).all(axis=-1)&(raw_alt["SCL"]>=.9999)
    keep &= np.isfinite(observation).all(axis=-1)&np.isfinite(smoothed).all(axis=-1)&np.isfinite(other).all(axis=-1)
    keep &= np.isfinite(simple_delta).all(axis=-1)&np.isfinite(coarsened_delta).all(axis=-1)
    evaluation=keep & keep_joint
    o= current[keep]
    y= actual[keep]
    d=coarsened_delta[keep]
    r0,n0=o.T
    (ra,rb),(na,nb)=SHIFTS[camera]
    rr,nn=(r0-rb)/ra,(n0-nb)/na
    query=pd.DataFrame({"msi_red":rr,"msi_nir":nn,"hls_nir":n0,"msi_ndvi":ndvi(rr,nn)})
    _,pub,*_=closest_published(priors[priors.sensor.eq(camera)],query)
    published = np.column_stack((n0*(1-pub)/(1+pub),n0))
    values = {"official":o,"published_red":published,"ordinary_gaussian":smoothed[keep],
              "native_red_only":o+simple_delta[keep]*[1,0],
              "native_two_band_wrs":o+simple_delta[keep],
              "native_two_band_with_b8a_conserved":o+d}
    eval_crop=evaluation[keep]
    base_metrics={name:metrics(v[eval_crop],y[eval_crop]) for name,v in values.items()} if eval_crop.any() else {}
    x=np.column_stack((observation[keep],other[keep]))
    richer=np.column_stack((x,simple_delta[keep],d[:,1]))
    index=np.full(keep.shape,-1,dtype=int)
    index[keep]=np.arange(keep.sum())
    yy,xx=np.mgrid[:keep.shape[0],:keep.shape[1]]
    quadrant=(yy>=keep.shape[0]//2).astype(int)*2+(xx>=keep.shape[1]//2).astype(int)
    rows=[]
    output=np.full((5,*keep.shape),-9999,np.float32) if application_path is not None else None
    for block in range(4):
        geometry=quadrant==block
        receiver=index[evaluation&geometry]
        h=evaluation&(ndimage.distance_transform_edt(~geometry,sampling=30)>=600)
        if not h.any() or len(receiver)<100:
            continue
        rc=thin(h,8)
        donor=index[rc]
        if len(donor)<(32 if application_path is not None else 30):
            continue
        b0=o+d
        def restored(design,base):
            predictions=[regr(design[donor],y[donor,i]-base[donor,i],rc,design[receiver])[0] for i in (0,1)]
            return base[receiver]+np.column_stack(predictions)
        choices={"official":o[receiver],"published_red":published[receiver],
                 "matched_donor_ridge":restored(x,o),"matched_donor_ridge_with_native_features":restored(richer,o),
                 "native_prior_then_same_donor_ridge":restored(richer,b0)}
        fold={"quadrant":block,"n":len(receiver),"donors":len(donor),
              "scores":{name:metrics(v,y[receiver]) for name,v in choices.items()}}
        if sparse and output is None:
            fold["limited_donor_scores"]=compare_supports(receiver,donor,rc,y,o,b0,x,richer,published)
        if sparse and output is not None:
            intended=keep&geometry
            destinations=index[intended]
            estimates=estimate_supports(destinations,donor,rc,y[donor],o,b0,x,richer,published,(32,))["32"]
            support_eval=evaluation[intended]
            if not np.array_equal(destinations[support_eval],receiver):
                raise ValueError("Scoring and deployment have different receiver coordinates")
            fold["limited_donor_scores"]={"32":{name:area_stats(arr[support_eval],y[receiver])
                                                     for name,arr in estimates.items()}}
            original_vi=ndvi(*estimates["official"].T)
            fixed_vi=ndvi(*np.clip(estimates["native_support_prior_then_same_ridge"],.00005,1).T)
            output[0,intended]=original_vi
            output[1,intended]=fixed_vi
            output[2,evaluation&geometry]=ndvi(*y[receiver].T)
            output[3,intended]=(fixed_vi>=.6).astype(float)
            output[4,intended]=1
        rows.append(fold)
    result={"area":entry["area"],"day":entry["day"],"n":int(evaluation.sum()),"native_conservation":verification,
            "direct":base_metrics,"overlap_folds":rows,"average_overlaps":average([r["scores"] for r in rows])}
    if output is not None and rows:
        path=application_path/f"{entry['area']}_{entry['day']}_corrected_32donors.tif"
        with rasterio.open(path,"w",driver="GTiff",count=5,dtype="float32",height=keep.shape[0],width=keep.shape[1],
                           nodata=-9999,transform=grid[1],crs=grid[2],compress="deflate") as raster:
            raster.write(output)
            raster.descriptions=("Official S30 NDVI","Corrected S30 NDVI from independent Landsat donors",
                                 "Withheld L30 NDVI on common support","Corrected area above NDVI 0.6",
                                 "Area where full corrected products were issued")
        result["application_product"]={
            "path":path.relative_to(ROOT).as_posix(),"sha256":checksum(path),"n_corrected":int(np.count_nonzero(output[4]==1)),
            "n_corrected_without_same_pixel_l30_control":int(np.count_nonzero((output[4]==1)&(output[2]==-9999)))}
    return result


def score(expanded=False):
    source={(p["area"],p["date"]):p for p in json.loads(SIN.read_bytes())["pairs"]}
    contents=json.loads((EXPANDED if expanded else OUT).read_bytes())
    raw=contents["dates"]
    if expanded and len(raw)!=contents["total_fixed_dates"]:
        raise ValueError("Expanded raw input capture is incomplete")
    paired={(m["area"],m["day"]):m for m in json.loads((RESULTS/"same_msi_alternate_atmosphere_receipts.json").read_bytes())["pairs"]}
    natives={(m["area"],m["day"]):m for m in scene_inputs()}
    priors=pd.read_csv(ROOT/"results/hls_bandpass_v5/grassland_paired_spectra.csv")
    data=[]
    for e in raw:
        k=e["area"],e["day"]
        original=e.get("original_wrs",source.get(k))
        found=score_case(e,original,paired[k],natives[k],priors,expanded)
        data.append(found)
        print(k,{name:round(v["ndvi_mae"],6) for name,v in found["direct"].items()},
              {name:round(v["ndvi_mae"],6) for name,v in found["average_overlaps"].items()},flush=True)
    total={"average_direct":average([v["direct"] for v in data]),
            "average_overlap":average([v["average_overlaps"] for v in data if v["average_overlaps"]])}
    if expanded:
        total["average_limited_donors"]={}
        for n in map(str,BUDGETS):
            by_date=[average([f["limited_donor_scores"][n] for f in row["overlap_folds"] if n in f["limited_donor_scores"]])
                     for row in data]
            total["average_limited_donors"][n]=average([x for x in by_date if x])
    out="actual_joint_native_support_expanded.json" if expanded else "actual_joint_native_support_development.json"
    protocol="JOINT_SAMPLING_EXPANSION_PROTOCOL.md" if expanded else "JOINT_SAMPLING_PROTOCOL.md"
    write_json(RESULTS/out,{"protocol":protocol,"dates":data,**total})
    print(json.dumps(total,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("collect","score"))
    parser.add_argument("--expanded",action="store_true")
    setting=parser.parse_args()
    collect(setting.expanded) if setting.action=="collect" else score(setting.expanded)
