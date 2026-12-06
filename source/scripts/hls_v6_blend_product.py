"""Issue the two-branch HLS correction on a full 30 m grid, with explicit reference isolation."""

import json
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

import hls_v6_band_anchor_development as anchor
import hls_v6_joint_sampling as joint
from hls_v5_bandpass import ndvi
from hls_v6_atmosphere import prepared_alternative
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v6_joint_band_diagnostic import RadiometricFit
from hls_v6_overlap_transfer import thin
from hls_v6_pan_sparse_transfer import displacement_prior, shifted
from hls_v6_pareto_case import footprint_audit, metrics, write_raster
from hls_v6_radiometric_tie_diagnostic import pooled_mix
from hls_v6_sparse_support import space_filling_indices
from hls_v6_support_blend_ablation import CANDIDATE, OUT as DEVELOPMENT
from scientific_replay import compare_scientific_result, verify_source

MAPS = RESULTS/"band_blend_development_products"
OUT = RESULTS/"PAN_BLEND_PRODUCT_REAL_REPLAY.json"
NODATA = -9999.
SPECS = ("S30 red", "S30 narrow NIR", "Corrected red", "Corrected narrow NIR", "Held-out L30 red",
         "Held-out L30 narrow NIR", "S30 NDVI", "Corrected NDVI", "Held-out L30 NDVI",
         "S30 NIRv", "Corrected NIRv", "Held-out L30 NIRv")


def prepare(scene, directions):
    optical, raw_alt, alternate, valid_l30_pair, _, _, camera = prepared_alternative(scene["alternate"],scene)
    metadata = scene["alternate"]["metadata"]
    verify_source(ROOT/metadata,scene["alternate"]["xml_sha256"])
    sources = {name: info | {"radiometric_metadata": metadata} for name,info in scene["raw_native_assets"].items()}
    item = scene["wrs"]
    red, wide, narrow = [joint.read(sources,item["quantization"],key) for key in ("B04","B08","B8A")]
    fine, _ = joint.conserved_sharpen(*wide,*narrow)
    reference_grid = next(r for r in scene["layers"] if (r["side"],r["band"])==("s","B04"))
    with rasterio.open(ROOT/reference_grid["path"]) as template:
        grid = template.shape, template.transform, template.crs
    raw = np.stack([optical["s", name] for name in joint.PRIMARY],axis=-1)
    target = np.stack((optical["l","B04"],optical["l","B05"]), axis=-1)
    alt = np.stack([alternate[name] for name in joint.PRIMARY],axis=-1)
    conserved, direct = (red,(fine,wide[1])), (red,narrow)

    def project(d, bands=conserved):
        return raw+displacement_prior(d,grid,optical,camera,item,bands,direct)

    unshifted, ordinary_native = project((0,0)), project((0,0),direct)
    flags = optical["s","Fmask"]
    vi = ndvi(*np.moveaxis(raw,-1,0))
    eligible = ((flags&63)==0)&((flags>>6)<=2)&(optical["s","VZA"]<=12)&(vi>=.45)&(vi<=.90)
    eligible &= ((raw>0)&(raw<=1)).all(axis=-1)
    eligible &= np.isfinite(unshifted).all(axis=-1)&np.isfinite(ordinary_native).all(axis=-1)
    eligible &= (raw_alt["SCL"]>=.9999)&np.isfinite(alt).all(axis=-1)
    geometry = []
    for offset in directions:
        d = np.asarray(offset["measurement_shift_row_col_metres"])
        physical = project(d)
        reverse = project(-d)
        spaced = [np.isfinite(v).all(axis=-1) for v in (physical,reverse)]
        for xy in (d,-d):
            spaced.extend(np.isfinite(shifted(a,xy,grid[1].a)).all(axis=-1) for a in (alt,unshifted))
        eligible &= np.logical_and.reduce(spaced)
        geometry.append((physical,project(d,direct),shifted(raw,d,grid[1].a),shifted(alt-raw,d,grid[1].a)))
    return raw,target,grid,unshifted,eligible,valid_l30_pair&eligible,geometry


def fit(source, contrast, selected, delivered, labels, weights):
    data = source[selected], contrast[selected], source[delivered], contrast[delivered], labels, weights
    return RadiometricFit(*data,pooled_mix(*data))


def predict(direct, conserved, coarse):
    return anchor.method_predictions(direct,conserved,coarse)[CANDIDATE].clip(.00005,1.)


def issue(scene, directions, expected, directory=MAPS):
    raw,target,grid,unshifted,eligible,real,geometries = prepare(scene,directions)
    yr,xr = np.indices(grid[0])
    divisions = 2*(yr>=grid[0][0]//2)+(xr>=grid[0][1]//2)
    output = np.full((len(SPECS),*grid[0]),NODATA,np.float64)
    old = {r["quadrant"]:r for r in expected["overlap_folds"]}
    retained = []
    for quadrant in range(4):
        here = divisions==quadrant
        receiver = real&here
        outside = real&(ndimage.distance_transform_edt(~here,sampling=30)>=600)
        points = thin(outside,8)
        if receiver.sum()<100 or len(points[0])<32:
            continue
        valid = eligible&here
        selected = space_filling_indices(points,32)
        ties = tuple(axis[selected] for axis in points)
        labels = target[ties]
        weights = 1/(1+(((unshifted[ties]-raw[ties])/[.003,.010])**2).mean(axis=1))
        corrected,direct,coarse,field = geometries[quadrant//2]
        observed = [fit(v,field,ties,valid,labels,weights) for v in (direct,corrected,coarse)]
        native = predict(*observed)
        score = metrics(native[receiver[valid]],target[receiver])
        reference = old[quadrant]["limited_donor_scores"]["32"][CANDIDATE]
        if len(labels)!=32 or old[quadrant]["n"]!=receiver.sum():
            raise ValueError("The issue path has changed donor budget or reference support")
        compare_scientific_result(".json",json.dumps(reference).encode(),json.dumps(score).encode())
        output[:2,valid],output[2:4,valid],output[4:6,receiver] = raw[valid].T,native.T,target[receiver].T
        output[6,valid],output[7,valid],output[8,receiver] = ndvi(*raw[valid].T),ndvi(*native.T),ndvi(*target[receiver].T)
        output[9,valid] = output[6,valid]*output[1,valid]
        output[10,valid] = output[7,valid]*output[3,valid]
        output[11,receiver] = output[8,receiver]*output[5,receiver]
        retained.append({"quadrant":quadrant,"n":int(receiver.sum()),"n_issued":int(valid.sum()),"score":score})
    if [r["quadrant"] for r in retained]!=sorted(old):
        raise ValueError("Expected exact common support on every quadrant")
    filename = f"{scene['area']}_{scene['day']}"
    conserved = footprint_audit(scene,directory/f"{filename}_original_b8a_support.tif")
    return {"geotiff":write_raster(directory/f"{filename}_corrected_30m.tif",grid,output,SPECS),
            "native_support":conserved,"folds":retained,
            "n_issued_without_l30_reference":int(((output[7]!=NODATA)&(output[8]==NODATA)).sum())}


def run():
    from hls_v6_pareto_validation import study_data
    from build_hls_v7_review import representative_scenes
    lock,source,directions,pan = study_data()
    measured = json.loads(DEVELOPMENT.read_bytes())
    recent = [r for r in measured["rows"] if r["prior_study"]=="pareto_v61"]
    original = json.loads(anchor.trial.OUT.read_bytes())
    selected = representative_scenes(original)
    outcomes = {}
    for area,row in selected.items():
        key = row["site"],row["day"]
        expected = next(v for v in recent if (v["site"],v["day"])==key)
        data = issue(source[key],directions["diagnostics"][":".join(key)],expected)
        outcomes[area] = data
        print(area,key, sum(f["n"] for f in data["folds"]),data["n_issued_without_l30_reference"],flush=True)
    write_json(OUT,{"status":"two already opened development examples, not an external validation",
                    "source_prior_freeze_sha256":original["freeze_sha256"],"samples":outcomes})


if __name__ == "__main__":
    run()
