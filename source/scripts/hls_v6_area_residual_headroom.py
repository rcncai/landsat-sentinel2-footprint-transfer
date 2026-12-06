"""Recompute per-pixel residuals of the two strongest footprint methods."""

import json
from statistics import fmean
from unittest.mock import patch

import numpy as np
from scipy import ndimage

import hls_v6_area_external as study
import hls_v6_blend_area_footprint as footprint
import hls_v6_blend_external as source
import hls_v6_paired_native_statistics as statistics
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pareto_case import NIRV_STATISTIC, metrics
from hls_v6_pareto_statistics import table


OUT = RESULTS / "PAN_AREA_POSTFREEZE_RESIDUAL_HEADROOM.json"
PRIMARY = footprint.AREA_NO_WARP
ALTERNATE = footprint.AREA_MEASURED
AVERAGE = "equal_reflectance_average_of_two_frozen_predictions"


def recorded_arrays(case, row, geometry):
    """Keep the original estimator and instrument its inputs and outputs."""
    captured = []
    prepared = []
    actual_prepare = footprint.prepare_transfer

    def retain_fields(*args):
        fields = actual_prepare(*args)
        prepared.append(fields)
        return fields

    def measure(predicted, reference):
        captured.append((predicted, reference))
        return metrics(predicted, reference)

    with patch.multiple(footprint, prepare_transfer=retain_fields, metrics=measure):
        recovered = list(footprint.compare(case, row, geometry))
    base = prepared[0]
    _, _, grid, _, _, real, _, _, _, _, _ = base
    rows, cols = np.indices(grid[0])
    quadrants = 2*(rows>=grid[0][0]//2)+(cols>=grid[0][1]//2)
    methods = (ALTERNATE, PRIMARY, footprint.AREA_NO_DETAIL, footprint.AREA_NO_PAN, footprint.AREA_NO_NATIVE)
    if len(captured)!=len(methods)*len(recovered):
        raise ValueError("Unexpected evaluation inventory when recording frozen predictions")
    for index, (old, new) in enumerate(zip(row["overlap_folds"], recovered, strict=True)):
        if old["quadrant"]!=new["quadrant"] or old["n"]!=new["n"]:
            raise ValueError("The diagnostic changed receiving pixels")
        observed = dict(zip(methods, captured[index*len(methods):(index+1)*len(methods)], strict=True))
        archived = old["limited_donor_scores"]["32"]
        for name, (estimate, truth) in observed.items():
            study.recompare(metrics(estimate, truth), archived[name])
        keep=real&(quadrants==old["quadrant"])
        yield old, keep, {name: record[0] for name, record in observed.items()}, observed[PRIMARY][1]


def spatial_split(error, mask):
    """Separate scene residual mean from 5-by-5 local residual texture."""
    canvas=np.zeros(mask.shape)
    canvas[mask]=error
    amount=ndimage.uniform_filter(mask.astype(float),size=5,mode="constant")
    yes=mask&(amount>=.8)
    if not np.any(yes):
        return None
    smoothed=ndimage.uniform_filter(canvas,size=5,mode="constant")[yes]/amount[yes]
    anomaly=canvas[yes]-smoothed
    return {"n":int(yes.sum()),"local_mean_rms":float(np.sqrt(np.mean(smoothed**2))),
            "within_neighborhood_rms":float(np.sqrt(np.mean(anomaly**2)))}


def assess(case, row, geometry):
    records=[]
    for block, mask, predictions, truth in recorded_arrays(case,row,geometry):
        a, b = predictions[PRIMARY], predictions[ALTERNATE]
        residual = a[:,1]-truth[:,1]
        alternative = b[:,1]-truth[:,1]
        differ = a[:,1]-b[:,1]
        scores = {k:metrics(x,truth) for k,x in ((PRIMARY,a),(ALTERNATE,b),(AVERAGE,.5*(a+b)))}
        easy, hard = np.minimum(abs(residual),abs(alternative)), abs(residual)
        oracle = np.maximum(np.minimum(residual,alternative),0)+np.maximum(-np.maximum(residual,alternative),0)
        pixel = {
            "nir_absolute_disagreement":float(np.mean(abs(differ))),
            "opposite_reference_residual_sign_fraction":float(np.mean(residual*alternative<0)),
            "receiver_true_bias_removal_gain":float(hard.mean()-np.mean(abs(residual-np.median(residual)))),
            "reference_only_best_original_method_per_pixel_gain":float(hard.mean()-easy.mean()),
            "reference_only_continuous_interpolation_per_pixel_gain":float(hard.mean()-oracle.mean()),
            "paired_signed_residual_correlation":float(np.corrcoef(residual,alternative)[0,1]),
        }
        records.append({"quadrant":block["quadrant"],"n":block["n"],"limited_donor_scores":{"32":scores},
                        "spectral_headroom":pixel,"spatial_residual":spatial_split(residual,mask)})
    return {"area":row["area"],"site":row["site"],"day":row["day"],"overlap_folds":records}


def summarize(rows):
    m="nir_mae"
    pair = [r["overlap_folds"] for r in rows]
    changes = [[x["limited_donor_scores"]["32"][PRIMARY][m]-x["limited_donor_scores"]["32"][ALTERNATE][m]
                for x in folds] for folds in pair]
    day = [max(0.,fmean(values)) for values in changes]
    spatial = [fmean(max(0.,v) for v in values) for values in changes]
    pixel = {k:fmean(fmean(f["spectral_headroom"][k] for f in group) for group in pair)
             for k in pair[0][0]["spectral_headroom"]}
    spatial_groups = [[f["spatial_residual"] for f in group if f["spatial_residual"] is not None] for group in pair]
    texture = {k:fmean(fmean(x[k] for x in group) for group in spatial_groups if group)
               for k in ("local_mean_rms","within_neighborhood_rms")}
    return {"n_reopened_dates":len(rows), "diagnostic_using_true_receivers":{
                "best_branch_per_date":{"always_positive_count":sum(v>0 for v in day),"average_reduction":fmean(day)},
                "best_branch_per_quadrant":{"always_positive_count":sum(v>0 for v in spatial),"average_reduction":fmean(spatial)},
                **pixel},"spatial_support_diagnostics":texture}


def run():
    with study.alternate_paths():
        _, images, alignment = source.cases()
    old=json.loads(study.OUT.read_bytes())
    rows=[]
    for archived in old["all_frozen_dates"]:
        if not archived["overlap_folds"]:
            continue
        case=(archived["site"],archived["day"])
        rows.append(assess(images[case],archived,alignment["measured"][":".join(case)]))
    with patch.multiple(statistics,CANDIDATE=AVERAGE,METRICS=statistics.METRICS+(NIRV_STATISTIC,)):
        paired=statistics.robust_summary(table(rows))
    result={"scope":"post-unblinding only on actual saved HLS observations",
            "source_freeze":old["freeze_sha256"],"summary":summarize(rows),
            "by_area":{a:summarize([r for r in rows if r["area"]==a]) for a in old["regions"]},
            "paired_simple_average":paired,"rows":rows}
    write_json(OUT,result)
    print(result["summary"],flush=True)
    for name, values in paired["contrasts_to_primary_method"].items():
        print(name,{key:(v["gain_over_control"],v["n_dates_won"]) for key,v in values.items()},flush=True)


if __name__=="__main__":
    run()
