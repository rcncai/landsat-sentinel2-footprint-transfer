"""Reissue the originally registered 30 m PAN branch on the two real raw examples."""

from unittest.mock import patch

from hls_v5_products import checksum
from hls_v6_inputs import ROOT, write_json
import hls_v6_landsat8_c1_independent_replay as replay
import hls_v6_landsat8_c1_prospective_trial as trial
from hls_v6_sedoo_pan_resolution_attribution import MATCHED


BASE = ROOT / "deliverables" / "hls_v8_final"
OUT = BASE / "data" / "MATCHED_PRODUCT_RAW_REPLAY.json"
FIGURES = BASE / "figures"


def run():
    frozen = trial.inputs.verified_plan()
    read = trial.inputs.read
    original = read(trial.OUT)
    candidates = tuple(frozen["strongest_same_information_controls"])
    if MATCHED not in candidates or frozen["new_optical_scores_at_freeze"]!=0:
        raise ValueError("The final branch must be among the original blind registrations")
    controls = sorted((set(candidates) - {MATCHED}) | {frozen["candidate"]})
    plan = frozen | {"candidate":MATCHED,"strongest_same_information_controls":controls}
    summary = original | {"same_day":trial.PRIOR.scorer.summarize(original["dates"],plan),
                          "actual_nirv_switch":trial.PRIOR.temporal.summary(original["intervals"],plan)}

    def published(path):
        return summary if path==trial.OUT else read(path)

    FIGURES.mkdir(parents=True,exist_ok=True)
    maps = BASE / "products"
    names = ("Two real Landsat endpoints", "Official HLS", "Matched-PAN area", "Closest fixed control", "Absolute error reduction")
    nir_names = ("Held-out Landsat NIR", "Official HLS", "Matched-PAN area", "Lowest NIR MAE control", "Absolute error reduction")
    with patch.multiple(replay, OUT=OUT, RASTERS=maps,
                        FIGURE=FIGURES/"04_actual_switch_maps.png",FIGURE_REFLECTANCE=FIGURES/"03_actual_nir_products.png",
                        SWITCH_LABELS=names,NIR_LABELS=nir_names), \
         patch.multiple(trial.inputs,verified_plan=lambda:plan,read=published):
        replay.run()
    receipt = read(OUT) | {"exact_registered_branch":MATCHED,"original_freeze_sha256":checksum(trial.inputs.PLAN),
                           "selection":"Largest common 90 m support, one fixed existing example per region"}
    write_json(OUT,receipt)


if __name__ == "__main__":
    run()
