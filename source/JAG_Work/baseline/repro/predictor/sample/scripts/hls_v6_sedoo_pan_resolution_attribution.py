"""Use the pre-recorded 15 m and 30 m PAN offsets in the same reflectance operator."""

from unittest.mock import patch

import pandas as pd

from hls_v5_products import checksum
from hls_v6_inputs import ROOT, write_json
import hls_v6_sedoo_pan_product as product
import hls_v6_sedoo_pan_switch_maps as maps
from scientific_replay import verify_source


OUT = product.data.BASE / "PRODUCT_PAN_RESOLUTION_ATTRIBUTION.json"
RAW = "whole_area_identical_estimator_native_15m_pan"
MATCHED = "whole_area_identical_estimator_pan_on_30m_footprints"
ZERO = "whole_area_identical_estimator_zero_offset"
ADDITIONS = {RAW: product.geometry.physical.PAN, MATCHED: product.geometry.physical.DEGRADED,
             ZERO: product.geometry.physical.ZERO}


def run():
    product.verify_sources()
    registered, frozen = (product.read(p) for p in (product.data.PLAN, product.OUT))
    verify_source(product.data.PLAN, frozen["product_plan_sha256"])
    verify_source(product.LOCK, frozen["registration_sha256"])
    dates, qa, companions, offsets = (maps.lookup(path, field) for path, field in (
        (product.data.INPUTS, "dates"), (product.cohort.QUALITY, "records"),
        (product.data.ENDPOINTS, "dates"), (product.geometry.OUT, "dates")))
    controls = registered["same_input_controls"]
    plan = registered | {"strongest_same_information_controls": [*controls, *ADDITIONS]}
    strata = {frozen["same_day"]["strongest_per_metric"][m] for m in product.scorer.MEASURES}
    strata.add(frozen["actual_nirv_switch"]["strongest_same_input_per_metric"]["mae"])
    retained = sorted({plan["baseline_official"], plan["candidate"], *strata, *ADDITIONS})
    spectra = pd.read_csv(product.scorer.route.REFERENCE)
    rows, observations = [], {}
    for previous in frozen["dates"]:
        key = previous["area"], previous["day"]
        for name, digest in frozen["source_hashes"][":".join(key)].items():
            verify_source(ROOT / name, digest)
        position = offsets[key]
        directions = position["offsets"]
        aligned = {"directions": directions[product.geometry.PAN], "pan": position["panchromatic"],
                   "green": position["sentinel_visible"], "independent_directions": directions}

        def record(case, alignment, spectrum, before, proposed):
            identity = {name: before[name] for name in ("area", "site", "day")}
            after = product.evaluate(case, alignment, spectrum, identity, proposed)
            if after["alternative_displacement_fallbacks"]:
                raise ValueError("The footprint comparison must use real predictions on the original receiver support")
            folds = []
            for original, repeat in zip(before["overlap_folds"], after["overlap_folds"], strict=True):
                if (original["quadrant"], original["n"]) != (repeat["quadrant"], repeat["n"]):
                    raise ValueError("The footprint comparison changed the original receiver quadrant or count")
                scores = repeat["limited_donor_scores"]["32"]
                folds.append({"quadrant": repeat["quadrant"], "n": repeat["n"],
                              "limited_donor_scores": {"32": {k: dict(scores[k]) for k in retained}}})
            rows.append({k: previous[k] for k in ("area", "site", "day", "conserved_support")} | {"overlap_folds": folds})
            return after

        with patch.dict(product.DISPLACEMENT_CONTROLS, ADDITIONS), patch.object(product.scorer, "evaluate", record):
            observations[key] = product.temporal.scene(dates[key], aligned, spectra, previous, plan,
                                                      product.temporal.registration.anchor_support(qa[key]))
        print(*key, len(rows[-1]["overlap_folds"]), flush=True)

    switches = []
    for old in frozen["intervals"]:
        area, anchor = old["area"], old["sentinel_day"]
        other = next(day for day in old["dates"] if day != anchor)
        endpoint = companions[area, other]
        for source in (*endpoint["layers"], *endpoint["quality_layers"]):
            verify_source(ROOT / source["path"], source["sha256"])
        reference = product.temporal.reference.observation(endpoint["layers"], product.temporal.registration.l30_support(
            {"layers": endpoint["quality_layers"]}))
        scene = observations[area, anchor]
        first, last = (scene, reference) if anchor < other else (reference, scene)
        outcome = product.temporal.change(first, last, plan, sentinel_first=anchor < other, sentinel_last=anchor > other)
        for metric in ("n_90m_cells", "n_30m_pixels", "median_abs_l30_reference_change"):
            if outcome[metric] != old[metric]:
                raise ValueError("The footprint comparison changed the actual switch reference or support")
        for name, saved in old["scores"].items():
            product.temporal.verify_scores(outcome["scores"][name], saved)
        switches.append({k: old[k] for k in ("area", "dates", "sentinel_day", "n_90m_cells")} |
                        {"scores": {k: outcome["scores"][k] for k in retained}})

    compared = plan | {"candidate": MATCHED, "strongest_same_information_controls":
                       [name for name in retained if name not in (MATCHED, plan["baseline_official"])]}
    spatial = product.scorer.summarize(rows, compared)
    with patch.multiple(product.temporal.paired, CANDIDATE=MATCHED, METRICS=product.temporal.METRICS):
        application = product.temporal.paired.robust_summary(switches)
    write_json(OUT, {"scope": "post-disclosure diagnosis of native and matched resolution; original frozen scores remain unchanged",
                     "frozen_product_results_sha256": checksum(product.OUT), "pre-product_geometry_sha256": checksum(product.geometry.OUT),
                     "same_day": spatial, "actual_nirv_switch": application, "dates": rows, "intervals": switches})
    for name in (RAW, MATCHED, ZERO):
        print(name, spatial["summary"]["mean_date_scores"][name], application["mean_date_scores"][name], flush=True)


if __name__ == "__main__":
    run()
