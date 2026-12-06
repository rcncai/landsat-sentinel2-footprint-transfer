"""Test measured 30 m SWIR geometry with an unused band and signed controls."""

from pathlib import Path
from statistics import fmean

import numpy as np

import hls_v6_area_swir_geometry_weights as swir
import hls_v6_area_swir_offset_development as registration
from hls_v5_products import checksum
from hls_v6_bioscape_hls_witness import read
from hls_v6_inputs import write_json
from hls_v6_pareto_case import asset
import hls_v6_relief_blind_inputs as source
import hls_v6_relief_geometry_qualification_audit as visible
from scientific_replay import verify_source


LOCK = source.BASE / "RELIEF_SHORTWAVE_GEOMETRY_RULES.json"
OUT = source.BASE / "RELIEF_SHORTWAVE_GEOMETRY_RESULTS.json"
SHIFT = registration.SHIFT
ZERO = [{SHIFT: [0., 0.]}, {SHIFT: [0., 0.]}]


def assess(case, qualification):
    frame = asset(case["layers"], "s", "Fmask")[1]
    sw = swir.raster_inputs(case)
    estimates = registration.displacement(sw[swir.SWIR1], frame, ZERO)
    directions = [e[SHIFT] for e in estimates]
    a, b = sw[swir.SWIR2]
    common_qa, _ = qualification
    rows = np.indices(a.shape)[0]
    evidence = []
    for i, vector in enumerate(directions):
        moved = swir.moved(b, vector, frame)
        reverse = swir.moved(b, -np.array(vector), frame)
        fields = {"unshifted": b, "measured": moved, "reverse": reverse, "symmetric": .5*(moved+reverse)}
        common = common_qa & np.logical_and.reduce([np.isfinite(z) for z in (a, *fields.values())])
        own = (rows >= a.shape[0]//2) == bool(i)
        held, trained = common & own, common & ~own
        pair = swir.standardize(a, b, b, trained)
        if pair is None or held.sum() < 128:
            continue
        center = np.median(b[trained])
        scale = np.median(abs(b[trained]-center))
        target = pair[0][held]
        scores = {k: float(np.mean(abs(target-(v[held]-center)/scale))) for k,v in fields.items()}
        evidence.append({"held_half": i, "n": int(held.sum()), "mae": scores,
                         "measured_beats_all_signed_controls": all(scores["measured"] < scores[k] for k in ("unshifted", "reverse", "symmetric"))})
    return {"area": case["area"], "day": case["day"], "swir1_estimates": estimates, "held_swir2": evidence,
            "both_halves_measured": all(not x["used_visible_fallback"] for x in estimates),
            "both_halves_beat_controls": len(evidence)==2 and all(x["measured_beats_all_signed_controls"] for x in evidence)}


def run():
    lock = {"scope": "Source-only analysis without access to held red or NIR efficacy; original PAN admission is unchanged",
            "measure": "Opposite-half SWIR1 registration, original 4000 and .60 gates, held SWIR2 against zero, reverse and symmetric",
            "optical_input_manifest": checksum(source.OPTICAL), "source_geometry_manifest": checksum(visible.OUT),
            "pre_target_quality_manifest": checksum(source.PRE_SUN), "script": checksum(Path(__file__)),
            "registration_implementation": checksum(Path(registration.__file__))}
    source.store_once(LOCK, lock)
    manifest = read(source.OPTICAL)
    verify_source(source.PLAN, manifest["freeze_sha256"])
    qa = source.optical.by_date(read(source.PRE_SUN)["records"])
    original = {(r["area"],r["day"]):r["methods"][0]["passes_unchanged_quality"] for r in read(visible.OUT)["cases"]}
    dates = []
    for case in manifest["dates"]:
        k = case["area"], case["day"]
        if case["status"]!="ok":
            continue
        score = assess(case, source.interval.anchor_support(qa[k])) | {"original_pan_gate_passed": original[k]}
        dates.append(score)
        print(*k, score["both_halves_measured"], score["both_halves_beat_controls"],
              [[round(s["mae"][c], 5) for c in ("unshifted", "measured", "reverse", "symmetric")] for s in score["held_swir2"]], flush=True)
    groups = {}
    for g in sorted({r["area"] for r in dates}):
        usable = [r for r in dates if r["area"]==g]
        geometry = [r for r in usable if len(r["held_swir2"])==2]
        groups[g] = {"dates":len(usable), "both_halves_measured":sum(r["both_halves_measured"] for r in usable),
                     "both_halves_beat_controls":sum(r["both_halves_beat_controls"] for r in usable),
                     "independent_swir2_control_minus_measured": {k:fmean(fmean(f["mae"][k]-f["mae"]["measured"] for f in r["held_swir2"]) for r in geometry)
                         for k in ("unshifted", "reverse", "symmetric")} if geometry else {}}
    source.store_once(OUT, {"lock_sha256":checksum(LOCK), "region_summary":groups, "dates":dates})


if __name__ == "__main__":
    run()
