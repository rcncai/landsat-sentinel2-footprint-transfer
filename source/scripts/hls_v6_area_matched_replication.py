"""Reaggregate the exact area-versus-bilinear contrast across two preserved panels."""

import json
from unittest.mock import patch

import hls_v6_area_external as area
import hls_v6_area_pan_registered as latest
import hls_v6_paired_native_statistics as stats
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pareto_case import NIRV_STATISTIC
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_MATCHED_OPERATOR_REPLICATION.json"


def compute():
    first, second = (json.loads(p.read_bytes()) for p in (area.OUT, latest.OUT))
    verify_source(area.LOCK, first["freeze_sha256"])
    verify_source(latest.LOCK, second["freeze_sha256"])
    histories = [first["all_frozen_dates"], second["dates"]]
    all_regions = set()
    for source in histories:
        regions = {r["area"] for r in source}
        if all_regions & regions:
            raise ValueError("Reaggregation cannot repeat an independent geography")
        all_regions.update(regions)
    methods = (area.CANDIDATE, area.OLD_NO_WARP, area.MATCHED, "official")
    rows = []
    for history in histories:
        for source in history:
            row = {k: source[k] for k in ("area", "day")}
            row["overlap_folds"] = [
                {"limited_donor_scores": {"32": {name: part["limited_donor_scores"]["32"][name] for name in methods}}}
                for part in source["overlap_folds"]
            ]
            rows.append(row)
    with patch.multiple(stats, CANDIDATE=area.CANDIDATE, METRICS=stats.METRICS + (NIRV_STATISTIC,)):
        summary = stats.robust_summary(stats.date_table(rows, 32))
    return {"scope": "descriptive combination of separate frozen panels with the same operator and comparison; "
                     "does not replace either original assessment",
            "original_registration_sha256": first["freeze_sha256"],
            "increment_registration_sha256": second["freeze_sha256"],
            "second_panel_dates_per_geography_gate": second["all"]["checks"]["min_independent_dates"], "summary": summary}


if __name__ == "__main__":
    result = compute()
    write_json(OUT, result)
    s = result["summary"]
    print(s["n_by_area"])
    print(s["contrasts_to_primary_method"][area.OLD_NO_WARP]["nir_mae"])
    print(s["contrasts_to_primary_method"][area.MATCHED]["nir_mae"])
    print(s["contrasts_to_primary_method"]["official"]["ndvi_mae"])
