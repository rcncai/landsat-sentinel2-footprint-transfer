"""Register real Landsat-only time endpoints for the independent archived PAN cohorts."""

from concurrent.futures import ThreadPoolExecutor
import json
from unittest.mock import patch

import hls_v6_prospective_switch_intervals as switch
import hls_v6_sedoo_pan_cohort as cohort
from hls_v5_products import checksum
from hls_v6_inputs import R6, RESULTS, ROOT, get_catalogue, write_json
from scientific_replay import verify_source


PLAN = RESULTS / "PAN_AREA_SEDOO_SWITCH_ANCHOR_PLAN.json"
OUT = RESULTS / "PAN_AREA_SEDOO_SWITCH_INTERVALS.json"
DATA = R6 / "sedoo_pan_switch_ancillary"


def run():
    registered = json.loads(cohort.PLAN.read_bytes())
    for filename, digest in registered["original_source_sha256"].items():
        verify_source(ROOT/filename, digest)
    maximum = registered["maximum_gap_days_for_temporal_application"]
    if maximum != switch.MAXIMUM_GAP:
        raise ValueError("The switch interval has a different duration from the original registration")
    plan = {"source_cohort_sha256": checksum(cohort.PLAN), "centers": registered["locations"],
            "sites": registered["regions"], "max_gap_days": maximum}
    if PLAN.exists():
        if json.loads(PLAN.read_bytes()) != plan:
            raise ValueError("The temporal panel has changed the registered geography")
    else:
        write_json(PLAN, plan)
    years = {(a, r["day"][:4]) for a, stages in plan["sites"].items() for r in stages}
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(get_catalogue, area, region=(plan["centers"][area], (f"{year}-01-01", f"{year}-12-31")),
                            branch=f"band_blend_{year}") for area, year in sorted(years)]
        for job in jobs:
            job.result()
    with patch.multiple(switch, PLAN=PLAN, OUT=OUT, DATA=DATA, ANCHORS=cohort.QUALITY):
        switch.run("replay" if OUT.exists() else "register")


if __name__ == "__main__":
    run()
