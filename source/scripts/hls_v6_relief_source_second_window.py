"""Test a final larger visible-only WRS context without changing the held-out HLS area."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import requests

from hls_v5_products import checksum
from hls_v6_bioscape_hls_witness import read
from hls_v6_inputs import R6, RESULTS, write_json
import hls_v6_relief_wide_visible_recovery as wide
from scientific_replay import verify_source


DATA = R6/"relief_prospective_ancillary"/"expanded_wrs_visible"
PLAN = RESULTS/"PAN_AREA_RELIEF_SECOND_VISIBLE_WINDOW_PLAN.json"
OUT = RESULTS/"PAN_AREA_RELIEF_SECOND_VISIBLE_WINDOW.json"
SIDE = 480
HALF_METRES = 7500


def run():
    initial = read(wide.OUT)
    verify_source(wide.QUALITY,initial["ancillary_sha256"])
    chosen = [r for r in initial["records"] if r.get("reason")==wide.LOW_SUPPORT]
    registered = {"previous_sha256":checksum(wide.OUT),"side_30m_pixels":SIDE,"C1_half_metres":HALF_METRES,
                  "scope":"same fixed evaluation footprint and visible-only geometry, same counts and blocked spatial halves",
                  "candidates":[[r["area"],r["day"]] for r in chosen]}
    if PLAN.exists() or OUT.exists():
        raise FileExistsError("The last wider source check has already been declared")
    write_json(PLAN,registered)
    (DATA/"stac").mkdir(parents=True,exist_ok=True)
    entries = {(r["area"],r["day"]):r for r in read(wide.QUALITY)["records"]}
    locations = read(wide.NOMINATIONS)["new_regions"]
    original = wide.ties.crop

    def relative_window(*a,**k):
        return original(*a,**(k | {"window_size":SIDE,"destination":DATA}))

    def check(old):
        key = old["area"],old["day"]
        try:
            result = wide.ties.align_blind(entries[key],locations[key[0]])
        except (OSError,ValueError,KeyError,requests.RequestException) as error:
            result = old | {"wide_480_reason":str(error)[:160] if type(error)==ValueError else type(error).__name__}
        print(*key,result["status"],result.get("wide_480_reason",""),flush=True)
        return result

    with patch.multiple(wide,DATA=DATA,L1_HALF_M=HALF_METRES), patch.multiple(wide.ties,crop=relative_window,DATA=DATA), \
            patch.multiple(wide.ties.earlier,native_crop=wide.wide_c1_crop,DATA=DATA), \
            patch.object(wide.ties.official,"STAC_RECORDS",DATA/"stac"), ThreadPoolExecutor(max_workers=2) as pool:
        updates = list(pool.map(check,chosen))
    result = {(r["area"],r["day"]):r for r in initial["records"]+updates}
    counts = {name:sum(r["area"]==name and r["status"]==wide.QUALIFIED for r in result.values()) for name in locations}
    write_json(OUT,{"plan_sha256":checksum(PLAN),"previous_sha256":checksum(wide.OUT),"ancillary_sha256":checksum(wide.QUALITY),
                    "script_sha256":checksum(Path(__file__)),"target_red_or_nir_values_opened":0,
                    "n_verified_native_source_cases":counts,"records":list(result.values())})
    print(counts,flush=True)


if __name__=="__main__":
    run()
