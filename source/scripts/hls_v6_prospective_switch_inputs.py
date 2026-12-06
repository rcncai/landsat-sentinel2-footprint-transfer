"""Acquire the complementary official L30 endpoints of the registered switch intervals."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json

import hls_v6_prospective_switch_intervals as intervals
from hls_v5_products import checksum, credentials, crop
from hls_v6_area_prospective_plan import OUT as PLAN
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from scientific_replay import verify_source


DATA = R6 / "prospective_switch_l30"
OUT = RESULTS / "PAN_AREA_PROSPECTIVE_SWITCH_L30_INPUTS.json"
BANDS = ("B04", "B05")


def run(check_only):
    plan = json.loads(PLAN.read_bytes())
    saved_intervals = json.loads(intervals.OUT.read_bytes())
    verify_source(PLAN, saved_intervals["plan_sha256"])
    metadata = {}
    for rel, digest in saved_intervals["source_catalogue_sha256"].items():
        file = ROOT / rel
        verify_source(file, digest)
        metadata.update((item["id"], item) for item in json.loads(file.read_bytes())["records"])
    sources = {(r["area"], r["day"]): r for r in saved_intervals["l30_only_source_records"]}
    requested = {key: sources[key]["landsat"] for area, report in saved_intervals["site_summary"].items()
                 for r in report["selected_nonoverlapping_intervals"] if (key := (area, r["l30_only_day"])) in sources}
    if len(requested) != sum(len(r["selected_nonoverlapping_intervals"]) for r in saved_intervals["site_summary"].values()):
        raise ValueError("The registered supplementary selection contains a repeated or missing endpoint")
    registration = checksum(intervals.OUT)

    if check_only:
        result = json.loads(OUT.read_bytes())
        if result["switch_registration_sha256"] != registration:
            raise ValueError("The Landsat endpoints belong to a different switch registration")
        rows = result["dates"]
        if {(r["area"], r["day"]): r["landsat"] for r in rows} != requested:
            raise ValueError("An unregistered Landsat endpoint reached the input stage")
        for row in rows:
            for layer in row["layers"]:
                if layer["status"] == "ok":
                    verify_source(ROOT / layer["path"], layer["sha256"])
    else:
        DATA.mkdir(parents=True, exist_ok=True)
        anchor = next(row for group in plan["sites"].values() for row in group)
        tokens = credentials([(anchor["day"], 0, metadata[anchor["landsat"]], metadata[anchor["sentinel"]])])

        def acquire(entry):
            (area, day), identifier = entry
            quality = sources[area, day]
            layers = [crop(area, day, "l", band, metadata[identifier], tokens, destination=DATA,
                           center=plan["centers"][area], path_root=ROOT) for band in BANDS]
            return {"area": area, "day": day, "landsat": identifier, "level1_scene": quality["level1_scene"],
                    "layers": layers, "quality_layers": quality["layers"]}

        with ThreadPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(acquire, sorted(requested.items())))
    counts = {area: sum(r["area"] == area and all(a["status"] == "ok" for a in r["layers"]) for r in rows)
              for area in plan["sites"]}
    if not check_only:
        write_json(OUT, {"switch_registration_sha256": registration, "complete_l30_endpoints": counts,
                         "new_target_candidate_scores_computed": 0, "dates": rows})
    elif result["complete_l30_endpoints"] != counts:
        raise ValueError("The Landsat reflectance completeness receipt is inconsistent")
    print(counts, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    run(cli.parse_args().verify)
