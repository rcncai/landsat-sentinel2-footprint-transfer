"""Nominate new physical-footprint HLS dates from metadata and acquisition angles."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from unittest.mock import patch

import hls_v6_blend_future_panel as candidate_pairs
import hls_v6_blend_level1_screen as level1
import hls_v6_esri_pan_source as pan
from hls_v6_external_geometry_screen import stratify
from hls_v6_inputs import RESULTS, write_json


AREAS = {"manitoba_red_river": (-97.14, 49.63), "hokkaido_tokachi": (143.13, 42.92)}
YEARS = (2022, 2023, 2024)
SCREEN = RESULTS / "PAN_AREA_FUTURE_ANGLE_SCREEN.json"
IDENTITIES = RESULTS / "PAN_AREA_LEVEL1_METADATA.json"
PAN = RESULTS / "PAN_AREA_ESRI_CATALOGUE.json"


def field_candidates(extend):
    if not extend:
        with patch.multiple(candidate_pairs, AREAS=AREAS, YEARS=YEARS, OUT=SCREEN):
            candidate_pairs.run()
        return json.loads(SCREEN.read_bytes())
    side = "manitoba_red_river"
    extension = RESULTS / "PAN_AREA_MANITOBA_ANGLE_EXTENSION.json"
    with patch.multiple(candidate_pairs, AREAS={side: AREAS[side]}, YEARS=(2020, 2021, 2025), OUT=extension):
        if not extension.exists():
            candidate_pairs.run()
    base = json.loads(SCREEN.read_bytes())
    other = json.loads(extension.read_bytes())
    updated = {r["day"]: r for r in (*base["checks"][side], *other["checks"][side])}
    base["checks"][side] = [updated[a] for a in sorted(updated)]
    base["qualified_without_pan_pixels"][side] = stratify(base["checks"][side])
    base["hls_sources"].update(other["hls_sources"])
    base["entry_count"][side] = len(base["qualified_without_pan_pixels"][side])
    base["extra_manitoba_years"] = other["years"]
    write_json(SCREEN, base)
    return base


def run(extend):
    metadata = field_candidates(extend)
    previous = (json.loads(IDENTITIES.read_bytes())["level1_catalogue_candidates"]
                if extend and IDENTITIES.exists() else [])
    existing = {(r["area"], r["day"], r["hls_l30"], r["hls_s30"]): r for r in previous}
    selected = {(area, row["day"], row["landsat"], row["sentinel"]): (area, AREAS[area], row)
                for area, candidates in metadata["qualified_without_pan_pixels"].items() for row in candidates}
    missing = [case for key, case in selected.items() if key not in existing]
    with ThreadPoolExecutor(max_workers=6) as pool:
        resolved = pool.map(level1.catalogue, missing)
        existing.update({(r["area"], r["day"], r["hls_l30"], r["hls_s30"]): r for r in resolved})
    exact = [existing[k] for k in selected]
    count = {a: sum(r["area"]==a and bool(r["level1_candidates"]) for r in exact) for a in AREAS}
    write_json(IDENTITIES, {"scope": "public calendar and geometry only",
                           "hls_angular_qualification":metadata["entry_count"],
                           "level1_catalogue_candidates":exact,"counts":count})
    with patch.multiple(pan, LEVEL1=IDENTITIES, INDEX=PAN):
        pan.index()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extend-manitoba", action="store_true")
    run(parser.parse_args().extend_manitoba)
