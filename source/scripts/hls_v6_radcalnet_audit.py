"""Recheck the exact four footprints described in the NASA accepted manuscript."""

from unittest.mock import patch

import hls_v6_pareto_sources as source
from hls_v6_inputs import RESULTS, ROOT, write_json
from hls_v5_products import checksum


PDF = ROOT / "literature/hls_v6_1/Angal_2026_RadCalNet_NASA.pdf"
OUT = RESULTS / "PARETO_RADCALNET_MANUSCRIPT_SITE_CHECK.json"


def run():
    sites = {"railroad_valley": (-115.690, 38.497), "la_crau": (4.864, 43.559),
             "baotou_sand_bscn": (109.616, 40.865), "gobabeb": (15.119, -23.600)}
    with patch.multiple(source, SITES=sites, GROUND=OUT):
        source.ground()
    import json
    record = json.loads(OUT.read_bytes())
    record["exact_site_coordinates_source"] = {"document": "NASA public accepted manuscript, page 12, Table 3 context pages 13–15",
                                                "sha256": checksum(PDF),
                                                "doi": "https://doi.org/10.14358/PERS.26-00028R3",
                                                "retrieval": "https://ntrs.nasa.gov/api/citations/20260008191/downloads/final_manuscript.pdf"}
    write_json(OUT, record)


if __name__ == "__main__":
    run()
