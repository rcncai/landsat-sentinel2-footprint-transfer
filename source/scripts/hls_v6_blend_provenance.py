"""Recheck the full source chain and geometry exclusions of the frozen HLS panel."""

from collections import Counter
import json

import hls_v6_blend_external as trial
from hls_v6_geographic_replay import with_asset_receipts
from hls_v6_inputs import RESULTS, ROOT, write_json
from scientific_replay import verify_source


OUT = RESULTS / "PAN_BLEND_EXTERNAL_PROVENANCE_AUDIT.json"


def audit():
    lock, optical, geometric = trial.cases()
    original = json.loads(trial.OUT.read_bytes())
    identifiers = set(geometric["green"])
    if identifiers != set(geometric["source_crops"]) or identifiers != set(geometric["measured"]) | set(geometric["missing"]):
        raise ValueError("Each registered date requires its own optical and geometric receipts")
    raw_count = 0
    platform_matches = Counter()
    recovered = {}
    for (area, day), case in optical.items():
        tag = f"{area}:{day}"
        entry = geometric["source_crops"][tag]
        legacy = next(r for r in lock["sites"][area] if r["day"] == day)
        if not trial.original_landsat_match(legacy["pan_record"]["LANDSAT_PRODUCT_ID"], case["wrs"]["landsat_c2"]):
            raise ValueError(f"Unexpected Landsat L1 identity on {tag}")
        platform_matches[area] += 1
        assets = (*with_asset_receipts(case), *entry.values(), geometric["green"][tag])
        for receipt in assets:
            verify_source(ROOT/receipt["path"], receipt["sha256"])
        raw_count += len(assets)
        if tag in geometric["missing"]:
            try:
                trial.original_displacement(case, geometric["green"][tag], entry)
            except ValueError as expected:
                if str(expected) != geometric["missing"][tag]:
                    raise ValueError(f"Replayed exclusion changed on {tag}") from expected
                recovered[tag] = str(expected)
            else:
                raise ValueError(f"Previously excluded {tag} now supplies geometry")
    if recovered != geometric["missing"]:
        raise ValueError("Not all registration exclusions were replayed")
    report = {"freeze_sha256": original["freeze_sha256"], "registered_dates": len(optical),
              "exact_landsat_identity_matches_by_region": dict(platform_matches),
              "original_receipt_hashes_verified": raw_count, "independently_reproduced_alignment_rejections": recovered}
    write_json(OUT, report)
    print(len(optical), raw_count, len(recovered), flush=True)


if __name__ == "__main__":
    audit()
