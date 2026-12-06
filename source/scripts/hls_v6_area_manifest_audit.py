"""Complete non-scored manifest identifiers and audit accepted/rejected original sources."""

import argparse
from collections import Counter
import json

import hls_v6_area_external as area
import hls_v6_blend_external as route
from hls_v5_products import checksum
from hls_v6_geographic_replay import with_asset_receipts
from hls_v6_inputs import RESULTS, ROOT, write_json
from scientific_replay import verify_source


COPY = RESULTS / "PAN_AREA_EXTERNAL_BEFORE_STATUS_METADATA.json"
RECOVERY = RESULTS / "PAN_AREA_EXTERNAL_STATUS_METADATA_AUDIT.json"


def prepare():
    with area.alternate_paths():
        lock = route.lock()
    raw = json.loads(area.HLS.read_bytes())
    if raw["freeze_sha256"] != checksum(area.LOCK):
        raise ValueError("The transport ledger must match the registration")
    named = {(r["area"], r["day"]): r for rows in lock["sites"].values() for r in rows}
    registered = {(r["area"], r["day"]): r for r in raw["dates"]}
    if named.keys() != registered.keys():
        raise ValueError("The source ledger does not have all prespecified dates")
    fills = {}
    fields = ("landsat", "sentinel", "landsat_platform", "sentinel_platform")
    for (a,d), received in registered.items():
        selected = named[a,d]
        difference = [field for field in fields if field not in received]
        if difference and received["status"]=="ok":
            raise ValueError("Successful observations must identify their source independently")
        for field in fields:
            if field in received and received[field]!=selected[field]:
                raise ValueError("A present identifier disagrees with the registered acquisition")
        if difference:
            fills[f"{a}:{d}"] = {"fields_copied_from_freeze":difference, "source_status":received["status"]}
            received.update({k:selected[k] for k in difference})
    if not fills:
        print("All source identifiers already present",flush=True)
        return
    if COPY.exists():
        raise FileExistsError("A previous transport normalization already exists")
    COPY.write_bytes(area.HLS.read_bytes())
    write_json(area.HLS,raw)
    write_json(RECOVERY, {"freeze_sha256":checksum(area.LOCK),
                         "original_input_receipt_sha256":checksum(COPY),
                         "normalized_input_receipt_sha256":checksum(area.HLS),
                         "source_identifiers_completed_for_excluded_dates":fills,
                         "scope":"Missing catalogue keys for failed optical statuses were taken from the lock; no status or science input changed."})
    print(fills,flush=True)


def audit():
    with area.alternate_paths():
        lock, optical, geo = route.cases()
    raw_pan = json.loads(area.PAN.read_bytes())
    sources = {}
    for r in raw_pan["dates"]:
        row = r["p_bands"]
        verify_source(ROOT/row["path"],row["sha256"])
        sources[f"{r['area']}:{r['day']}"] = r
    if len(sources)!=len(optical):
        raise ValueError("The open panorama ledger did not contain every nominated scene")
    excluded, unsupported = {}, {}
    checks = Counter()
    n_hashes = len(sources)
    for (region,day), case in optical.items():
        key=f"{region}:{day}"
        if case["status"]!="ok":
            if geo["missing"].get(key)!=case["status"]:
                raise ValueError("A failed source entered the geometry or became a different exclusion")
            unsupported[key]=case["status"]
            continue
        evidence=sources[key]
        if not route.original_landsat_match(evidence["pan_record"]["LANDSAT_PRODUCT_ID"],case["wrs"]["landsat_c2"]):
            if key not in geo["missing"]:
                raise ValueError("Different Landsat acquisitions entered science scoring")
            unsupported[key]=geo["missing"][key]
            continue
        assets=(*with_asset_receipts(case), *geo["source_crops"][key].values(), geo["green"][key])
        for asset in assets:
            verify_source(ROOT/asset["path"],asset["sha256"])
        n_hashes += len(assets)
        checks[region]+=1
        if key in geo["missing"]:
            try:
                route.original_displacement(case,geo["green"][key],geo["source_crops"][key])
            except ValueError as diagnostic:
                if str(diagnostic)!=geo["missing"][key]:
                    raise ValueError("The independent exclusion was not reproduced") from diagnostic
                excluded[key]=str(diagnostic)
            else:
                raise ValueError(f"Previously rejected registration {key} now passes")
    if unsupported.keys() | excluded.keys() != geo["missing"].keys():
        raise ValueError("Some exclusions were not checked")
    result={"freeze_sha256":checksum(area.LOCK), "registered_dates":len(optical), "native_pan_file_hashes":len(sources),
            "matching_native_and_operational_source_by_region":dict(checks), "input_receipt_hash_checks":n_hashes,
            "excluded_source_unavailable_or_nonmatching":unsupported, "reproduced_geometry_rejections":excluded}
    write_json(area.PROVENANCE,result)
    print(n_hashes,dict(checks),len(unsupported),len(excluded),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","audit"))
    {"prepare":prepare,"audit":audit}[parser.parse_args().action]()
