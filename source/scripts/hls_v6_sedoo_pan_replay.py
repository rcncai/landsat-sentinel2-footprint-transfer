"""Verify the two held-out PAN regions and reproduce their NIRv product maps."""

import argparse
import json

from hls_v5_products import checksum
from hls_v6_inputs import ROOT, write_json
import hls_v6_sedoo_pan_product as product
import hls_v6_sedoo_pan_switch_maps as maps
from scientific_replay import verify_source


OUT = product.data.BASE / "PRODUCT_STATISTICAL_REPLAY.json"


def selected_intervals(results, plan):
    return [max((row for row in results["intervals"] if row["area"] == area), key=lambda row: row["n_90m_cells"])
            for area in plan["sites"]]


def selected_originals(results, plan):
    companions = maps.lookup(product.data.ENDPOINTS, "dates")
    qualifications = maps.lookup(product.cohort.QUALITY, "records")
    originals = {}
    for row in selected_intervals(results, plan):
        anchor = row["sentinel_day"]
        other = next(day for day in row["dates"] if day != anchor)
        endpoint = companions[row["area"], other]
        quality = qualifications[row["area"], anchor]["layers"]
        originals.update(results["source_hashes"][f"{row['area']}:{anchor}"])
        originals.update({r["path"]: r["sha256"] for r in (*quality, *endpoint["layers"], *endpoint["quality_layers"])})
    return originals


def replay(full_sources):
    results, registered, stored = (product.read(p) for p in (product.OUT, product.data.PLAN, maps.OUT))
    plan = registered | {"strongest_same_information_controls": registered["same_input_controls"]}
    product.verify_sources()
    verify_source(product.data.PLAN, results["product_plan_sha256"])
    verify_source(product.LOCK, results["registration_sha256"])
    if product.scorer.summarize(results["dates"], plan) != results["same_day"]:
        raise ValueError("The observed folds do not reproduce the frozen same-day statistics")
    if product.temporal.summary(results["intervals"], plan) != results["actual_nirv_switch"]:
        raise ValueError("The observed switches do not reproduce the frozen real-interval statistics")
    original_files = selected_originals(results, plan)
    if full_sources:
        original_files.update({name: digest for dates in results["source_hashes"].values() for name, digest in dates.items()})
    for name, digest in original_files.items():
        verify_source(ROOT / name, digest)
    maps.run()
    redrawn = json.loads(maps.OUT.read_bytes())
    if (redrawn["independently_replayed"] != stored["independently_replayed"]
            or redrawn["product_results_sha256"] != stored["product_results_sha256"]):
        raise ValueError("The products from the original rasters differ from the published GeoTIFF receipts")
    return {"source": product.OUT.relative_to(ROOT).as_posix(), "source_sha256": checksum(product.OUT),
            "scope": "full research workspace" if full_sources else "two portable raw switch examples",
            "registered_raster_receipts_verified": len(original_files), "paired_same_day_statistics_recomputed": True,
            "real_nirv_switch_statistics_recomputed": True, "product_plan_and_implementation_sha256_verified": True,
            "independently_replayed_geotiff_products": redrawn["independently_replayed"]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--full-sources", action="store_true", help="Verify all original same-day rasters in the research workspace")
    args = cli.parse_args()
    proof = replay(args.full_sources)
    if args.full_sources:
        write_json(OUT, proof)
    print(json.dumps(proof, ensure_ascii=False), flush=True)
