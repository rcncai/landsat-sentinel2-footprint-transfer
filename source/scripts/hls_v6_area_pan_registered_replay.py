"""Audit and replay the independent HLS PAN brightness panel without overwriting its results."""

import argparse
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import hls_v6_area_external as area
import hls_v6_area_manifest_audit as manifest
import hls_v6_area_pan_registered as frozen
from hls_v6_inputs import RESULTS, ROOT, write_json


PROVENANCE = RESULTS / "PAN_AREA_BRIGHTNESS_EXTERNAL_PROVENANCE.json"
ORIGINAL = RESULTS / "PAN_AREA_BRIGHTNESS_EXTERNAL_HLS_RECEIVED.json"
NORMALIZATION = RESULTS / "PAN_AREA_BRIGHTNESS_EXTERNAL_METADATA_NORMALIZATION.json"
REPLAY = RESULTS / "PAN_AREA_BRIGHTNESS_EXTERNAL_REPLAY.json"


def normalize():
    with frozen.settings(), patch.multiple(manifest, COPY=ORIGINAL, RECOVERY=NORMALIZATION):
        manifest.prepare()


def verify_raw():
    with frozen.settings(), patch.object(area, "PROVENANCE", PROVENANCE):
        manifest.audit()


def replay():
    verify_raw()
    baseline = json.loads(frozen.OUT.read_bytes())
    with TemporaryDirectory(prefix="hls_brightness_audit_", dir=ROOT / "tmp") as staging:
        duplicate = Path(staging) / "values.json"
        with patch.object(frozen, "OUT", duplicate):
            frozen.score()
        area.recompare(baseline, json.loads(duplicate.read_bytes()))
    write_json(REPLAY, {"freeze_sha256": baseline["freeze_sha256"], "dates_recomputed": len(baseline["dates"]),
                        "dates_in_registered_scoring": baseline["all"]["summary"]["n_dates"],
                        "dates_in_registered_high_group": baseline["high_dates"],
                        "scoring_checks": baseline["all"]["checks"],
                        "high_scope_checks": baseline["high_discrepancy"]["checks"],
                        "verified_source_provenance": json.loads(PROVENANCE.read_bytes())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("normalize", "provenance", "replay"))
    {"normalize": normalize, "provenance": verify_raw, "replay": replay}[parser.parse_args().action]()
