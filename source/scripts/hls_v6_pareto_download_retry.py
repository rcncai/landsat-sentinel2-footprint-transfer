"""Retry the identical source ranges after the public archive throttles downloads."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import hls_v6_pareto_validation as trial
from hls_v6_inputs import RESULTS, write_json


class ArchiveRetry(trial.BoundedZipRanges):
    def __init__(self, *args):
        super().__init__(*args)
        rules = Retry(total=5, connect=2, read=3, backoff_factor=5,
                      status_forcelist=(429, 500, 502, 503, 504), respect_retry_after_header=True, allowed_methods=("GET",))
        self.http.mount("https://", HTTPAdapter(max_retries=rules))


def run():
    def limited_workers(max_workers):
        return ThreadPoolExecutor(max_workers=min(max_workers, 2))

    with patch.multiple(trial, BoundedZipRanges=ArchiveRetry, ThreadPoolExecutor=limited_workers):
        trial.collect_pan()
    write_json(RESULTS/"PARETO_PAN_ARCHIVE_TRANSPORT_RECOVERY.json", {
        "initial_transport_response": 429, "parallel_archive_readers_on_retry": 2,
        "public_retry_after_respected": True, "maximum_retries_per_request": 5,
        "scope": "identical frozen dates, source URLs, member names and original byte verification"})


if __name__ == "__main__":
    run()
