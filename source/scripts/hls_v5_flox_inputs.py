"""Read two measured reflectance members from large public Zenodo ZIPs."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import re
import struct
import zlib

import requests

from hls_v5_bandpass import RAW


ARCHIVES = (
    ("german", "https://zenodo.org/records/7040578/files/German%20site.zip"),
    ("french", "https://zenodo.org/records/7040578/files/French%20site.zip"),
)


def read_range(url, request_range, maximum):
    with requests.get(url, headers={"Range": request_range, "Accept-Encoding": "identity"},
                      stream=True, timeout=(10, 22)) as reply:
        header = reply.headers.get("Content-Range", "")
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", header)
        if reply.status_code != 206 or not match:
            raise IOError(f"Unexpected archive response HTTP {reply.status_code}: {header}")
        start, stop, total = map(int, match.groups())
        if stop - start + 1 > maximum:
            raise IOError("Archive server exceeded the requested byte budget")
        content = reply.raw.read(maximum + 1)
    if len(content) != stop - start + 1:
        raise IOError("Truncated archive response")
    return content, start, total


def extract_first(url):
    tail, start, total = read_range(url, "bytes=-65536", 65536)
    assert start == total - len(tail)
    end = tail.rfind(b"PK\x05\x06")
    tag, disk, directory_disk, local_count, count, size, offset, comment = struct.unpack_from("<4s4H2IH", tail, end)
    assert disk == directory_disk == comment == 0 and local_count == count and offset + size == start + end
    position = offset - start
    assert position >= 0
    members = []
    for _ in range(count):
        fields = struct.unpack_from("<4s6H3I5H2I", tail, position)
        assert fields[0] == b"PK\x01\x02"
        name_len, extra_len, comment_len = fields[10:13]
        name = tail[position+46:position+46+name_len].decode("utf-8")
        position += 46 + name_len + extra_len + comment_len
        if re.search(r"/\d{6}/Reflectance_FULL_[^/]+\.csv$", name):
            members.append((name, fields))
    name, fields = min(members, key=lambda row: row[0])
    method, crc, packed, unpacked, offset = fields[4], fields[7], fields[8], fields[9], fields[-1]
    assert method == 8 and packed <= 7_000_000
    length = packed + 512
    raw, actual, revised_total = read_range(url, f"bytes={offset}-{offset+length-1}", length)
    assert actual == offset and total == revised_total
    sig, _, _, compression, _, _, _, _, _, name_len, extra_len = struct.unpack_from("<4s5H3I2H", raw)
    assert sig == b"PK\x03\x04" and method == compression and raw[30:30+name_len].decode() == name
    payload = 30 + name_len + extra_len
    csv = zlib.decompress(raw[payload:payload+packed], wbits=-15)
    if len(csv) != unpacked or zlib.crc32(csv) != crc:
        raise IOError(f"Archive CRC mismatch at {name}")
    return csv, {"url": url, "doi": "10.5281/zenodo.7040578", "license": "CC BY 4.0", "member": name,
                 "archive_bytes": total, "retrieved_bytes": 65536 + length, "member_crc32": f"{crc:08x}",
                 "member_bytes": len(csv), "member_sha256": sha256(csv).hexdigest()}


def acquire(spec):
    key, url = spec
    content, record = extract_first(url)
    name = f"flox_{key}_first_full_reflectance.csv"
    (RAW / name).write_bytes(content)
    return {"local_name": name, **record}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(acquire, ARCHIVES))
    (RAW / "flox_source_receipts.json").write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
